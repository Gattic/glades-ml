// Net-type-specific SGD: Quaternion Neural Network (TYPE_QNN).
//
// One per-sample engine covers dense networks (one token) and set/sequence
// networks (tokenCount > 1, hidden transitions shared across tokens). The
// layer math lives in qnn_ops.h; this file sequences it:
//
//   encode -> [species embedding] -> per hidden layer:
//       transition -> activation -> [+ residual] -> [+ attention] -> [norm] -> dropout
//   -> [pooled mean] -> output transition -> readout -> loss -> backward -> optimizer
#include "network.h"
#include "sgd_utils.h"

#include "Backend/Database/GLogger.h"

#include "../DataObjects/DataInput.h"
#include "../GMath/gmath.h"
#include "../GMath/quaternion.h"
#include "qnn_ops.h"
#include "transformer_kernels.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

#include "logfmt_utils.h"

using namespace glades;
using namespace glades::logfmt;

namespace {

inline float signf_nonzero(float w)
{
	if (w > 0.0f) return 1.0f;
	if (w < 0.0f) return -1.0f;
	return 0.0f;
}

inline void accumulate_q_grad_norm_sq(const Quaternion& w,
                                      const Quaternion& gAccum,
                                      float invBatch,
                                      float wd1,
                                      float wd2,
                                      bool includeDecay,
                                      double& sumsq)
{
	const float ws[4] = { w.r, w.i, w.j, w.k };
	const float gs[4] = { gAccum.r, gAccum.i, gAccum.j, gAccum.k };
	for (unsigned int c = 0u; c < 4u; ++c)
	{
		float g = gs[c] * invBatch;
		if (includeDecay && ((wd1 != 0.0f) || (wd2 != 0.0f)))
			g += (wd1 * signf_nonzero(ws[c])) + (wd2 * ws[c]);
		const double gd = static_cast<double>(g);
		sumsq += gd * gd;
	}
}

inline bool adamw_update_quaternion(Quaternion& w,
                                    Quaternion& m,
                                    Quaternion& v,
                                    const Quaternion& gAccum,
                                    float invBatch,
                                    float gradScale,
                                    float lr,
                                    float wd1,
                                    float wd2,
                                    bool applyDecay,
                                    float beta1,
                                    float beta2,
                                    float bc1,
                                    float bc2,
                                    float epsAdam)
{
	float* wp[4] = { &w.r, &w.i, &w.j, &w.k };
	float* mp[4] = { &m.r, &m.i, &m.j, &m.k };
	float* vp[4] = { &v.r, &v.i, &v.j, &v.k };
	const float gs[4] = { gAccum.r, gAccum.i, gAccum.j, gAccum.k };
	for (unsigned int c = 0u; c < 4u; ++c)
	{
		float g = gs[c] * invBatch;
		if (applyDecay && wd1 != 0.0f)
			g += wd1 * signf_nonzero(*wp[c]);
		g *= gradScale;
		if (!glades::sgd_detail::is_finite(g))
			return false;

		*mp[c] = (beta1 * (*mp[c])) + ((1.0f - beta1) * g);
		*vp[c] = (beta2 * (*vp[c])) + ((1.0f - beta2) * g * g);
		const float mHat = (*mp[c]) / bc1;
		const float vHat = (*vp[c]) / bc2;
		const float decayTerm = applyDecay ? (wd2 * (*wp[c])) : 0.0f;
		*wp[c] -= lr * ((mHat / (sqrtf(vHat) + epsAdam)) + decayTerm);

		if (!glades::sgd_detail::is_finite(*wp[c]) ||
		    !glades::sgd_detail::is_finite(*mp[c]) ||
		    !glades::sgd_detail::is_finite(*vp[c]))
			return false;
	}
	return true;
}

inline bool sgd_update_quaternion(Quaternion& w,
                                  Quaternion& vel,
                                  const Quaternion& gAccum,
                                  float invBatch,
                                  float gradScale,
                                  float lr,
                                  float mf,
                                  float wd1,
                                  float wd2,
                                  bool applyDecay)
{
	float* wp[4] = { &w.r, &w.i, &w.j, &w.k };
	float* vp[4] = { &vel.r, &vel.i, &vel.j, &vel.k };
	const float gs[4] = { gAccum.r, gAccum.i, gAccum.j, gAccum.k };
	for (unsigned int c = 0u; c < 4u; ++c)
	{
		float g = gs[c] * invBatch;
		if (applyDecay && ((wd1 != 0.0f) || (wd2 != 0.0f)))
			g += (wd1 * signf_nonzero(*wp[c])) + (wd2 * (*wp[c]));
		g *= gradScale;
		if (!glades::sgd_detail::is_finite(g))
			return false;

		const float nextV = (mf * (*vp[c])) + (lr * g);
		*vp[c] = nextV;
		*wp[c] -= nextV;

		if (!glades::sgd_detail::is_finite(*wp[c]) || !glades::sgd_detail::is_finite(*vp[c]))
			return false;
	}
	return true;
}

// Parameter views for one forward pass: the live arrays, or reduced-precision
// copies for the test-time precision probe.
struct TransitionParams
{
	const Quaternion* W;
	const Quaternion* bias;
	const Quaternion* U;
};

struct AttentionParams
{
	const Quaternion* q;
	const Quaternion* k;
	const Quaternion* v;
};

inline const Quaternion* data_or_null(const std::vector<Quaternion>& v)
{
	return v.empty() ? NULL : &v[0];
}

inline float round_to_precision(float v, unsigned int precision)
{
	if (precision == static_cast<unsigned int>(QuaternionConfig::EVAL_BF16))
		return transformer_kernels::bf16_to_float(transformer_kernels::float_to_bf16_rn(v));
	if (precision == static_cast<unsigned int>(QuaternionConfig::EVAL_FP16))
		return transformer_kernels::half_to_float(transformer_kernels::float_to_half_rn(v));
	return v;
}

inline void round_span(Quaternion* q, size_t count, unsigned int precision)
{
	for (size_t i = 0u; i < count; ++i)
	{
		q[i].r = round_to_precision(q[i].r, precision);
		q[i].i = round_to_precision(q[i].i, precision);
		q[i].j = round_to_precision(q[i].j, precision);
		q[i].k = round_to_precision(q[i].k, precision);
	}
}

// Reads the real outputs of one row. `stride` is 2 for the real-part readout
// of the paired layer modes (one invariant scalar per node), else 1.
inline void decode_outputs(const Quaternion* src, unsigned int qOut,
                           QuaternionOutputReadoutMode readout, unsigned int stride,
                           float* dst, unsigned int realOut)
{
	if (stride == 1u)
	{
		decodeQuaternionsToReal(src, qOut, readout, dst, realOut);
		return;
	}
	for (unsigned int k = 0u; k < realOut; ++k)
		dst[k] = ((k * stride) < qOut) ? src[k * stride].r : 0.0f;
}

inline void zero_span(Quaternion* q, size_t count)
{
	for (size_t i = 0u; i < count; ++i)
		q[i] = Quaternion::zero();
}

} // namespace

// One training or test row on the host.
//
// `kGeneral == false` is the plain dense engine (TensorQNNState::plainDense
// and fp32 evaluation): one token, single-quaternion nodes and no species
// table, low-rank factor, residual, attention, normalization or precision
// probe. Every flag of those options is then a compile-time `false`, so their
// per-node tests and two-element node loops are compiled out; the small
// networks of docs/qnn-vs-dff.md spend a measurable share of their time in
// them otherwise (docs/qnn-eval-program.md, section 4).
//
// The transition kernels of qnn_ops.h are deliberately left to the compiler's
// inlining heuristics: forcing them into this function gains nothing
// consistent on small networks and costs wide SO(3) layers 8% to 16%.
template <bool kGeneral>
void glades::NNetwork::qnnRunRow(unsigned int inputRowCounter, int runType)
{
	using namespace glades::sgd_detail;

	const bool isTrain = (runType == RUN_TRAIN);
	const unsigned int dataSize = isTrain ? (di ? di->getTrainSize() : 0u) : (di ? di->getTestSize() : 0u);
	const float gradClip = trainingConfig.perElementGradClip;

	TensorQNNState& qs = tensorQnn;
	const unsigned int realIn = qs.realInputSize;
	const unsigned int realOut = qs.realOutSize;
	const unsigned int tokens = kGeneral ? qs.tokenCount : 1u;
	const unsigned int qTok = qs.qSizes[0];
	const unsigned int qIn = tokens * qTok;
	const int H = skeleton->numHiddenLayers();
	const unsigned int numLayers = static_cast<unsigned int>(qs.qSizes.size());
	const unsigned int lastLayer = numLayers - 1u;
	const unsigned int lastTransition = static_cast<unsigned int>(qs.T.size() - 1u);
	const bool perTokenReadout = kGeneral && !qs.pooledReadout();
	const unsigned int outTokens = perTokenReadout ? tokens : 1u;
	const bool pooledOutput = (tokens > 1u) && !perTokenReadout;

	const bool packGroupsOf4 =
	    (qs.inputPackingMode == static_cast<unsigned int>(QuaternionConfig::PACK_GROUPS_OF_4));
	const bool isSo3Equivariant =
	    (qs.layerMode == static_cast<unsigned int>(QuaternionConfig::LAYER_SO3_EQUIVARIANT));
	const bool isPaired = kGeneral && qs.isPaired();
	const bool isBilinear = isSo3Equivariant || isPaired;
	const qnn_ops::PairRule pairRule = qnn_ops::pairRuleForLayerMode(qs.layerMode);
	const unsigned int nodeQuats = isPaired ? 2u : 1u;
	const bool usePolarTanh =
	    (qs.activationMode == static_cast<unsigned int>(QuaternionConfig::ACT_POLAR_TANH));
	const bool useNorm = kGeneral && (qs.normMode != static_cast<unsigned int>(QuaternionConfig::NORM_NONE));
	const bool hasSpecies = kGeneral && (qs.speciesCount > 0u);

	// Inverted dropout masks per quaternion node (layer 0 = input, layers 1..H = hidden),
	// indexed [layer][token * width + node].
	std::vector< std::vector<unsigned char> >& keepMasks = qs.keepMasks;
	keepMasks.resize(static_cast<size_t>(H) + 1u);
	std::vector<float>& keepScales = qs.keepScales;
	keepScales.assign(keepMasks.size(), 1.0f);
	{
		const float pIn = skeleton->getPInput();
		keepMasks[0].assign(qIn, 1u);
		if (isTrain && pIn > 0.0f)
		{
			if (pIn < 1.0f)
				keepScales[0] = 1.0f / (1.0f - pIn);
			for (unsigned int q = 0u; q < qIn; ++q)
				keepMasks[0][q] = (glades::rng::uniform_double(rngEngine, 0.0, 1.0) >= static_cast<double>(pIn)) ? 1u : 0u;
		}
	}
	for (int h = 0; h < H; ++h)
	{
		const unsigned int layerIdx = static_cast<unsigned int>(h) + 1u;
		const unsigned int sz = (layerIdx < qs.qSizes.size()) ? (tokens * qs.qSizes[layerIdx]) : 0u;
		keepMasks[layerIdx].assign(sz, 1u);
		const float p = skeleton->getPDropout(static_cast<unsigned int>(h));
		if (isTrain && p > 0.0f)
		{
			if (p < 1.0f && layerIdx < keepScales.size())
				keepScales[layerIdx] = 1.0f / (1.0f - p);
			for (unsigned int q = 0u; q < sz; ++q)
				keepMasks[layerIdx][q] = (glades::rng::uniform_double(rngEngine, 0.0, 1.0) >= static_cast<double>(p)) ? 1u : 0u;
		}
	}
	if (isPaired)
	{
		// A paired node is kept or dropped as a whole.
		for (size_t l = 0u; l < keepMasks.size(); ++l)
		{
			for (size_t q = 0u; q + 1u < keepMasks[l].size(); q += 2u)
				keepMasks[l][q + 1u] = keepMasks[l][q];
		}
	}

	results.clear();
	if (isTrain)
		nbRecord.clear();

	const int costFx = skeleton->getOutputType();
	const bool useSoftmax = ((costFx == GMath::CLASSIFICATION) || (costFx == GMath::KL)) && (realOut > 1u);
	const bool recordActivations = (di && (dataSize > 0u) && (inputRowCounter == dataSize - 1u));
	if (useSoftmax && perTokenReadout)
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INVALID_STATE, "SGDHelper_QNN: softmax outputs require the pooled token readout");
		running = false;
		return;
	}

	// Reduced-precision probe (test only): rounded parameter copies, viewed
	// through tp / ap, and rounded layer values. Training always runs in fp32.
	const unsigned int evalPrecision = isTrain
	    ? static_cast<unsigned int>(QuaternionConfig::EVAL_FP32)
	    : static_cast<unsigned int>(trainingConfig.qnn.evalPrecision);
	const bool lowp = kGeneral && (evalPrecision != static_cast<unsigned int>(QuaternionConfig::EVAL_FP32));

	std::vector<TransitionParams> tp;
	std::vector<AttentionParams> ap;
	const Quaternion* speciesTable = data_or_null(qs.speciesW);
	std::vector< std::vector<Quaternion> > lowpParams;
	if (lowp)
	{
		std::vector<TensorQNNState::ParamBlock> blocks;
		qs.collectParams(blocks);
		lowpParams.resize(blocks.size());
		for (size_t b = 0u; b < blocks.size(); ++b)
		{
			lowpParams[b] = *blocks[b].w;
			if (!lowpParams[b].empty())
				round_span(&lowpParams[b][0], lowpParams[b].size(), evalPrecision);
		}
		// Same order as TensorQNNState::collectParams.
		tp.resize(qs.T.size());
		ap.resize(qs.attn.size());
		size_t blockIdx = 0u;
		for (size_t t = 0u; t < qs.T.size(); ++t)
		{
			tp[t].W = data_or_null(lowpParams[blockIdx]);
			++blockIdx;
			tp[t].bias = data_or_null(lowpParams[blockIdx]);
			++blockIdx;
			tp[t].U = NULL;
			if (qs.T[t].rank > 0u)
			{
				tp[t].U = data_or_null(lowpParams[blockIdx]);
				++blockIdx;
			}
		}
		for (size_t b = 0u; b < qs.attn.size(); ++b)
		{
			ap[b].q = data_or_null(lowpParams[blockIdx]);
			++blockIdx;
			ap[b].k = data_or_null(lowpParams[blockIdx]);
			++blockIdx;
			ap[b].v = data_or_null(lowpParams[blockIdx]);
			++blockIdx;
		}
		if (!qs.speciesW.empty())
			speciesTable = data_or_null(lowpParams[blockIdx]);
	}

	unsigned int validTokens = tokens;

	// === Forward Pass ===
	{
		const float* xData = NULL;
		unsigned int xSize = 0u;
		if (di)
		{
			if (isTrain)
				di->getTrainRowView(inputRowCounter, xData, xSize);
			else
				di->getTestRowView(inputRowCounter, xData, xSize);
		}
		if (!span_all_finite_bounded(xData, xSize, 32u))
		{
			lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: non-finite input data detected (NaN/Inf)");
			running = false;
			return;
		}

		// Encode real features -> input quaternions a[0].
		const QuaternionInputPackingMode packingMode =
		    packGroupsOf4 ? QUAT_PACK_GROUPS_OF_4 : QUAT_ONE_PER_FEATURE;
		if (qIn > 0u)
			encodeRealToQuaternions(xData, xSize, realIn, packingMode, &qs.a[0][0], qIn);

		// Species embedding: the real lane of every input quaternion is a species
		// id replaced by a learned scalar. In token mode id 0 marks padding.
		if (kGeneral)
		{
			for (unsigned int tok = 0u; tok < tokens; ++tok)
				qs.tokenValid[tok] = 1u;
		}
		if (hasSpecies)
		{
			for (unsigned int q = 0u; q < qIn; ++q)
			{
				const float raw = qs.a[0][q].r;
				const float rounded = floorf(raw + 0.5f);
				if (rounded < 0.0f || fabsf(raw - rounded) > 1e-3f ||
				    rounded >= static_cast<float>(qs.speciesCount))
				{
					lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: species id is not an integer in [0, speciesCount)");
					running = false;
					return;
				}
				qs.speciesIds[q] = static_cast<unsigned int>(rounded);
			}
			validTokens = 0u;
			for (unsigned int tok = 0u; tok < tokens; ++tok)
			{
				if (tokens > 1u && qs.speciesIds[tok * qTok] == 0u)
					qs.tokenValid[tok] = 0u;
				else
					++validTokens;
			}
			for (unsigned int q = 0u; q < qIn; ++q)
			{
				if (!qs.tokenValid[q / qTok])
					qs.a[0][q] = Quaternion::zero();
				else
					qs.a[0][q].r = speciesTable[static_cast<size_t>(qs.speciesIds[q]) * qTok + (q % qTok)].r;
			}
			if (validTokens == 0u)
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: input row has no valid tokens");
				running = false;
				return;
			}
		}
		if (lowp && qIn > 0u)
			round_span(&qs.a[0][0], qIn, evalPrecision);

		// Optional input dropout (per quaternion node).
		if (isTrain && keepScales[0] != 1.0f)
		{
			for (unsigned int q = 0u; q < qIn; ++q)
			{
				if (keepMasks[0][q] == 0u)
					qs.a[0][q] = Quaternion::zero();
				else
					qs.a[0][q] *= keepScales[0];
			}
		}
		else if (isTrain)
		{
			for (unsigned int q = 0u; q < qIn; ++q)
			{
				if (keepMasks[0][q] == 0u)
					qs.a[0][q] = Quaternion::zero();
			}
		}

		std::vector<Quaternion> cur;
		for (unsigned int t = 0u; t < qs.T.size(); ++t)
		{
			const TensorQNNState::Transition& tr = qs.T[t];
			const bool lowRank = kGeneral && (tr.rank > 0u);
			TransitionParams par;
			if (lowp)
			{
				par = tp[t];
			}
			else
			{
				par.W = data_or_null(tr.W);
				par.bias = data_or_null(tr.bias);
				par.U = data_or_null(tr.U);
			}
			const int actFx = skeleton->getActivationType(t);
			const float actParam = skeleton->getActivationParam(t);
			const bool isOutputTransition = (t == lastTransition);
			const bool softmaxThisLayer = useSoftmax && isOutputTransition;
			const bool polarThisLayer = usePolarTanh && !isOutputTransition;
			const bool dropoutThisLayer = isTrain && (t < static_cast<unsigned int>(H));
			const unsigned int outLayerIdx = t + 1u;
			const float dropoutScale =
			    (dropoutThisLayer && outLayerIdx < keepScales.size()) ? keepScales[outLayerIdx] : 1.0f;
			// Layers with residual / attention / normalization keep the raw
			// activation in actOut and finish a[] in the post-op pass below.
			const bool hasPostOps = kGeneral && !qs.actOut[outLayerIdx].empty();
			const bool pooledInput = isOutputTransition && pooledOutput;
			const unsigned int rowTokens = isOutputTransition ? outTokens : tokens;

			if (pooledInput)
			{
				zero_span(&qs.pooled[0], tr.qIn);
				for (unsigned int tok = 0u; tok < tokens; ++tok)
				{
					if (!qs.tokenValid[tok])
						continue;
					const Quaternion* src = &qs.a[t][static_cast<size_t>(tok) * tr.qIn];
					for (unsigned int c = 0u; c < tr.qIn; ++c)
						qs.pooled[c] += src[c];
				}
				const float invValid = 1.0f / static_cast<float>(validTokens);
				for (unsigned int c = 0u; c < tr.qIn; ++c)
					qs.pooled[c] *= invValid;
				if (lowp)
					round_span(&qs.pooled[0], tr.qIn, evalPrecision);
			}

			for (unsigned int tok = 0u; tok < rowTokens; ++tok)
			{
				const size_t outOff = static_cast<size_t>(tok) * tr.qOut;
				Quaternion* zOut = &qs.z[outLayerIdx][outOff];
				Quaternion* aOut = &qs.a[outLayerIdx][outOff];
				Quaternion* actDst = hasPostOps ? &qs.actOut[outLayerIdx][outOff] : aOut;
				Quaternion* eqLOut = isBilinear ? &qs.eqL[outLayerIdx][outOff] : NULL;
				Quaternion* eqROut = isBilinear ? &qs.eqR[outLayerIdx][outOff] : NULL;

				if (kGeneral && !pooledInput && !qs.tokenValid[tok])
				{
					zero_span(zOut, tr.qOut);
					zero_span(aOut, tr.qOut);
					if (hasPostOps)
						zero_span(actDst, tr.qOut);
					if (isBilinear)
					{
						zero_span(eqLOut, tr.qOut);
						zero_span(eqROut, tr.qOut);
					}
					continue;
				}

				const Quaternion* aIn = pooledInput ? &qs.pooled[0]
				                                    : &qs.a[t][static_cast<size_t>(tok) * tr.qIn];
				// Low-rank Hamilton factorization: mid = V (x) a, then z = b + U (x) mid.
				const Quaternion* nodeIn = aIn;
				unsigned int nodeInCount = tr.qIn;
				const Quaternion* nodeW = par.W;
				if (lowRank)
				{
					Quaternion* mid = &qs.lrMid[t][static_cast<size_t>(tok) * tr.rank];
					for (unsigned int k = 0u; k < tr.rank; ++k)
						mid[k] = qnn_ops::standardForwardNode(par.W + (static_cast<size_t>(k) * tr.qIn), NULL, aIn, tr.qIn);
					if (lowp)
						round_span(mid, tr.rank, evalPrecision);
					nodeIn = mid;
					nodeInCount = tr.rank;
					nodeW = par.U;
				}

				for (unsigned int m = 0u; m < tr.qOut; m += nodeQuats)
				{
					const size_t maskIdx = outOff + m;
					if (dropoutThisLayer &&
					    outLayerIdx < keepMasks.size() &&
					    maskIdx < keepMasks[outLayerIdx].size() &&
					    keepMasks[outLayerIdx][maskIdx] == 0u)
					{
						for (unsigned int c = 0u; c < nodeQuats; ++c)
						{
							zOut[m + c] = Quaternion::zero();
							aOut[m + c] = Quaternion::zero();
							if (hasPostOps)
								actDst[m + c] = Quaternion::zero();
							if (isBilinear)
							{
								eqLOut[m + c] = Quaternion::zero();
								eqROut[m + c] = Quaternion::zero();
							}
						}
						continue;
					}

					Quaternion zq[2];
					if (isSo3Equivariant)
					{
						zq[0] = qnn_ops::so3ForwardNode(par.W + (static_cast<size_t>(m) * tr.qIn), par.bias[m],
						                                aIn, tr.qIn, eqLOut[m], eqROut[m]);
					}
					else if (isPaired)
					{
						qnn_ops::pairForwardNode(par.W + (static_cast<size_t>(m / 2u) * tr.qIn),
						                         par.bias[m], par.bias[m + 1u], pairRule,
						                         aIn, tr.qIn, eqLOut + m, eqROut + m, zq);
					}
					else
					{
						zq[0] = qnn_ops::standardForwardNode(nodeW + (static_cast<size_t>(m) * nodeInCount),
						                                     par.bias + m, nodeIn, nodeInCount);
					}

					for (unsigned int c = 0u; c < nodeQuats; ++c)
					{
						if (!zq[c].isFinite())
						{
							lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite pre-activation detected (NaN/Inf)");
							running = false;
							return;
						}
					}
					if (lowp)
						round_span(zq, nodeQuats, evalPrecision);

					Quaternion aq[2];
					if (softmaxThisLayer)
					{
						aq[0] = zq[0];
						aq[1] = zq[1];
					}
					else if (polarThisLayer)
					{
						if (isPaired)
							qnn_ops::pairPolarTanh(zq[0], zq[1], pairRule.kappa, aq[0], aq[1]);
						else
							aq[0] = Quaternion::polarTanh(zq[0]);
					}
					else
					{
						for (unsigned int c = 0u; c < nodeQuats; ++c)
						{
							aq[c] = Quaternion(
							    GMath::squash(zq[c].r, actFx, actParam),
							    GMath::squash(zq[c].i, actFx, actParam),
							    GMath::squash(zq[c].j, actFx, actParam),
							    GMath::squash(zq[c].k, actFx, actParam));
						}
					}

					for (unsigned int c = 0u; c < nodeQuats; ++c)
					{
						zOut[m + c] = zq[c];
						if (recordActivations)
							cNodeActivations.addFloat(zq[c].r);
						if (softmaxThisLayer)
						{
							actDst[m + c] = aq[c];
							continue;
						}
						if (!aq[c].isFinite())
						{
							lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite activation detected (NaN/Inf)");
							running = false;
							return;
						}
						if (lowp)
							round_span(&aq[c], 1u, evalPrecision);
						if (!hasPostOps && dropoutThisLayer && dropoutScale != 1.0f)
							aq[c] *= dropoutScale;
						actDst[m + c] = aq[c];
					}
				}
			}

			if (!hasPostOps)
				continue;

			// Post-ops on the whole layer: + residual, + attention, normalization, dropout.
			const unsigned int width = tr.qOut;
			const size_t count = static_cast<size_t>(tokens) * width;
			cur = qs.actOut[outLayerIdx];
			if (qs.layerHasResidual(outLayerIdx))
			{
				for (size_t i = 0u; i < count; ++i)
					cur[i] += qs.a[t][i];
			}
			for (size_t b = 0u; b < qs.attn.size(); ++b)
			{
				TensorQNNState::AttentionBlock& blk = qs.attn[b];
				if (blk.layer != outLayerIdx)
					continue;
				qs.attnIn[outLayerIdx] = cur;
				qnn_ops::attentionForward(lowp ? ap[b].q : &blk.q.W[0],
				                          lowp ? ap[b].k : &blk.k.W[0],
				                          lowp ? ap[b].v : &blk.v.W[0], isSo3Equivariant,
				                          tokens, width,
				                          &qs.attnIn[outLayerIdx][0], &qs.tokenValid[0],
				                          &blk.Q[0], &blk.K[0], &blk.V[0], &blk.alpha[0],
				                          &cur[0]);
			}
			if (useNorm)
			{
				qs.preNorm[outLayerIdx] = cur;
				for (unsigned int tok = 0u; tok < tokens; ++tok)
				{
					if (!qs.tokenValid[tok])
						continue;
					const size_t off = static_cast<size_t>(tok) * width;
					qnn_ops::normalizeToken(&qs.preNorm[outLayerIdx][off], &cur[off], width,
					                        qs.normMode, isPaired, pairRule.kappa);
				}
			}
			for (size_t i = 0u; i < count; ++i)
			{
				if (!cur[i].isFinite())
				{
					lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite hidden layer output detected (NaN/Inf)");
					running = false;
					return;
				}
			}
			if (lowp)
				round_span(&cur[0], count, evalPrecision);
			for (size_t i = 0u; i < count; ++i)
			{
				if (dropoutThisLayer && keepMasks[outLayerIdx][i] == 0u)
					qs.a[outLayerIdx][i] = Quaternion::zero();
				else
					qs.a[outLayerIdx][i] = (dropoutScale != 1.0f) ? (cur[i] * dropoutScale) : cur[i];
			}
		}

		if (!qnnReadout(useSoftmax))
			return;

		if (recordActivations)
			cNodeActivations.addString(",");
	}

	// === Output Bookkeeping & Metrics ===
	const float* yData = NULL;
	unsigned int ySize = 0u;
	if (di)
	{
		if (isTrain)
			di->getTrainExpectedRowView(inputRowCounter, yData, ySize);
		else
			di->getTestExpectedRowView(inputRowCounter, yData, ySize);
	}
	if (!qnnRecordOutputs(yData, ySize, dataSize))
		return;

	if (!isTrain)
		return;

	// === Backpropagation ===
	{
		if (!qnnOutputDeltas(yData, ySize, &qs.delta[lastLayer][0]))
			return;

		// Unified backward pass through transitions t = lastTransition .. 0:
		// accumulates parameter gradients and propagates delta[t+1] -> delta[t].
		std::vector<Quaternion>& gradA = qs.gradA; // dL/da[t], all tokens
		std::vector<Quaternion> skipGrad; // residual gradient into a[t] from layer t+1
		std::vector<Quaternion> gPost;
		std::vector<Quaternion> gAttn;
		std::vector<Quaternion> gradMid;
		for (int ti = static_cast<int>(lastTransition); ti >= 0; --ti)
		{
			const unsigned int t = static_cast<unsigned int>(ti);
			TensorQNNState::Transition& tr = qs.T[t];
			const bool isOutputTransition = (t == lastTransition);
			const bool pooledInput = isOutputTransition && pooledOutput;
			const unsigned int rowTokens = isOutputTransition ? outTokens : tokens;
			gradA.assign(static_cast<size_t>(tokens) * tr.qIn, Quaternion::zero());
			if (pooledInput)
				zero_span(&qs.pooledGrad[0], tr.qIn);

			for (unsigned int tok = 0u; tok < rowTokens; ++tok)
			{
				if (kGeneral && !pooledInput && !qs.tokenValid[tok])
					continue;
				const size_t outOff = static_cast<size_t>(tok) * tr.qOut;
				const Quaternion* aIn = pooledInput ? &qs.pooled[0]
				                                    : &qs.a[t][static_cast<size_t>(tok) * tr.qIn];
				Quaternion* gA = pooledInput ? &qs.pooledGrad[0]
				                             : &gradA[static_cast<size_t>(tok) * tr.qIn];
				const Quaternion* d = &qs.delta[t + 1u][outOff];

				if (isSo3Equivariant)
				{
					qnn_ops::so3Backward(&tr.W[0], &tr.gW[0], &tr.gBias[0], tr.qIn, tr.qOut, aIn, d,
					                     &qs.eqL[t + 1u][outOff], &qs.eqR[t + 1u][outOff], gA);
				}
				else if (isPaired)
				{
					qnn_ops::pairBackward(&tr.W[0], &tr.gW[0], &tr.bias[0], &tr.gBias[0], pairRule, tr.qIn, tr.qOut,
					                      aIn, &qs.z[t + 1u][outOff], d,
					                      &qs.eqL[t + 1u][outOff], &qs.eqR[t + 1u][outOff], gA);
				}
				else if (kGeneral && tr.rank > 0u)
				{
					gradMid.assign(tr.rank, Quaternion::zero());
					qnn_ops::standardBackward(&tr.U[0], &tr.gU[0], &tr.gBias[0], tr.rank, tr.qOut,
					                          &qs.lrMid[t][static_cast<size_t>(tok) * tr.rank], d, &gradMid[0]);
					qnn_ops::standardBackward(&tr.W[0], &tr.gW[0], NULL, tr.qIn, tr.rank, aIn, &gradMid[0], gA);
				}
				else
				{
					qnn_ops::standardBackward(&tr.W[0], &tr.gW[0], &tr.gBias[0], tr.qIn, tr.qOut, aIn, d, gA);
				}
			}

			if (pooledInput)
			{
				const float invValid = 1.0f / static_cast<float>(validTokens);
				for (unsigned int tok = 0u; tok < tokens; ++tok)
				{
					if (!qs.tokenValid[tok])
						continue;
					Quaternion* gA = &gradA[static_cast<size_t>(tok) * tr.qIn];
					for (unsigned int c = 0u; c < tr.qIn; ++c)
						gA[c] = qs.pooledGrad[c] * invValid;
				}
			}
			if (kGeneral && !skipGrad.empty())
			{
				for (size_t i = 0u; i < gradA.size(); ++i)
					gradA[i] += skipGrad[i];
				skipGrad.clear();
			}

			if (t > 0u)
			{
				const unsigned int l = t;
				const int actFx = skeleton->getActivationType(l - 1u);
				const float actParam = skeleton->getActivationParam(l - 1u);
				const float sc = (l < keepScales.size()) ? keepScales[l] : 1.0f;
				const float invSc = (sc != 1.0f) ? (1.0f / sc) : 1.0f;
				const unsigned int width = qs.qSizes[l];
				const size_t count = static_cast<size_t>(tokens) * width;
				const bool hasPostOps = kGeneral && !qs.actOut[l].empty();

				// gAct is dL/d(activation output). Without post-ops it is gradA and
				// the dropout scale is still pending (scAct); with post-ops the
				// scale is consumed while undoing dropout.
				const Quaternion* gAct = &gradA[0];
				float scAct = sc;
				if (hasPostOps)
				{
					gPost.assign(count, Quaternion::zero());
					for (size_t i = 0u; i < count; ++i)
					{
						if (keepMasks[l][i] != 0u)
							gPost[i] = (sc != 1.0f) ? (gradA[i] * sc) : gradA[i];
					}
					if (useNorm)
					{
						for (unsigned int tok = 0u; tok < tokens; ++tok)
						{
							if (!qs.tokenValid[tok])
								continue;
							const size_t off = static_cast<size_t>(tok) * width;
							qnn_ops::normalizeTokenBackward(&qs.preNorm[l][off], &gPost[off], &gPost[off], width,
							                                qs.normMode, isPaired, pairRule.kappa);
						}
					}
					for (size_t b = 0u; b < qs.attn.size(); ++b)
					{
						TensorQNNState::AttentionBlock& blk = qs.attn[b];
						if (blk.layer != l)
							continue;
						gAttn.assign(count, Quaternion::zero());
						qnn_ops::attentionBackward(&blk.q.W[0], &blk.k.W[0], &blk.v.W[0],
						                           &blk.q.gW[0], &blk.k.gW[0], &blk.v.gW[0],
						                           isSo3Equivariant, tokens, width,
						                           &qs.attnIn[l][0], &qs.tokenValid[0],
						                           &blk.Q[0], &blk.K[0], &blk.V[0], &blk.alpha[0],
						                           &gPost[0], &gAttn[0]);
						gPost.swap(gAttn);
					}
					if (qs.layerHasResidual(l))
						skipGrad = gPost;
					gAct = &gPost[0];
					scAct = 1.0f;
				}

				for (size_t n = 0u; n < count; n += nodeQuats)
				{
					if ((l < keepMasks.size() && n < keepMasks[l].size() && keepMasks[l][n] == 0u) ||
					    (kGeneral && !qs.tokenValid[n / width]))
					{
						for (unsigned int c = 0u; c < nodeQuats; ++c)
							qs.delta[l][n + c] = Quaternion::zero();
						continue;
					}

					Quaternion d[2];
					if (usePolarTanh)
					{
						if (isPaired)
						{
							qnn_ops::pairPolarTanhBackward(qs.z[l][n], qs.z[l][n + 1u], pairRule.kappa,
							                               gAct[n] * scAct, gAct[n + 1u] * scAct, d[0], d[1]);
							if (gradClip > 0.0f)
							{
								const float dn = sqrtf(d[0].normSq() + d[1].normSq());
								if (dn > gradClip)
								{
									d[0] *= (gradClip / dn);
									d[1] *= (gradClip / dn);
								}
							}
						}
						else
						{
							const Quaternion gEff = (scAct != 1.0f) ? (gAct[n] * scAct) : gAct[n];
							d[0] = Quaternion::polarTanhBackward(qs.z[l][n], gEff);
							if (gradClip > 0.0f)
							{
								const float dn = d[0].norm();
								if (dn > gradClip)
									d[0] *= (gradClip / dn);
							}
						}
					}
					else
					{
						for (unsigned int c = 0u; c < nodeQuats; ++c)
						{
							const Quaternion aUnscaled = hasPostOps
							    ? qs.actOut[l][n + c]
							    : ((sc != 1.0f) ? (qs.a[l][n + c] * invSc) : qs.a[l][n + c]);
							d[c] = Quaternion(
							    clipf_maybe(gAct[n + c].r * scAct * GMath::activationErrDer(aUnscaled.r, actFx, actParam), gradClip),
							    clipf_maybe(gAct[n + c].i * scAct * GMath::activationErrDer(aUnscaled.i, actFx, actParam), gradClip),
							    clipf_maybe(gAct[n + c].j * scAct * GMath::activationErrDer(aUnscaled.j, actFx, actParam), gradClip),
							    clipf_maybe(gAct[n + c].k * scAct * GMath::activationErrDer(aUnscaled.k, actFx, actParam), gradClip));
						}
					}

					for (unsigned int c = 0u; c < nodeQuats; ++c)
					{
						if (!d[c].isFinite())
						{
							lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite hidden delta detected (NaN/Inf)");
							running = false;
							return;
						}
						qs.delta[l][n + c] = d[c];
					}
				}
			}
			else
			{
				const float sc0 = (!keepScales.empty()) ? keepScales[0] : 1.0f;
				for (unsigned int n = 0u; n < qIn; ++n)
				{
					if (!keepMasks[0].empty() && n < keepMasks[0].size() && keepMasks[0][n] == 0u)
					{
						qs.delta[0][n] = Quaternion::zero();
						continue;
					}
					Quaternion gradIn = gradA[n];
					if (sc0 != 1.0f)
						gradIn *= sc0;
					qs.delta[0][n] = gradIn;
				}
				// The species table feeds the real lane of every valid input quaternion.
				if (hasSpecies)
				{
					for (unsigned int n = 0u; n < qIn; ++n)
					{
						if (qs.tokenValid[n / qTok])
							qs.speciesGW[static_cast<size_t>(qs.speciesIds[n]) * qTok + (n % qTok)].r += qs.delta[0][n].r;
					}
				}
			}
		}

		++qs.batchCount;

		// End-of-batch detection.
		const unsigned int trainSize = di ? di->getTrainSize() : 0u;
		const int effectiveMiniBatchSize = (minibatchSize > 0) ? minibatchSize : static_cast<int>(trainSize);
		const bool isLastSample = (trainSize > 0u) && (inputRowCounter + 1u >= trainSize);
		const bool isBatchEnd =
		    (effectiveMiniBatchSize <= 1) ||
		    (((inputRowCounter + 1u) % static_cast<unsigned int>(effectiveMiniBatchSize)) == 0u) ||
		    isLastSample;

		if (isBatchEnd && qs.batchCount > 0u && !qnnApplyUpdate())
			return;

		// Autotuning record parity with DFF path.
		{
			const float learningRate = skeleton->getLearningRate(lastTransition) * lrScheduleMultiplier;
			shmea::GList nbRow;
			nbRow.addFloat(overallTotalAccuracy);
			nbRow.addFloat(learningRate);
			nbRecord.addRow(nbRow);
		}
	}
}

void glades::NNetwork::SGDHelper_QNN(unsigned int inputRowCounter, int runType)
{
	const bool isTrain = (runType == RUN_TRAIN);

	if (!ensureTensorParametersInitialized())
	{
		running = false;
		return;
	}
	if (!tensorQnn.initialized || tensorQnn.qSizes.size() < 2u || tensorQnn.T.empty())
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INVALID_STATE, "SGDHelper_QNN: tensor state is not initialized");
		running = false;
		return;
	}

	if (isTrain && trainingConfig.qnn.device == QuaternionConfig::DEVICE_CUDA)
	{
		SGDHelper_QNN_CudaBatch(inputRowCounter);
		return;
	}

	const bool precisionProbe = !isTrain && (trainingConfig.qnn.evalPrecision != QuaternionConfig::EVAL_FP32);
	if (tensorQnn.plainDense && !precisionProbe)
		qnnRunRow<false>(inputRowCounter, runType);
	else
		qnnRunRow<true>(inputRowCounter, runType);
}

// Readout quaternion outputs -> real scalar vector outReadout[0..realOut-1].
bool glades::NNetwork::qnnReadout(bool useSoftmax)
{
	using namespace glades::sgd_detail;

	TensorQNNState& qs = tensorQnn;
	const unsigned int realOut = qs.realOutSize;
	const unsigned int lastLayer = static_cast<unsigned int>(qs.qSizes.size() - 1u);
	const unsigned int outTokens = qs.pooledReadout() ? 1u : qs.tokenCount;
	const QuaternionOutputReadoutMode readoutMode =
	    static_cast<QuaternionOutputReadoutMode>(qs.outputReadoutMode);
	const unsigned int readoutStride =
	    (qs.isPaired() && readoutMode == QUAT_READOUT_REAL_PART) ? 2u : 1u;

	if (qs.outReadout.size() != realOut)
		qs.outReadout.assign(realOut, 0.0f);

	const unsigned int qOutWidth = qs.qSizes[lastLayer];
	const unsigned int realPerToken = realOut / outTokens;

	if (useSoftmax)
	{
		std::vector<float>& outLogits = qs.softmaxLogits;
		outLogits.assign(realOut, 0.0f);
		decode_outputs(&qs.z[lastLayer][0], qOutWidth, readoutMode, readoutStride, &outLogits[0], realOut);
		std::vector<float>& outProbs = qs.softmaxProbs;
		softmax_stable(outLogits, outProbs);
		for (unsigned int k = 0u; k < realOut; ++k)
		{
			if (!is_finite(outProbs[k]))
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite softmax probability detected (NaN/Inf)");
				running = false;
				return false;
			}
			qs.outReadout[k] = outProbs[k];
		}
	}
	else
	{
		for (unsigned int tok = 0u; tok < outTokens; ++tok)
		{
			decode_outputs(&qs.a[lastLayer][static_cast<size_t>(tok) * qOutWidth], qOutWidth, readoutMode, readoutStride,
			               &qs.outReadout[static_cast<size_t>(tok) * realPerToken], realPerToken);
		}
	}
	return true;
}

// Loss, regression and classification accumulators for the row whose readout
// is in outReadout.
bool glades::NNetwork::qnnRecordOutputs(const float* yData, unsigned int ySize, unsigned int dataSize)
{
	using namespace glades::sgd_detail;

	TensorQNNState& qs = tensorQnn;
	const unsigned int realOut = qs.realOutSize;
	const int costFx = skeleton->getOutputType();
	const bool useSoftmax = ((costFx == GMath::CLASSIFICATION) || (costFx == GMath::KL)) && (realOut > 1u);

	if (!span_all_finite_bounded(yData, ySize, 32u))
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: non-finite expected outputs detected (NaN/Inf)");
		running = false;
		return false;
	}

	{
		const unsigned int N = dataSize;
		double loss = 0.0;
		for (unsigned int k = 0u; k < realOut; ++k)
		{
			const float pred = qs.outReadout[k];
			const float expv = (yData && (k < ySize)) ? yData[k] : 0.0f;
			if (!is_finite(expv))
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: non-finite expected value detected (NaN/Inf)");
				running = false;
				return false;
			}
			if (!is_finite(pred))
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite prediction detected (NaN/Inf)");
				running = false;
				return false;
			}

			results.addFloat(expv);
			results.addFloat(pred);

			if (costFx == GMath::REGRESSION)
			{
				const double diff = static_cast<double>(pred) - static_cast<double>(expv);
				regSSE += diff * diff;
				regSAE += fabs(diff);
				regSumY += static_cast<double>(expv);
				regSumY2 += static_cast<double>(expv) * static_cast<double>(expv);
				++regCount;
			}
			else if (useSoftmax)
			{
				const float p = clamp_prob01(pred);
				if (costFx == GMath::CLASSIFICATION)
					loss += -static_cast<double>(expv) * log(static_cast<double>(p));
				else
					loss += static_cast<double>(GMath::KLDivergence(expv, pred));
			}
			else
			{
				const double denom = (N > 0u && realOut > 0u) ? static_cast<double>(N) * static_cast<double>(realOut) : 1.0;
				overallTotalError += static_cast<float>(GMath::outputNodeCost(expv, pred, static_cast<float>(denom), costFx));
			}
		}

		if (useSoftmax && N > 0u)
			overallTotalError += static_cast<float>(loss / static_cast<double>(N));
		if (!is_finite(overallTotalError))
		{
			lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite loss aggregate detected (NaN/Inf)");
			running = false;
			return false;
		}

		if ((costFx == GMath::CLASSIFICATION) || (costFx == GMath::KL))
		{
			if (realOut > 1u)
			{
				const int expIdx = GMath::argmax(yData, realOut);
				const int predIdx = GMath::argmax(&qs.outReadout[0], realOut);
				confusionMatrix.addResultDirect(static_cast<unsigned int>(expIdx), static_cast<unsigned int>(predIdx));
				++clsTotal;
				if (expIdx == predIdx)
					++clsCorrect;
			}
			else
			{
				const float expv = (yData && ySize > 0u) ? yData[0] : 0.0f;
				const float pred = qs.outReadout[0];
				const unsigned int expCls = (expv >= 0.5f) ? 1u : 0u;
				const unsigned int predCls = (pred >= 0.5f) ? 1u : 0u;
				confusionMatrix.addResultDirect(expCls, predCls);
				++clsTotal;
				if (expCls == predCls)
					++clsCorrect;
			}
		}
	}
	return true;
}

// Output deltas dL/dz for the row whose readout is in outReadout, written to
// outDelta (one output row of quaternions) on the active readout lanes.
bool glades::NNetwork::qnnOutputDeltas(const float* yData, unsigned int ySize, Quaternion* outDelta)
{
	using namespace glades::sgd_detail;

	TensorQNNState& qs = tensorQnn;
	const unsigned int realOut = qs.realOutSize;
	const float gradClip = trainingConfig.perElementGradClip;
	const int costFx = skeleton->getOutputType();
	const bool useSoftmax = ((costFx == GMath::CLASSIFICATION) || (costFx == GMath::KL)) && (realOut > 1u);
	const unsigned int lastLayer = static_cast<unsigned int>(qs.qSizes.size() - 1u);
	const unsigned int lastTransition = static_cast<unsigned int>(qs.T.size() - 1u);
	const unsigned int outTokens = qs.pooledReadout() ? 1u : qs.tokenCount;
	const QuaternionOutputReadoutMode readoutMode =
	    static_cast<QuaternionOutputReadoutMode>(qs.outputReadoutMode);
	const unsigned int readoutStride =
	    (qs.isPaired() && readoutMode == QUAT_READOUT_REAL_PART) ? 2u : 1u;

	const int outActFx = skeleton->getActivationType(lastTransition);
	const float outActParam = skeleton->getActivationParam(lastTransition);
	const unsigned int qOutWidth = qs.qSizes[lastLayer];
	const unsigned int realPerToken = realOut / outTokens;

	// Output deltas (quaternion-valued, populated on active readout lanes).
	for (unsigned int m = 0u; m < outTokens * qOutWidth; ++m)
		outDelta[m] = Quaternion::zero();

	for (unsigned int tok = 0u; tok < outTokens; ++tok)
	{
		for (unsigned int slot = 0u; slot < realPerToken; ++slot)
		{
			const unsigned int k = (tok * realPerToken) + slot;
			const float pred = qs.outReadout[k];
			const float expv = (yData && (k < ySize)) ? yData[k] : 0.0f;
			float dL_dz = 0.0f;
			if (useSoftmax)
			{
				dL_dz = clipf_maybe(pred - expv, gradClip);
			}
			else if ((costFx == GMath::CLASSIFICATION) && (outActFx == GMath::SIGMOID || outActFx == GMath::SIGMOIDP))
			{
				dL_dz = clipf_maybe(pred - expv, gradClip);
			}
			else
			{
				const float dCost_dA = GMath::costErrDer(expv, pred, costFx);
				const float dA_dZ = GMath::activationErrDer(pred, outActFx, outActParam);
				dL_dz = clipf_maybe(dCost_dA * dA_dZ, gradClip);
			}

			if (!is_finite(dL_dz))
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite output delta detected (NaN/Inf)");
				running = false;
				return false;
			}

			unsigned int qIdx = 0u;
			unsigned int lane = 0u;
			quaternionReadoutSlot(slot, readoutMode, qIdx, lane);
			outDelta[static_cast<size_t>(tok) * qOutWidth + (qIdx * readoutStride)].setComponent(lane, dL_dz);
		}
	}
	return true;
}

// Batch-end optimizer step over every parameter block.
bool glades::NNetwork::qnnApplyUpdate()
{
	using namespace glades::sgd_detail;

	TensorQNNState& qs = tensorQnn;
	const float invBatch = 1.0f / static_cast<float>(qs.batchCount);
	const bool useAdamW = (trainingConfig.optimizer.type == OptimizerConfig::ADAMW);
	std::vector<TensorQNNState::ParamBlock> blocks;
	qs.collectParams(blocks);

	// Optional global grad-norm clipping.
	float gradNorm = 0.0f;
	float gradScale = 1.0f;
	const float clipNorm = trainingConfig.globalGradClipNorm;
	if (clipNorm > 0.0f)
	{
		double sumsq = 0.0;
		for (size_t b = 0u; b < blocks.size(); ++b)
		{
			const TensorQNNState::ParamBlock& blk = blocks[b];
			const float wd1 = blk.decay ? skeleton->getWeightDecay1(blk.layer) : 0.0f;
			const float wd2 = blk.decay ? skeleton->getWeightDecay2(blk.layer) : 0.0f;
			const std::vector<Quaternion>& w = *blk.w;
			const std::vector<Quaternion>& g = *blk.g;
			for (size_t idx = 0u; idx < w.size(); ++idx)
				accumulate_q_grad_norm_sq(w[idx], g[idx], invBatch, wd1, wd2, blk.decay && !useAdamW, sumsq);
		}
		if (!is_finite_double(sumsq))
		{
			lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite grad-norm accumulation detected (NaN/Inf)");
			running = false;
			return false;
		}
		gradNorm = static_cast<float>(sqrt(sumsq));
		const float eps = 1e-12f;
		if (gradNorm > clipNorm)
			gradScale = clipNorm / (gradNorm + eps);
	}
	lastGradNorm = gradNorm;
	lastGradNormScale = gradScale;

	float beta1 = 0.0f;
	float beta2 = 0.0f;
	float epsAdam = 0.0f;
	float bc1 = 1.0f;
	float bc2 = 1.0f;
	if (useAdamW)
	{
		++qs.optimizerStep;
		beta1 = trainingConfig.optimizer.adamBeta1;
		beta2 = trainingConfig.optimizer.adamBeta2;
		epsAdam = trainingConfig.optimizer.adamEps;
		const float stepF = static_cast<float>(qs.optimizerStep);
		bc1 = trainingConfig.optimizer.adamBiasCorrection ? (1.0f - powf(beta1, stepF)) : 1.0f;
		bc2 = trainingConfig.optimizer.adamBiasCorrection ? (1.0f - powf(beta2, stepF)) : 1.0f;
	}

	for (size_t b = 0u; b < blocks.size(); ++b)
	{
		const TensorQNNState::ParamBlock& blk = blocks[b];
		const float lr = skeleton->getLearningRate(blk.layer) * lrScheduleMultiplier;
		const float mf = skeleton->getMomentumFactor(blk.layer);
		const float wd1 = blk.decay ? skeleton->getWeightDecay1(blk.layer) : 0.0f;
		const float wd2 = blk.decay ? skeleton->getWeightDecay2(blk.layer) : 0.0f;
		std::vector<Quaternion>& w = *blk.w;
		std::vector<Quaternion>& m = *blk.m;
		std::vector<Quaternion>& v = *blk.v;
		std::vector<Quaternion>& g = *blk.g;

		for (size_t idx = 0u; idx < w.size(); ++idx)
		{
			const bool ok = useAdamW
			    ? adamw_update_quaternion(w[idx], m[idx], v[idx], g[idx],
			                              invBatch, gradScale, lr, wd1, wd2, blk.decay,
			                              beta1, beta2, bc1, bc2, epsAdam)
			    : sgd_update_quaternion(w[idx], m[idx], g[idx],
			                            invBatch, gradScale, lr, mf, wd1, wd2, blk.decay);
			if (!ok)
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite parameter update detected (NaN/Inf)");
				running = false;
				return false;
			}
			g[idx] = Quaternion::zero();
		}
	}

	qs.batchCount = 0u;
	return true;
}

// Batched device path (DEVICE_CUDA): rows are queued until the minibatch is
// complete, then the device runs the transitions forward and backward while
// the host keeps the readout, the loss, the output deltas and the optimizer.
void glades::NNetwork::SGDHelper_QNN_CudaBatch(unsigned int inputRowCounter)
{
	using namespace glades::sgd_detail;

	TensorQNNState& qs = tensorQnn;
	const unsigned int numLayers = static_cast<unsigned int>(qs.qSizes.size());
	const unsigned int lastLayer = numLayers - 1u;
	const unsigned int lastTransition = static_cast<unsigned int>(qs.T.size() - 1u);
	const unsigned int qIn = qs.qSizes[0];
	const unsigned int qOut = qs.qSizes[lastLayer];
	const bool isSo3Equivariant =
	    (qs.layerMode == static_cast<unsigned int>(QuaternionConfig::LAYER_SO3_EQUIVARIANT));
	const bool usePolarTanh =
	    (qs.activationMode == static_cast<unsigned int>(QuaternionConfig::ACT_POLAR_TANH));
	const int costFx = skeleton->getOutputType();
	const bool useSoftmax = ((costFx == GMath::CLASSIFICATION) || (costFx == GMath::KL)) && (qs.realOutSize > 1u);
	const unsigned int trainSize = di ? di->getTrainSize() : 0u;

	bool supported = (qs.tokenCount == 1u) && !qs.isPaired() && qs.attn.empty() && qs.speciesW.empty() &&
	                 (qs.normMode == static_cast<unsigned int>(QuaternionConfig::NORM_NONE)) &&
	                 (qs.residual == 0u) && (skeleton->getPInput() <= 0.0f);
	for (unsigned int t = 0u; t < qs.T.size(); ++t)
	{
		supported = supported && (qs.T[t].rank == 0u);
		if (t < lastTransition)
		{
			supported = supported && (skeleton->getPDropout(t) <= 0.0f) &&
			            (usePolarTanh || skeleton->getActivationType(t) == GMath::TANH);
		}
	}
	if (!supported)
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INVALID_STATE,
		    "SGDHelper_QNN: DEVICE_CUDA supports dense LAYER_STANDARD / LAYER_SO3_EQUIVARIANT networks with split-tanh or polar-tanh hidden activations and no dropout, normalization, residual, low-rank, species or token options");
		running = false;
		return;
	}

	results.clear();
	nbRecord.clear();
	qs.cudaPendingRows.push_back(inputRowCounter);

	const int effectiveMiniBatchSize = (minibatchSize > 0) ? minibatchSize : static_cast<int>(trainSize);
	const bool isLastSample = (trainSize > 0u) && (inputRowCounter + 1u >= trainSize);
	const bool isBatchEnd =
	    (effectiveMiniBatchSize <= 1) ||
	    (((inputRowCounter + 1u) % static_cast<unsigned int>(effectiveMiniBatchSize)) == 0u) ||
	    isLastSample;
	if (!isBatchEnd)
		return;

	const unsigned int batch = static_cast<unsigned int>(qs.cudaPendingRows.size());
	const QuaternionInputPackingMode packingMode =
	    (qs.inputPackingMode == static_cast<unsigned int>(QuaternionConfig::PACK_GROUPS_OF_4))
	        ? QUAT_PACK_GROUPS_OF_4 : QUAT_ONE_PER_FEATURE;

	std::vector<Quaternion> inputs(static_cast<size_t>(batch) * qIn);
	for (unsigned int i = 0u; i < batch; ++i)
	{
		const float* xData = NULL;
		unsigned int xSize = 0u;
		di->getTrainRowView(qs.cudaPendingRows[i], xData, xSize);
		if (!span_all_finite_bounded(xData, xSize, 32u))
		{
			lastStatus = NNetworkStatus(NNetworkStatus::INVALID_ARGUMENT, "SGDHelper_QNN: non-finite input data detected (NaN/Inf)");
			running = false;
			return;
		}
		encodeRealToQuaternions(xData, xSize, qs.realInputSize, packingMode, &inputs[static_cast<size_t>(i) * qIn], qIn);
	}

	std::vector<const float*> wPtr(qs.T.size());
	std::vector<const float*> biasPtr(qs.T.size());
	std::vector<float*> gwPtr(qs.T.size());
	std::vector<float*> gBiasPtr(qs.T.size());
	std::vector<int> activations(qs.T.size(), static_cast<int>(gpu::QNN_DEVICE_ACT_NONE));
	for (unsigned int t = 0u; t < qs.T.size(); ++t)
	{
		wPtr[t] = &qs.T[t].W[0].r;
		biasPtr[t] = &qs.T[t].bias[0].r;
		gwPtr[t] = &qs.T[t].gW[0].r;
		gBiasPtr[t] = &qs.T[t].gBias[0].r;
		if (t < lastTransition)
			activations[t] = static_cast<int>(usePolarTanh ? gpu::QNN_DEVICE_ACT_POLAR_TANH : gpu::QNN_DEVICE_ACT_SPLIT_TANH);
	}

	bool deviceReady = false;
#ifdef GLADES_HAVE_CUDA
	if (!gpuQnnState)
		gpuQnnState = new gpu::GpuQnnState();
	deviceReady = gpuQnnState->matches(&qs.qSizes[0], numLayers, isSo3Equivariant, batch) ||
	              gpuQnnState->configure(&qs.qSizes[0], numLayers, isSo3Equivariant,
	                                     (effectiveMiniBatchSize > static_cast<int>(batch))
	                                         ? static_cast<unsigned int>(effectiveMiniBatchSize) : batch);
#endif
	std::vector<Quaternion> outZ(static_cast<size_t>(batch) * qOut);
	if (!deviceReady ||
	    !gpuQnnState->forward(&wPtr[0], &biasPtr[0], &inputs[0].r, batch, &activations[0], &outZ[0].r))
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: CUDA forward pass failed (is this a CUDA build with a visible device?)");
		running = false;
		return;
	}

	// Host: output activation, readout, bookkeeping and output deltas per row.
	const int outActFx = skeleton->getActivationType(lastTransition);
	const float outActParam = skeleton->getActivationParam(lastTransition);
	const unsigned int dataSize = trainSize;
	std::vector<Quaternion> outDelta(static_cast<size_t>(batch) * qOut);
	for (unsigned int i = 0u; i < batch; ++i)
	{
		for (unsigned int m = 0u; m < qOut; ++m)
		{
			const Quaternion zq = outZ[static_cast<size_t>(i) * qOut + m];
			if (!zq.isFinite())
			{
				lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: non-finite pre-activation detected (NaN/Inf)");
				running = false;
				return;
			}
			qs.z[lastLayer][m] = zq;
			qs.a[lastLayer][m] = useSoftmax ? zq : Quaternion(
			    GMath::squash(zq.r, outActFx, outActParam),
			    GMath::squash(zq.i, outActFx, outActParam),
			    GMath::squash(zq.j, outActFx, outActParam),
			    GMath::squash(zq.k, outActFx, outActParam));
		}
		if (!qnnReadout(useSoftmax))
			return;

		const float* yData = NULL;
		unsigned int ySize = 0u;
		di->getTrainExpectedRowView(qs.cudaPendingRows[i], yData, ySize);
		results.clear();
		if (!qnnRecordOutputs(yData, ySize, dataSize) ||
		    !qnnOutputDeltas(yData, ySize, &outDelta[static_cast<size_t>(i) * qOut]))
			return;
	}

	if (!gpuQnnState->backward(&outDelta[0].r, trainingConfig.perElementGradClip, &gwPtr[0], &gBiasPtr[0]))
	{
		lastStatus = NNetworkStatus(NNetworkStatus::INTERNAL_ERROR, "SGDHelper_QNN: CUDA backward pass failed");
		running = false;
		return;
	}

	qs.batchCount = batch;
	qs.cudaPendingRows.clear();
	if (!qnnApplyUpdate())
		return;

	// Autotuning record parity with the CPU path.
	const float learningRate = skeleton->getLearningRate(lastTransition) * lrScheduleMultiplier;
	shmea::GList nbRow;
	nbRow.addFloat(overallTotalAccuracy);
	nbRow.addFloat(learningRate);
	nbRecord.addRow(nbRow);
}
