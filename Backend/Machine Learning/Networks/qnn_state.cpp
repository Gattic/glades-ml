// TensorQNNState layout: validation, allocation and parameter enumeration
// shared by initialization, persistence, the optimizer and the unit tests.
#include "network.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace glades;

namespace {

// Token layout and the per-token widths of the input and output layers.
struct QnnEnds
{
	unsigned int tokens;
	bool perToken;
	unsigned int qIn;
	unsigned int qOut;
};

struct QnnLayout
{
	unsigned int tokens;
	bool perToken;
	std::vector<unsigned int> sizes;
};

// Returns NULL on success, else the reason. Does not allocate.
const char* derive_ends(const QuaternionConfig& cfg,
                        unsigned int realIn,
                        unsigned int realOut,
                        QnnEnds& out)
{
	if (realIn == 0u || realOut == 0u)
		return "invalid QNN input/output size (0)";

	const QuaternionInputPackingMode pack = static_cast<QuaternionInputPackingMode>(cfg.inputPacking);
	const QuaternionOutputReadoutMode readout = static_cast<QuaternionOutputReadoutMode>(cfg.outputReadout);
	const bool paired = quaternionLayerModeIsPaired(static_cast<unsigned int>(cfg.layerMode));

	out.tokens = (cfg.tokenCount > 1u) ? cfg.tokenCount : 1u;
	out.perToken = (out.tokens > 1u) && (cfg.tokenReadout == QuaternionConfig::TOKEN_READOUT_PER_TOKEN);

	const unsigned int qInTotal = quaternionInputCount(realIn, pack);
	if ((qInTotal % out.tokens) != 0u)
		return "QNN input quaternion count is not divisible by tokenCount";
	out.qIn = qInTotal / out.tokens;

	if (out.perToken)
	{
		if ((realOut % out.tokens) != 0u)
			return "QNN output size is not divisible by tokenCount for per-token readout";
		out.qOut = quaternionOutputCount(realOut / out.tokens, readout);
	}
	else
	{
		out.qOut = quaternionOutputCount(realOut, readout);
	}
	// Paired nodes are two quaternions. The real-part readout takes one
	// invariant scalar per node (the real lane of its first quaternion); the
	// other readouts address quaternions, and an odd count leaves one unused.
	if (paired)
	{
		if (readout == QUAT_READOUT_REAL_PART)
			out.qOut *= 2u;
		else
			out.qOut += (out.qOut & 1u);
	}
	return NULL;
}

bool derive_layout(const QuaternionConfig& cfg,
                   unsigned int realIn,
                   unsigned int realOut,
                   const std::vector<unsigned int>& hidden,
                   QnnLayout& out,
                   std::string& err)
{
	QnnEnds ends;
	const char* endsErr = derive_ends(cfg, realIn, realOut, ends);
	if (endsErr != NULL)
	{
		err = endsErr;
		return false;
	}
	const bool paired = quaternionLayerModeIsPaired(static_cast<unsigned int>(cfg.layerMode));
	out.tokens = ends.tokens;
	out.perToken = ends.perToken;

	out.sizes.clear();
	out.sizes.reserve(hidden.size() + 2u);
	out.sizes.push_back(ends.qIn);
	for (size_t l = 0u; l < hidden.size(); ++l)
		out.sizes.push_back(hidden[l]);
	out.sizes.push_back(ends.qOut);

	for (size_t i = 0u; i < out.sizes.size(); ++i)
	{
		if (out.sizes[i] == 0u)
		{
			err = "invalid QNN quaternion layer size (0)";
			return false;
		}
		if (paired && ((out.sizes[i] & 1u) != 0u))
		{
			err = "paired QNN layer modes require even quaternion layer widths";
			return false;
		}
	}

	if (cfg.attentionBlocks > 0u)
	{
		if (out.tokens < 2u)
		{
			err = "QNN attention requires tokenCount > 1";
			return false;
		}
		if (paired)
		{
			err = "QNN attention supports LAYER_STANDARD and LAYER_SO3_EQUIVARIANT only";
			return false;
		}
		if (cfg.attentionBlocks > hidden.size())
		{
			err = "QNN attentionBlocks exceeds the number of hidden layers";
			return false;
		}
	}
	if (cfg.lowRank > 0u && cfg.layerMode != QuaternionConfig::LAYER_STANDARD)
	{
		err = "QNN lowRank requires LAYER_STANDARD";
		return false;
	}
	if (cfg.speciesCount > 0u && cfg.inputPacking != QuaternionConfig::PACK_GROUPS_OF_4)
	{
		err = "QNN speciesCount requires PACK_GROUPS_OF_4";
		return false;
	}
	return true;
}

void assign_block(std::vector<Quaternion>& w,
                  std::vector<Quaternion>& m,
                  std::vector<Quaternion>& v,
                  std::vector<Quaternion>& g,
                  size_t count)
{
	w.assign(count, Quaternion::zero());
	m.assign(count, Quaternion::zero());
	v.assign(count, Quaternion::zero());
	g.assign(count, Quaternion::zero());
}

} // namespace

void NNetwork::TensorQNNState::reset()
{
	initialized = false;
	realInputSize = 0u;
	realOutSize = 0u;
	inputPackingMode = 0u;
	outputReadoutMode = 0u;
	layerMode = 0u;
	activationMode = 0u;
	normMode = 0u;
	residual = 0u;
	lowRank = 0u;
	speciesCount = 0u;
	tokenCount = 1u;
	attentionBlocks = 0u;
	tokenReadoutMode = 0u;
	plainDense = false;
	qSizes.clear();
	T.clear();
	attn.clear();
	speciesW.clear();
	speciesVW.clear();
	speciesV2W.clear();
	speciesGW.clear();
	z.clear();
	a.clear();
	delta.clear();
	eqL.clear();
	eqR.clear();
	actOut.clear();
	attnIn.clear();
	preNorm.clear();
	lrMid.clear();
	pooled.clear();
	pooledGrad.clear();
	tokenValid.clear();
	speciesIds.clear();
	cudaPendingRows.clear();
	keepMasks.clear();
	keepScales.clear();
	gradA.clear();
	softmaxLogits.clear();
	softmaxProbs.clear();
	outReadout.clear();
	batchCount = 0u;
	optimizerStep = 0ULL;
}

bool NNetwork::TensorQNNState::layerHasResidual(unsigned int layer) const
{
	return (residual != 0u) &&
	       (layer >= 1u) &&
	       (static_cast<size_t>(layer) + 1u < qSizes.size()) &&
	       (qSizes[layer] == qSizes[layer - 1u]);
}

const NNetwork::TensorQNNState::AttentionBlock* NNetwork::TensorQNNState::attentionAfter(unsigned int layer) const
{
	for (size_t b = 0u; b < attn.size(); ++b)
	{
		if (attn[b].layer == layer)
			return &attn[b];
	}
	return NULL;
}

bool NNetwork::TensorQNNState::matches(const QuaternionConfig& cfg,
                                       unsigned int realIn,
                                       unsigned int realOut,
                                       const NNInfo& skeleton) const
{
	if (!initialized)
		return false;
	// The remaining checks of derive_layout depend only on values compared
	// below, and the stored ones passed them in configure().
	QnnEnds ends;
	if (derive_ends(cfg, realIn, realOut, ends) != NULL)
		return false;
	const int hiddenLayers = skeleton.numHiddenLayers();
	if (hiddenLayers < 0 || qSizes.size() != static_cast<size_t>(hiddenLayers) + 2u ||
	    qSizes[0] != ends.qIn || qSizes.back() != ends.qOut)
		return false;
	for (int l = 0; l < hiddenLayers; ++l)
	{
		const int width = skeleton.getHiddenLayerSize(static_cast<unsigned int>(l));
		if (qSizes[static_cast<size_t>(l) + 1u] != (width > 0 ? static_cast<unsigned int>(width) : 0u))
			return false;
	}
	return realInputSize == realIn &&
	       realOutSize == realOut &&
	       inputPackingMode == static_cast<unsigned int>(cfg.inputPacking) &&
	       outputReadoutMode == static_cast<unsigned int>(cfg.outputReadout) &&
	       layerMode == static_cast<unsigned int>(cfg.layerMode) &&
	       activationMode == static_cast<unsigned int>(cfg.activationMode) &&
	       normMode == static_cast<unsigned int>(cfg.normMode) &&
	       residual == (cfg.residual ? 1u : 0u) &&
	       lowRank == cfg.lowRank &&
	       speciesCount == cfg.speciesCount &&
	       tokenCount == ends.tokens &&
	       attentionBlocks == cfg.attentionBlocks &&
	       tokenReadoutMode == static_cast<unsigned int>(
	                               ends.perToken ? QuaternionConfig::TOKEN_READOUT_PER_TOKEN
	                                             : QuaternionConfig::TOKEN_READOUT_POOLED_MEAN);
}

bool NNetwork::TensorQNNState::configure(const QuaternionConfig& cfg,
                                         unsigned int realIn,
                                         unsigned int realOut,
                                         const std::vector<unsigned int>& hidden,
                                         std::string& err)
{
	QnnLayout layout;
	if (!derive_layout(cfg, realIn, realOut, hidden, layout, err))
		return false;

	reset();
	realInputSize = realIn;
	realOutSize = realOut;
	inputPackingMode = static_cast<unsigned int>(cfg.inputPacking);
	outputReadoutMode = static_cast<unsigned int>(cfg.outputReadout);
	layerMode = static_cast<unsigned int>(cfg.layerMode);
	activationMode = static_cast<unsigned int>(cfg.activationMode);
	normMode = static_cast<unsigned int>(cfg.normMode);
	residual = cfg.residual ? 1u : 0u;
	lowRank = cfg.lowRank;
	speciesCount = cfg.speciesCount;
	tokenCount = layout.tokens;
	attentionBlocks = cfg.attentionBlocks;
	tokenReadoutMode = static_cast<unsigned int>(
	    layout.perToken ? QuaternionConfig::TOKEN_READOUT_PER_TOKEN
	                    : QuaternionConfig::TOKEN_READOUT_POOLED_MEAN);
	qSizes = layout.sizes;

	const bool paired = isPaired();
	const bool bilinear = paired || (layerMode == static_cast<unsigned int>(QuaternionConfig::LAYER_SO3_EQUIVARIANT));
	const size_t numLayers = qSizes.size();
	const size_t lastLayer = numLayers - 1u;
	const size_t numTransitions = numLayers - 1u;
	const size_t tokens = static_cast<size_t>(tokenCount);
	const size_t outTokens = layout.perToken ? tokens : 1u;

	T.resize(numTransitions);
	lrMid.resize(numTransitions);
	for (size_t t = 0u; t < numTransitions; ++t)
	{
		Transition& tr = T[t];
		tr.qIn = qSizes[t];
		tr.qOut = qSizes[t + 1u];
		tr.rank = (lowRank > 0u && lowRank < std::min(tr.qIn, tr.qOut)) ? lowRank : 0u;

		size_t wCount = static_cast<size_t>(tr.qOut) * static_cast<size_t>(tr.qIn);
		if (paired)
			wCount /= 2u;
		else if (tr.rank > 0u)
			wCount = static_cast<size_t>(tr.rank) * static_cast<size_t>(tr.qIn);
		assign_block(tr.W, tr.vW, tr.v2W, tr.gW, wCount);
		assign_block(tr.bias, tr.vBias, tr.v2Bias, tr.gBias, tr.qOut);
		if (tr.rank > 0u)
		{
			assign_block(tr.U, tr.vU, tr.v2U, tr.gU,
			             static_cast<size_t>(tr.qOut) * static_cast<size_t>(tr.rank));
			const size_t rowTokens = (t + 1u == lastLayer) ? outTokens : tokens;
			lrMid[t].assign(rowTokens * static_cast<size_t>(tr.rank), Quaternion::zero());
		}
	}

	attn.resize(attentionBlocks);
	for (unsigned int b = 0u; b < attentionBlocks; ++b)
	{
		AttentionBlock& blk = attn[b];
		blk.layer = b + 1u;
		blk.width = qSizes[blk.layer];
		const size_t wCount = static_cast<size_t>(blk.width) * static_cast<size_t>(blk.width);
		Transition* proj[3] = { &blk.q, &blk.k, &blk.v };
		for (unsigned int p = 0u; p < 3u; ++p)
		{
			proj[p]->qIn = blk.width;
			proj[p]->qOut = blk.width;
			assign_block(proj[p]->W, proj[p]->vW, proj[p]->v2W, proj[p]->gW, wCount);
		}
		blk.Q.assign(tokens * blk.width, Quaternion::zero());
		blk.K.assign(tokens * blk.width, Quaternion::zero());
		blk.V.assign(tokens * blk.width, Quaternion::zero());
		blk.alpha.assign(tokens * tokens, 0.0f);
	}

	if (speciesCount > 0u)
	{
		assign_block(speciesW, speciesVW, speciesV2W, speciesGW,
		             static_cast<size_t>(speciesCount) * static_cast<size_t>(qSizes[0]));
	}

	z.resize(numLayers);
	a.resize(numLayers);
	delta.resize(numLayers);
	actOut.resize(numLayers);
	attnIn.resize(numLayers);
	preNorm.resize(numLayers);
	if (bilinear)
	{
		eqL.resize(numLayers);
		eqR.resize(numLayers);
	}
	for (size_t li = 0u; li < numLayers; ++li)
	{
		const size_t count = ((li == lastLayer) ? outTokens : tokens) * static_cast<size_t>(qSizes[li]);
		a[li].assign(count, Quaternion::zero());
		delta[li].assign(count, Quaternion::zero());
		if (li == 0u)
			continue;
		z[li].assign(count, Quaternion::zero());
		if (bilinear)
		{
			eqL[li].assign(count, Quaternion::zero());
			eqR[li].assign(count, Quaternion::zero());
		}
		if (li == lastLayer)
			continue;

		const unsigned int layer = static_cast<unsigned int>(li);
		const bool hasAttention = (attentionAfter(layer) != NULL);
		const bool hasNorm = (normMode != static_cast<unsigned int>(QuaternionConfig::NORM_NONE));
		if (layerHasResidual(layer) || hasAttention || hasNorm)
			actOut[li].assign(count, Quaternion::zero());
		if (hasAttention)
			attnIn[li].assign(count, Quaternion::zero());
		if (hasNorm)
			preNorm[li].assign(count, Quaternion::zero());
	}

	if (tokenCount > 1u && !layout.perToken)
	{
		pooled.assign(qSizes[lastLayer - 1u], Quaternion::zero());
		pooledGrad.assign(qSizes[lastLayer - 1u], Quaternion::zero());
	}
	tokenValid.assign(tokens, 1u);
	speciesIds.assign(tokens * static_cast<size_t>(qSizes[0]), 0u);
	outReadout.assign(realOut, 0.0f);

	plainDense = (tokenCount == 1u) && !paired && speciesW.empty() && attn.empty();
	for (size_t t = 0u; t < numTransitions; ++t)
		plainDense = plainDense && (T[t].rank == 0u);
	for (size_t li = 0u; li < numLayers; ++li)
		plainDense = plainDense && actOut[li].empty();

	batchCount = 0u;
	optimizerStep = 0ULL;
	return true;
}

void NNetwork::TensorQNNState::collectParams(std::vector<ParamBlock>& out)
{
	out.clear();
	out.reserve((T.size() * 3u) + (attn.size() * 3u) + 1u);
	for (size_t t = 0u; t < T.size(); ++t)
	{
		Transition& tr = T[t];
		const unsigned int layer = static_cast<unsigned int>(t);
		out.push_back(ParamBlock(tr.W, tr.vW, tr.v2W, tr.gW, layer, true));
		out.push_back(ParamBlock(tr.bias, tr.vBias, tr.v2Bias, tr.gBias, layer, false));
		if (tr.rank > 0u)
			out.push_back(ParamBlock(tr.U, tr.vU, tr.v2U, tr.gU, layer, true));
	}
	for (size_t b = 0u; b < attn.size(); ++b)
	{
		AttentionBlock& blk = attn[b];
		// The block follows hidden layer `layer`, i.e. transition layer - 1.
		const unsigned int layer = blk.layer - 1u;
		out.push_back(ParamBlock(blk.q.W, blk.q.vW, blk.q.v2W, blk.q.gW, layer, true));
		out.push_back(ParamBlock(blk.k.W, blk.k.vW, blk.k.v2W, blk.k.gW, layer, true));
		out.push_back(ParamBlock(blk.v.W, blk.v.vW, blk.v.v2W, blk.v.gW, layer, true));
	}
	if (!speciesW.empty())
		out.push_back(ParamBlock(speciesW, speciesVW, speciesV2W, speciesGW, 0u, false));
}
