// Unit tests for the extended TYPE_QNN engine: vector readout, normalization,
// residuals, species embedding, low-rank factors, token/attention mode and the
// paired (dual-quaternion, Cl(3,0)) equivariant layers.
#include "qnn-ext-test.h"
#include "../../unit-test.h"

#include "../../../Backend/Machine Learning/main.h"
#include "../../../Backend/Machine Learning/DataObjects/NumberInput.h"
#include "../../../Backend/Machine Learning/GMath/gmath.h"
#include "../../../Backend/Machine Learning/GMath/quaternion.h"
#include "../../../Backend/Machine Learning/Networks/network.h"
#include "../../../Backend/Machine Learning/Networks/qnn_ops.h"
#include "../../../Backend/Machine Learning/State/Terminator.h"
#include "../../../Backend/Machine Learning/Structure/hiddenlayerinfo.h"
#include "../../../Backend/Machine Learning/Structure/inputlayerinfo.h"
#include "../../../Backend/Machine Learning/Structure/nninfo.h"
#include "../../../Backend/Machine Learning/Structure/outputlayerinfo.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using glades::Quaternion;
using glades::QuaternionConfig;

typedef std::vector<Quaternion> QuatVec;

const float kProbeLr = 1e-3f;

glades::NNInfo* make_info(const char* name,
                          float lr,
                          const std::vector<unsigned int>& hidden,
                          int hiddenAct,
                          unsigned int realOut,
                          int outAct,
                          int batchSize = 1,
                          int outType = glades::OutputLayerInfo::REGRESSION)
{
	shmea::GPointer<glades::InputLayerInfo> in(new glades::InputLayerInfo(
	    batchSize, lr, 0.0f, 0.0f, 0.0f, 0.0f, hiddenAct, 1.0f));
	std::vector< shmea::GPointer<glades::HiddenLayerInfo> > layers;
	for (size_t i = 0u; i < hidden.size(); ++i)
	{
		const int act = (i + 1u == hidden.size()) ? outAct : hiddenAct;
		layers.push_back(shmea::GPointer<glades::HiddenLayerInfo>(new glades::HiddenLayerInfo(
		    static_cast<int>(hidden[i]), lr, 0.0f, 0.0f, 0.0f, 0.0f, act, 1.0f)));
	}
	shmea::GPointer<glades::OutputLayerInfo> out(new glades::OutputLayerInfo(
	    static_cast<int>(realOut), outType));
	return new glades::NNInfo(shmea::GString(name), in, layers, out);
}

std::vector<unsigned int> widths(unsigned int a, unsigned int b)
{
	std::vector<unsigned int> v;
	v.push_back(a);
	if (b > 0u)
		v.push_back(b);
	return v;
}

// One network configuration under test.
struct NetCase
{
	const char* label;
	QuaternionConfig qnn;
	std::vector<unsigned int> hidden;
	unsigned int realIn;
	unsigned int realOut;
	// Real lanes are species ids (cycled over 1..speciesCount-1; token `paddingToken`
	// gets id 0 when >= 0).
	int paddingToken;
	// Dual-quaternion layers: start from a non-zero scalar coupling mu
	// (set_dual_coupling) instead of the initial value 0.
	bool nonzeroDualCoupling;

	NetCase() : label(""), realIn(0u), realOut(0u), paddingToken(-1), nonzeroDualCoupling(false) {}
};

glades::NNetwork* build_net(const NetCase& nc, uint64_t seed, float lr)
{
	glades::NNInfo* info = make_info("qnn_ext", lr, nc.hidden, glades::GMath::TANH, nc.realOut, glades::GMath::LINEAR);
	glades::NNetwork* net = new glades::NNetwork(info, glades::NNetwork::TYPE_QNN);
	delete info;
	net->setSeed(seed);
	glades::TrainingConfig cfg = net->getTrainingConfig();
	cfg.optimizer.type = glades::OptimizerConfig::SGD_MOMENTUM;
	cfg.perElementGradClip = 0.0f;
	cfg.globalGradClipNorm = 0.0f;
	cfg.qnn = nc.qnn;
	ASSERT("Extended QNN setTrainingConfig succeeds", net->setTrainingConfig(cfg).ok());
	return net;
}

// Random input row; species ids overwrite the real lanes when configured.
std::vector<float> make_input(const NetCase& nc, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	std::vector<float> x(nc.realIn, 0.0f);
	for (unsigned int i = 0u; i < nc.realIn; ++i)
		x[i] = glades::rng::uniform_float(eng, -1.0f, 1.0f);
	if (nc.qnn.speciesCount > 0u)
	{
		const unsigned int tokens = (nc.qnn.tokenCount > 1u) ? nc.qnn.tokenCount : 1u;
		const unsigned int qPerToken = (nc.realIn / 4u) / tokens;
		for (unsigned int q = 0u; q < nc.realIn / 4u; ++q)
		{
			const unsigned int tok = q / qPerToken;
			const bool padded = (nc.paddingToken >= 0) && (tok == static_cast<unsigned int>(nc.paddingToken));
			x[q * 4u] = padded ? 0.0f : static_cast<float>(1u + ((tok + q) % (nc.qnn.speciesCount - 1u)));
		}
	}
	return x;
}

std::vector<float> make_target(unsigned int realOut, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	std::vector<float> y(realOut, 0.0f);
	for (unsigned int k = 0u; k < realOut; ++k)
		y[k] = glades::rng::uniform_float(eng, -0.8f, 0.8f);
	return y;
}

void fill_single(glades::NumberInput& di, const std::vector<float>& x, const std::vector<float>& y)
{
	di.trainMatrix = shmea::GMatrix(1, shmea::GVector<float>(x.size(), 0.0f));
	di.trainExpectedMatrix = shmea::GMatrix(1, shmea::GVector<float>(y.size(), 0.0f));
	for (size_t i = 0u; i < x.size(); ++i)
		di.trainMatrix[0][i] = x[i];
	for (size_t k = 0u; k < y.size(); ++k)
		di.trainExpectedMatrix[0][k] = y[k];
	di.testMatrix = di.trainMatrix;
	di.testExpectedMatrix = di.trainExpectedMatrix;
	di.loaded = true;
}

std::vector<float> predict(glades::NNetwork& net, const std::vector<float>& x, unsigned int realOut)
{
	glades::NumberInput di;
	fill_single(di, x, std::vector<float>(realOut, 0.0f));
	ASSERT("Extended QNN single-row test succeeds", net.test(&di).ok());
	shmea::GList res = net.getResults();
	ASSERT("Extended QNN result size matches", res.size() == realOut * 2u);
	std::vector<float> out(realOut, 0.0f);
	for (unsigned int k = 0u; k < realOut; ++k)
		out[k] = res.getFloat(k * 2u + 1u);
	return out;
}

// The dual scalar coupling z1.r += mu * z2.r is initialized with mu = 0, which
// zeroes the backward path through it. Gives every node a coupling of
// magnitude 0.3..0.8 with alternating sign. `biases` are the bias arrays of
// the transitions of an already allocated dual-quaternion network.
void set_dual_coupling(const std::vector<QuatVec*>& biases, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	for (size_t t = 0u; t < biases.size(); ++t)
	{
		QuatVec& bias = *biases[t];
		for (size_t m = 0u; m + 1u < bias.size(); m += 2u)
		{
			const float magnitude = glades::rng::uniform_float(eng, 0.3f, 0.8f);
			bias[m].k = (((m / 2u) % 2u) == 0u) ? magnitude : -magnitude;
		}
	}
}

// Bias arrays of all transitions. A template so that the engine's private
// state type is only named by the test entry point, which is its friend.
template <typename QnnState>
std::vector<QuatVec*> transition_biases(QnnState& state)
{
	std::vector<QuatVec*> biases;
	for (size_t t = 0u; t < state.T.size(); ++t)
		biases.push_back(&state.T[t].bias);
	return biases;
}

// Regression loss the engine differentiates: sum_k (pred_k - y_k)^2.
double squared_error(glades::NNetwork& net, const std::vector<float>& x, const std::vector<float>& y)
{
	const std::vector<float> p = predict(net, x, static_cast<unsigned int>(y.size()));
	double loss = 0.0;
	for (size_t k = 0u; k < y.size(); ++k)
	{
		const double d = static_cast<double>(p[k]) - static_cast<double>(y[k]);
		loss += d * d;
	}
	return loss;
}

// Compares analytic gradients with central finite differences of the engine's
// own forward pass for (a sample of) every component of every parameter array.
void check_gradients(const char* label,
                     glades::NNetwork& net,
                     const std::vector<float>& x,
                     const std::vector<float>& y,
                     const std::vector<QuatVec*>& weights,
                     const std::vector<QuatVec>& analytic)
{
	const float eps = 2e-3f;
	unsigned int checked = 0u;
	unsigned int failures = 0u;
	double maxErr = 0.0;
	double maxGrad = 0.0;

	for (size_t b = 0u; b < weights.size(); ++b)
	{
		QuatVec& w = *weights[b];
		const size_t stride = (w.size() > 16u) ? (w.size() / 16u) : 1u;
		for (size_t idx = 0u; idx < w.size(); idx += stride)
		{
			for (unsigned int lane = 0u; lane < 4u; ++lane)
			{
				const float base = w[idx].component(lane);
				w[idx].setComponent(lane, base + eps);
				const double lossPlus = squared_error(net, x, y);
				w[idx].setComponent(lane, base - eps);
				const double lossMinus = squared_error(net, x, y);
				w[idx].setComponent(lane, base);

				const double fd = (lossPlus - lossMinus) / (2.0 * static_cast<double>(eps));
				const double an = static_cast<double>(analytic[b][idx].component(lane));
				const double err = fabs(fd - an);
				const double scale = (fabs(fd) > fabs(an)) ? fabs(fd) : fabs(an);
				if (err > maxErr)
					maxErr = err;
				if (fabs(an) > maxGrad)
					maxGrad = fabs(an);
				if (err > 3e-3 + 0.03 * scale)
				{
					if (failures < 5u)
						printf("    grad mismatch block=%u idx=%u lane=%u analytic=%.6f fd=%.6f\n",
						       static_cast<unsigned int>(b), static_cast<unsigned int>(idx), lane, an, fd);
					++failures;
				}
				++checked;
			}
		}
	}
	printf("  [grad] %-58s blocks=%u checked=%u max_err=%.2e max_grad=%.2e\n",
	       label, static_cast<unsigned int>(weights.size()), checked, maxErr, maxGrad);
	ASSERT(label, failures == 0u);
	ASSERT("Gradient check exercises non-trivial gradients", maxGrad > 1e-3);
}

Quaternion random_unit(glades::rng::Engine& eng)
{
	return Quaternion(glades::rng::standard_normal(eng), glades::rng::standard_normal(eng),
	                  glades::rng::standard_normal(eng), glades::rng::standard_normal(eng)).normalized();
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b)
{
	double m = 0.0;
	for (size_t i = 0u; i < a.size() && i < b.size(); ++i)
	{
		const double d = fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
		if (d > m)
			m = d;
	}
	return m;
}

// Rows are sequences of quaternions (4 reals each).
QuatVec to_quats(const std::vector<float>& v)
{
	QuatVec q(v.size() / 4u);
	for (size_t i = 0u; i < q.size(); ++i)
		q[i] = Quaternion(v[i * 4u], v[i * 4u + 1u], v[i * 4u + 2u], v[i * 4u + 3u]);
	return q;
}

std::vector<float> from_quats(const QuatVec& q)
{
	std::vector<float> v(q.size() * 4u, 0.0f);
	for (size_t i = 0u; i < q.size(); ++i)
	{
		v[i * 4u] = q[i].r;
		v[i * 4u + 1u] = q[i].i;
		v[i * 4u + 2u] = q[i].j;
		v[i * 4u + 3u] = q[i].k;
	}
	return v;
}

enum Symmetry
{
	SYM_SO3,
	SYM_SE3_ADJOINT,
	SYM_O3_IMPROPER
};

// Applies the group element to a row of quaternions (pairs for the paired modes).
QuatVec act_on(const QuatVec& q, Symmetry sym, const Quaternion& u, const Quaternion& t)
{
	QuatVec out(q.size());
	if (sym == SYM_SO3)
	{
		for (size_t i = 0u; i < q.size(); ++i)
			out[i] = Quaternion::conjugateAction(u, q[i]);
		return out;
	}
	for (size_t i = 0u; i + 1u < q.size(); i += 2u)
	{
		if (sym == SYM_SE3_ADJOINT)
			glades::qnn_ops::dualAdjoint(u, t, q[i], q[i + 1u], out[i], out[i + 1u]);
		else
			glades::qnn_ops::cl3Action(u, true, q[i], q[i + 1u], out[i], out[i + 1u]);
	}
	return out;
}

// Applies the group element to a real output row according to its readout.
std::vector<float> act_on_output(const std::vector<float>& y,
                                 QuaternionConfig::OutputReadoutMode readout,
                                 Symmetry sym, const Quaternion& u, const Quaternion& t)
{
	if (readout == QuaternionConfig::READOUT_SPLIT_COMPONENTS)
		return from_quats(act_on(to_quats(y), sym, u, t));

	std::vector<float> out(y);
	if (readout == QuaternionConfig::READOUT_VECTOR_PART)
	{
		// Triples are pure vectors (SO(3) cases only).
		for (size_t k = 0u; k + 2u < y.size(); k += 3u)
		{
			const Quaternion v = Quaternion::conjugateAction(u, Quaternion(0.0f, y[k], y[k + 1u], y[k + 2u]));
			out[k] = v.i;
			out[k + 1u] = v.j;
			out[k + 2u] = v.k;
		}
		return out;
	}
	// Real-part readout: invariant scalars in every mode (one per node for the
	// paired modes).
	return out;
}

// max over trials of |f(g x) - g f(x)|. Inputs are split-component rows.
double symmetry_error(glades::NNetwork& net, const NetCase& nc, Symmetry sym, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	double maxErr = 0.0;
	for (unsigned int trial = 0u; trial < 8u; ++trial)
	{
		const std::vector<float> x = make_input(nc, seed + 17u * trial);
		const Quaternion u = random_unit(eng);
		const Quaternion t(0.0f, glades::rng::uniform_float(eng, -1.0f, 1.0f),
		                   glades::rng::uniform_float(eng, -1.0f, 1.0f),
		                   glades::rng::uniform_float(eng, -1.0f, 1.0f));
		const std::vector<float> gx = from_quats(act_on(to_quats(x), sym, u, t));
		const std::vector<float> fOfGx = predict(net, gx, nc.realOut);
		const std::vector<float> gOfFx =
		    act_on_output(predict(net, x, nc.realOut), nc.qnn.outputReadout, sym, u, t);
		const double err = max_abs_diff(fOfGx, gOfFx);
		if (err > maxErr)
			maxErr = err;
	}
	return maxErr;
}

void remove_model_dir(const std::string& name)
{
	const std::string dir = "database/models/" + name;
	(void)::remove((dir + "/manifest.txt").c_str());
	(void)::remove((dir + "/nninfo.csv").c_str());
	(void)::remove((dir + "/weights.bin").c_str());
	(void)::rmdir(dir.c_str());
}

// The configurations exercised by the gradient, symmetry and persistence tests.
std::vector<NetCase> make_cases()
{
	std::vector<NetCase> cases;

	NetCase c;
	c.label = "standard split + vector readout + residual + LayerNorm";
	c.hidden = widths(3u, 3u);
	c.realIn = 12u;
	c.realOut = 6u;
	c.qnn.outputReadout = QuaternionConfig::READOUT_VECTOR_PART;
	c.qnn.residual = true;
	c.qnn.normMode = QuaternionConfig::NORM_LAYER;
	cases.push_back(c);

	c = NetCase();
	c.label = "standard split + low-rank(2) + residual";
	c.hidden = widths(4u, 4u);
	c.realIn = 16u;
	c.realOut = 4u;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.lowRank = 2u;
	c.qnn.residual = true;
	cases.push_back(c);

	c = NetCase();
	c.label = "SO(3) polar + rotor norm + residual + vector readout";
	c.hidden = widths(3u, 3u);
	c.realIn = 12u;
	c.realOut = 6u;
	c.qnn.layerMode = QuaternionConfig::LAYER_SO3_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_VECTOR_PART;
	c.qnn.normMode = QuaternionConfig::NORM_ROTOR;
	c.qnn.residual = true;
	cases.push_back(c);

	c = NetCase();
	c.label = "SO(3) polar + species embedding (dense)";
	c.hidden = widths(3u, 2u);
	c.realIn = 12u;
	c.realOut = 4u;
	c.qnn.layerMode = QuaternionConfig::LAYER_SO3_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.speciesCount = 4u;
	cases.push_back(c);

	c = NetCase();
	c.label = "tokens(4) standard + attention(2) + residual + LayerNorm, pooled";
	c.hidden = widths(3u, 3u);
	c.realIn = 16u;
	c.realOut = 4u;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.tokenCount = 4u;
	c.qnn.attentionBlocks = 2u;
	c.qnn.residual = true;
	c.qnn.normMode = QuaternionConfig::NORM_LAYER;
	cases.push_back(c);

	c = NetCase();
	c.label = "tokens(4) SO(3) + attention + species + padding, pooled";
	c.hidden = widths(3u, 3u);
	c.realIn = 16u;
	c.realOut = 4u;
	c.paddingToken = 2;
	c.qnn.layerMode = QuaternionConfig::LAYER_SO3_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.tokenCount = 4u;
	c.qnn.attentionBlocks = 1u;
	c.qnn.speciesCount = 4u;
	c.qnn.residual = true;
	c.qnn.normMode = QuaternionConfig::NORM_LAYER;
	cases.push_back(c);

	c = NetCase();
	c.label = "tokens(3) SO(3) + attention, per-token split readout";
	c.hidden = widths(3u, 0u);
	c.realIn = 12u;
	c.realOut = 12u;
	c.qnn.layerMode = QuaternionConfig::LAYER_SO3_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.tokenCount = 3u;
	c.qnn.attentionBlocks = 1u;
	c.qnn.tokenReadout = QuaternionConfig::TOKEN_READOUT_PER_TOKEN;
	cases.push_back(c);

	c = NetCase();
	c.label = "dual-quaternion SE(3) polar + rotor norm + residual";
	c.hidden = widths(4u, 4u);
	c.realIn = 16u;
	c.realOut = 8u;
	c.qnn.layerMode = QuaternionConfig::LAYER_SE3_DUAL_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.normMode = QuaternionConfig::NORM_ROTOR;
	c.qnn.residual = true;
	cases.push_back(c);

	c = NetCase();
	c.label = "Cl(3,0) O(3) polar + LayerNorm + residual";
	c.hidden = widths(4u, 4u);
	c.realIn = 16u;
	c.realOut = 8u;
	c.qnn.layerMode = QuaternionConfig::LAYER_CL3_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.qnn.normMode = QuaternionConfig::NORM_LAYER;
	c.qnn.residual = true;
	cases.push_back(c);

	// Appended last: other tests address the cases above by index.
	c = NetCase();
	c.label = "dual-quaternion SE(3) polar, scalar coupling mu != 0";
	c.hidden = widths(4u, 4u);
	c.realIn = 16u;
	c.realOut = 8u;
	c.qnn.layerMode = QuaternionConfig::LAYER_SE3_DUAL_EQUIVARIANT;
	c.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
	c.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
	c.nonzeroDualCoupling = true;
	cases.push_back(c);

	return cases;
}

} // namespace

void QNNExtUnitTest()
{
	glades::init();

	printf("============================================================\n");
	printf("Extended Quaternion Neural Network (TYPE_QNN) Unit Tests\n");
	printf("============================================================\n");

	// --- Readout helpers -------------------------------------------------
	{
		ASSERT("Vector readout packs 3 reals per quaternion",
		       glades::quaternionOutputCount(7u, glades::QUAT_READOUT_VECTOR_PART) == 3u);
		const float src[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
		Quaternion q[2];
		glades::encodeTargetsToQuaternions(src, 5u, 5u, glades::QUAT_READOUT_VECTOR_PART, q, 2u);
		ASSERT("Vector readout leaves the real lane empty", q[0].r == 0.0f && q[1].r == 0.0f);
		ASSERT("Vector readout fills (i, j, k) in order",
		       q[0].i == 1.0f && q[0].j == 2.0f && q[0].k == 3.0f && q[1].i == 4.0f && q[1].j == 5.0f);
		float back[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
		glades::decodeQuaternionsToReal(q, 2u, glades::QUAT_READOUT_VECTOR_PART, back, 5u);
		bool same = true;
		for (unsigned int k = 0u; k < 5u; ++k)
			same = same && (back[k] == src[k]);
		ASSERT("Vector readout decode inverts encode", same);
		unsigned int qIdx = 0u;
		unsigned int lane = 0u;
		glades::quaternionReadoutSlot(4u, glades::QUAT_READOUT_VECTOR_PART, qIdx, lane);
		ASSERT("Vector readout slot of output 4 is quaternion 1 lane j", qIdx == 1u && lane == 2u);
	}

	// --- Paired algebra helpers -------------------------------------------
	{
		glades::rng::Engine eng;
		glades::rng::seed_engine(eng, 4242u);
		const Quaternion u = random_unit(eng);
		const Quaternion t(0.0f, 0.3f, -0.7f, 0.5f);
		const Quaternion x1(0.4f, 0.2f, -0.6f, 0.1f), x2(-0.3f, 0.5f, 0.2f, -0.4f);
		const Quaternion y1(-0.1f, 0.7f, 0.3f, -0.2f), y2(0.6f, -0.1f, 0.4f, 0.3f);

		// The adjoint action is an algebra automorphism: Ad(x y) = Ad(x) Ad(y).
		Quaternion p1, p2, ap1, ap2, ax1, ax2, ay1, ay2, q1, q2;
		glades::qnn_ops::pairMul(x1, x2, y1, y2, 0.0f, p1, p2);
		glades::qnn_ops::dualAdjoint(u, t, p1, p2, ap1, ap2);
		glades::qnn_ops::dualAdjoint(u, t, x1, x2, ax1, ax2);
		glades::qnn_ops::dualAdjoint(u, t, y1, y2, ay1, ay2);
		glades::qnn_ops::pairMul(ax1, ax2, ay1, ay2, 0.0f, q1, q2);
		ASSERT("Dual-quaternion adjoint action is an automorphism",
		       (ap1 - q1).norm() < 1e-5f && (ap2 - q2).norm() < 1e-5f);

		// (omega, v) -> (R omega, R v + t x R omega); scalars are invariant.
		const Quaternion rOmega = Quaternion::rotateVec(u, Quaternion(0.0f, x1.i, x1.j, x1.k));
		const Quaternion rV = Quaternion::rotateVec(u, Quaternion(0.0f, x2.i, x2.j, x2.k));
		const Quaternion cross(0.0f,
		                       t.j * rOmega.k - t.k * rOmega.j,
		                       t.k * rOmega.i - t.i * rOmega.k,
		                       t.i * rOmega.j - t.j * rOmega.i);
		const Quaternion expect2 = Quaternion(x2.r, rV.i + cross.i, rV.j + cross.j, rV.k + cross.k);
		ASSERT("Adjoint action keeps both scalars", fabsf(ax1.r - x1.r) < 1e-6f && fabsf(ax2.r - x2.r) < 1e-6f);
		ASSERT("Adjoint action rotates the real vector part",
		       (Quaternion(0.0f, ax1.i, ax1.j, ax1.k) - rOmega).norm() < 1e-5f);
		ASSERT("Adjoint action maps v to R v + t x R omega", (ax2 - expect2).norm() < 1e-5f);

		// Cl(3,0): the product of two vectors has scalar part a.b, and the
		// O(3) action is an automorphism of the geometric product.
		const Quaternion zero = Quaternion::zero();
		const Quaternion a(0.0f, 0.2f, -0.5f, 0.9f), b(0.0f, 0.7f, 0.1f, -0.3f);
		Quaternion g1, g2;
		glades::qnn_ops::pairMul(zero, a, zero, b, -1.0f, g1, g2);
		ASSERT("Cl(3,0) vector product has scalar part a.b",
		       fabsf(g1.r - glades::qnn_ops::dot3(a, b)) < 1e-6f && g2.norm() < 1e-6f);
		glades::qnn_ops::pairMul(x1, x2, y1, y2, -1.0f, p1, p2);
		glades::qnn_ops::cl3Action(u, true, p1, p2, ap1, ap2);
		glades::qnn_ops::cl3Action(u, true, x1, x2, ax1, ax2);
		glades::qnn_ops::cl3Action(u, true, y1, y2, ay1, ay2);
		glades::qnn_ops::pairMul(ax1, ax2, ay1, ay2, -1.0f, q1, q2);
		ASSERT("Cl(3,0) improper O(3) action is an automorphism",
		       (ap1 - q1).norm() < 1e-5f && (ap2 - q2).norm() < 1e-5f);
	}

	const std::vector<NetCase> cases = make_cases();

	// --- Analytical gradients vs finite differences ------------------------
	for (size_t ci = 0u; ci < cases.size(); ++ci)
	{
		const NetCase& nc = cases[ci];
		glades::NNetwork* net = build_net(nc, 900u + ci, kProbeLr);
		const std::vector<float> x = make_input(nc, 31u + ci);
		const std::vector<float> y = make_target(nc.realOut, 77u + ci);
		glades::NumberInput di;
		fill_single(di, x, y);
		ASSERT("Extended QNN init test() succeeds", net->test(&di).ok());
		if (nc.nonzeroDualCoupling)
			set_dual_coupling(transition_biases(net->tensorQnn), 4100u + ci);

		std::vector<glades::NNetwork::TensorQNNState::ParamBlock> blocks;
		net->tensorQnn.collectParams(blocks);
		std::vector<QuatVec*> weights;
		std::vector<QuatVec> original;
		for (size_t b = 0u; b < blocks.size(); ++b)
		{
			weights.push_back(blocks[b].w);
			original.push_back(*blocks[b].w);
		}

		// One plain SGD step (momentum 0, no decay, no clipping): the velocity
		// buffers then hold lr * gradient.
		glades::Terminator term;
		term.setEpoch(1);
		ASSERT("Extended QNN setTerminator succeeds", net->setTerminator(term).ok());
		ASSERT("Extended QNN 1-step train succeeds", net->train(&di).ok());
		std::vector<QuatVec> analytic(blocks.size());
		for (size_t b = 0u; b < blocks.size(); ++b)
		{
			analytic[b].resize(original[b].size());
			for (size_t i = 0u; i < original[b].size(); ++i)
			{
				analytic[b][i] = (*blocks[b].m)[i] / kProbeLr;
				(*blocks[b].m)[i] = Quaternion::zero();
			}
			*blocks[b].w = original[b];
		}

		check_gradients(nc.label, *net, x, y, weights, analytic);
		delete net;
	}

	// --- Exact symmetry of the equivariant modes ---------------------------
	for (size_t ci = 0u; ci < cases.size(); ++ci)
	{
		const NetCase& nc = cases[ci];
		Symmetry sym = SYM_SO3;
		double tol = 5e-5;
		if (nc.qnn.layerMode == QuaternionConfig::LAYER_STANDARD)
			continue;
		if (nc.qnn.layerMode == QuaternionConfig::LAYER_SE3_DUAL_EQUIVARIANT)
		{
			sym = SYM_SE3_ADJOINT;
			tol = 5e-4;
		}
		else if (nc.qnn.layerMode == QuaternionConfig::LAYER_CL3_EQUIVARIANT)
		{
			sym = SYM_O3_IMPROPER;
		}
		glades::NNetwork* net = build_net(nc, 1300u + ci, kProbeLr);
		if (nc.nonzeroDualCoupling)
		{
			const std::vector<float> probe = make_input(nc, 499u);
			const std::vector<float> uncoupled = predict(*net, probe, nc.realOut);
			set_dual_coupling(transition_biases(net->tensorQnn), 4200u + ci);
			ASSERT("Dual scalar coupling changes the outputs",
			       max_abs_diff(uncoupled, predict(*net, probe, nc.realOut)) > 1e-3);
		}
		const double err = symmetry_error(*net, nc, sym, 500u + ci);
		printf("  [symmetry] %-54s max |f(gx) - g f(x)| = %.3e\n", nc.label, err);
		ASSERT(nc.label, err < tol);
		delete net;
	}

	// Cl(3,0) outputs under parity. Split readout: the pseudoscalar (real lane of
	// the second quaternion) flips sign exactly. Real-part readout: one
	// invariant scalar per node, exactly unchanged by a mirror image.
	{
		NetCase nc;
		nc.label = "Cl(3,0) split readout (scalar, bivector | pseudoscalar, vector)";
		nc.hidden = widths(4u, 4u);
		nc.realIn = 16u;
		nc.realOut = 8u;
		nc.qnn.layerMode = QuaternionConfig::LAYER_CL3_EQUIVARIANT;
		nc.qnn.activationMode = QuaternionConfig::ACT_POLAR_TANH;
		nc.qnn.outputReadout = QuaternionConfig::READOUT_SPLIT_COMPONENTS;
		glades::NNetwork* net = build_net(nc, 2100u, kProbeLr);
		const double err = symmetry_error(*net, nc, SYM_O3_IMPROPER, 610u);
		const std::vector<float> out = predict(*net, make_input(nc, 611u), nc.realOut);
		printf("  [symmetry] %-54s max err = %.3e, pseudoscalar = %.4f\n", nc.label, err, out[4]);
		ASSERT("Cl(3,0) pseudoscalar is parity-odd and the scalar parity-even", err < 5e-5);
		ASSERT("Cl(3,0) pseudoscalar output is chirality-sensitive", fabsf(out[4]) > 1e-4f);
		delete net;

		nc.label = "Cl(3,0) real-part readout (three invariant scalars)";
		nc.realOut = 3u;
		nc.qnn.outputReadout = QuaternionConfig::READOUT_REAL_PART;
		net = build_net(nc, 2101u, kProbeLr);
		const double errReal = symmetry_error(*net, nc, SYM_O3_IMPROPER, 612u);
		printf("  [symmetry] %-54s max err = %.3e\n", nc.label, errReal);
		ASSERT("Cl(3,0) real-part outputs are O(3)-invariant", errReal < 5e-5);
		ASSERT("Paired real-part readout uses one node per output", net->tensorQnn.qSizes.back() == 6u);
		delete net;

		nc.label = "dual-quaternion real-part readout (three invariant scalars)";
		nc.qnn.layerMode = QuaternionConfig::LAYER_SE3_DUAL_EQUIVARIANT;
		net = build_net(nc, 2102u, kProbeLr);
		const double errDual = symmetry_error(*net, nc, SYM_SE3_ADJOINT, 613u);
		printf("  [symmetry] %-54s max err = %.3e\n", nc.label, errDual);
		ASSERT("Dual-quaternion real-part outputs are SE(3)-invariant", errDual < 5e-4);
		delete net;
	}

	// --- Token-mode structure ---------------------------------------------
	{
		// Pooled readout: invariant to token order and to padding contents.
		const NetCase& pooled = cases[5];
		glades::NNetwork* net = build_net(pooled, 1700u, kProbeLr);
		std::vector<float> x = make_input(pooled, 91u);
		const std::vector<float> base = predict(*net, x, pooled.realOut);

		std::vector<float> swapped(x);
		for (unsigned int c = 0u; c < 4u; ++c)
		{
			swapped[c] = x[12u + c];
			swapped[12u + c] = x[c];
		}
		ASSERT("Pooled token readout is permutation invariant",
		       max_abs_diff(base, predict(*net, swapped, pooled.realOut)) < 1e-5);

		std::vector<float> garbage(x);
		garbage[8u + 1u] = 9.0f;
		garbage[8u + 2u] = -7.0f;
		garbage[8u + 3u] = 3.0f;
		ASSERT("Padding token contents do not affect the output",
		       max_abs_diff(base, predict(*net, garbage, pooled.realOut)) == 0.0);
		delete net;

		// Per-token readout: permuting tokens permutes the outputs.
		const NetCase& perToken = cases[6];
		net = build_net(perToken, 1701u, kProbeLr);
		x = make_input(perToken, 92u);
		const std::vector<float> outBase = predict(*net, x, perToken.realOut);
		std::vector<float> xSwap(x);
		std::vector<float> expect(outBase);
		for (unsigned int c = 0u; c < 4u; ++c)
		{
			xSwap[c] = x[8u + c];
			xSwap[8u + c] = x[c];
			expect[c] = outBase[8u + c];
			expect[8u + c] = outBase[c];
		}
		ASSERT("Per-token readout is permutation equivariant",
		       max_abs_diff(expect, predict(*net, xSwap, perToken.realOut)) < 1e-5);
		delete net;
	}

	// --- Learning + persistence round trip ---------------------------------
	for (size_t ci = 0u; ci < cases.size(); ++ci)
	{
		const NetCase& nc = cases[ci];
		glades::NNetwork* net = build_net(nc, 2500u + ci, 0.02f);
		glades::TrainingConfig cfg = net->getTrainingConfig();
		cfg.optimizer.type = glades::OptimizerConfig::ADAMW;
		ASSERT("Extended QNN AdamW config succeeds", net->setTrainingConfig(cfg).ok());

		const unsigned int rows = 6u;
		glades::NumberInput di;
		di.trainMatrix = shmea::GMatrix(rows, shmea::GVector<float>(nc.realIn, 0.0f));
		di.trainExpectedMatrix = shmea::GMatrix(rows, shmea::GVector<float>(nc.realOut, 0.0f));
		std::vector< std::vector<float> > xs(rows), ys(rows);
		for (unsigned int r = 0u; r < rows; ++r)
		{
			xs[r] = make_input(nc, 3000u + 13u * r + ci);
			ys[r] = make_target(nc.realOut, 4000u + 7u * r + ci);
			for (unsigned int c = 0u; c < nc.realIn; ++c)
				di.trainMatrix[r][c] = xs[r][c];
			for (unsigned int k = 0u; k < nc.realOut; ++k)
				di.trainExpectedMatrix[r][k] = ys[r][k];
		}
		di.testMatrix = di.trainMatrix;
		di.testExpectedMatrix = di.trainExpectedMatrix;
		di.loaded = true;
		if (nc.nonzeroDualCoupling)
		{
			predict(*net, xs[0], nc.realOut); // allocates the parameters
			set_dual_coupling(transition_biases(net->tensorQnn), 4300u + ci);
		}

		double before = 0.0;
		for (unsigned int r = 0u; r < rows; ++r)
			before += squared_error(*net, xs[r], ys[r]);
		glades::Terminator term;
		term.setEpoch(150);
		ASSERT("Extended QNN setTerminator succeeds", net->setTerminator(term).ok());
		ASSERT("Extended QNN training succeeds", net->train(&di).ok());
		double after = 0.0;
		std::vector< std::vector<float> > preds(rows);
		for (unsigned int r = 0u; r < rows; ++r)
		{
			after += squared_error(*net, xs[r], ys[r]);
			preds[r] = predict(*net, xs[r], nc.realOut);
		}
		printf("  [train] %-57s loss %.4f -> %.4f\n", nc.label, before, after);
		ASSERT(nc.label, after < 0.5 * before);

		const std::string modelName = "ut_qnn_ext_roundtrip";
		remove_model_dir(modelName);
		ASSERT("Extended QNN saveModel succeeds", net->saveModel(modelName, &di).ok());
		glades::NNetwork loaded;
		ASSERT("Extended QNN loadModel succeeds", loaded.loadModel(modelName, &di).ok());
		const QuaternionConfig& lq = loaded.getTrainingConfig().qnn;
		ASSERT("Loaded QNN restores the layout configuration",
		       lq.layerMode == nc.qnn.layerMode && lq.outputReadout == nc.qnn.outputReadout &&
		       lq.normMode == nc.qnn.normMode && lq.residual == nc.qnn.residual &&
		       lq.lowRank == nc.qnn.lowRank && lq.speciesCount == nc.qnn.speciesCount &&
		       lq.tokenCount == nc.qnn.tokenCount && lq.attentionBlocks == nc.qnn.attentionBlocks &&
		       lq.tokenReadout == nc.qnn.tokenReadout);
		double maxDiff = 0.0;
		for (unsigned int r = 0u; r < rows; ++r)
		{
			const double d = max_abs_diff(preds[r], predict(loaded, xs[r], nc.realOut));
			if (d > maxDiff)
				maxDiff = d;
		}
		ASSERT("Reloaded extended QNN predictions are bit-exact", maxDiff == 0.0);
		remove_model_dir(modelName);
		delete net;
	}

	// --- Reduced-precision probe -------------------------------------------
	{
		const NetCase& nc = cases[2];
		glades::NNetwork* net = build_net(nc, 5100u, kProbeLr);
		const std::vector<float> x = make_input(nc, 5101u);
		const std::vector<float> fp32 = predict(*net, x, nc.realOut);
		const double errFp32 = symmetry_error(*net, nc, SYM_SO3, 5102u);

		glades::TrainingConfig cfg = net->getTrainingConfig();
		cfg.qnn.evalPrecision = QuaternionConfig::EVAL_FP16;
		ASSERT("evalPrecision FP16 config succeeds", net->setTrainingConfig(cfg).ok());
		const double dFp16 = max_abs_diff(fp32, predict(*net, x, nc.realOut));
		const double errFp16 = symmetry_error(*net, nc, SYM_SO3, 5102u);
		cfg.qnn.evalPrecision = QuaternionConfig::EVAL_BF16;
		ASSERT("evalPrecision BF16 config succeeds", net->setTrainingConfig(cfg).ok());
		const double dBf16 = max_abs_diff(fp32, predict(*net, x, nc.realOut));
		const double errBf16 = symmetry_error(*net, nc, SYM_SO3, 5102u);
		cfg.qnn.evalPrecision = QuaternionConfig::EVAL_FP32;
		ASSERT("evalPrecision FP32 config succeeds", net->setTrainingConfig(cfg).ok());
		ASSERT("Restoring FP32 reproduces the original predictions",
		       max_abs_diff(fp32, predict(*net, x, nc.realOut)) == 0.0);

		printf("  [precision] SO(3) equivariance error: fp32 %.2e, fp16 %.2e, bf16 %.2e; output shift fp16 %.2e, bf16 %.2e\n",
		       errFp32, errFp16, errBf16, dFp16, dBf16);
		ASSERT("FP16 storage perturbs outputs within half precision", dFp16 > 0.0 && dFp16 < 2e-2);
		ASSERT("BF16 storage perturbs outputs within bf16 precision", dBf16 > 0.0 && dBf16 < 1e-1);
		ASSERT("Reduced precision bounds the equivariance error", errFp16 < 2e-2 && errBf16 < 1e-1);
		ASSERT("Reduced precision equivariance error exceeds fp32", errFp16 > errFp32 && errBf16 > errFp32);
		delete net;
	}

	// --- Configuration validation -------------------------------------------
	{
		NetCase bad;
		bad.hidden = widths(3u, 0u);
		bad.realIn = 16u;
		bad.realOut = 4u;
		bad.qnn.layerMode = QuaternionConfig::LAYER_CL3_EQUIVARIANT;
		glades::NumberInput di;
		fill_single(di, std::vector<float>(bad.realIn, 0.1f), std::vector<float>(bad.realOut, 0.0f));

		glades::NNetwork* net = build_net(bad, 1u, kProbeLr);
		ASSERT("Paired modes reject odd layer widths", !net->test(&di).ok());
		delete net;

		bad.qnn.layerMode = QuaternionConfig::LAYER_STANDARD;
		bad.qnn.attentionBlocks = 1u;
		net = build_net(bad, 1u, kProbeLr);
		ASSERT("Attention requires token mode", !net->test(&di).ok());
		delete net;

		bad.qnn.attentionBlocks = 0u;
		bad.qnn.tokenCount = 3u;
		net = build_net(bad, 1u, kProbeLr);
		ASSERT("tokenCount must divide the input quaternions", !net->test(&di).ok());
		delete net;

		bad.qnn.tokenCount = 0u;
		bad.qnn.layerMode = QuaternionConfig::LAYER_SO3_EQUIVARIANT;
		bad.qnn.lowRank = 2u;
		net = build_net(bad, 1u, kProbeLr);
		ASSERT("lowRank requires LAYER_STANDARD", !net->test(&di).ok());
		delete net;
	}

	// --- Plain dense specialization vs the general row function ---------------
	// Plain dense networks run a specialization of the row function with every
	// optional feature compiled out. An identically seeded twin that is pinned
	// to the general function must end with the same bits in every parameter,
	// optimizer moment and prediction.
	for (unsigned int variant = 0u; variant < 4u; ++variant)
	{
		const bool so3 = (variant & 1u) != 0u;
		const bool classify = (variant & 2u) != 0u;
		const unsigned int realIn = 12u;
		const unsigned int realOut = classify ? 3u : 4u;
		const unsigned int rows = 24u;

		glades::NumberInput di;
		di.trainMatrix = shmea::GMatrix(rows, shmea::GVector<float>(realIn, 0.0f));
		di.trainExpectedMatrix = shmea::GMatrix(rows, shmea::GVector<float>(realOut, 0.0f));
		glades::rng::Engine eng;
		glades::rng::seed_engine(eng, 8700u + variant);
		for (unsigned int r = 0u; r < rows; ++r)
		{
			for (unsigned int c = 0u; c < realIn; ++c)
				di.trainMatrix[r][c] = glades::rng::uniform_float(eng, -1.0f, 1.0f);
			if (classify)
				di.trainExpectedMatrix[r][r % realOut] = 1.0f;
			else
				for (unsigned int k = 0u; k < realOut; ++k)
					di.trainExpectedMatrix[r][k] = glades::rng::uniform_float(eng, -0.8f, 0.8f);
		}
		di.testMatrix = di.trainMatrix;
		di.testExpectedMatrix = di.trainExpectedMatrix;
		di.loaded = true;

		glades::NNetwork* nets[2] = { NULL, NULL };
		for (unsigned int general = 0u; general < 2u; ++general)
		{
			glades::NNInfo* info = make_info(
			    "qnn_dense_twin", 0.01f, widths(6u, 5u), glades::GMath::TANH, realOut, glades::GMath::LINEAR, 8,
			    classify ? glades::OutputLayerInfo::CLASSIFICATION : glades::OutputLayerInfo::REGRESSION);
			info->setPDropout(0u, 0.25f); // exercises the dropout masks and their scales
			nets[general] = new glades::NNetwork(info, glades::NNetwork::TYPE_QNN);
			delete info;
			nets[general]->setSeed(9700u + variant);
			glades::TrainingConfig cfg = nets[general]->getTrainingConfig();
			cfg.optimizer.type = glades::OptimizerConfig::ADAMW;
			cfg.qnn.layerMode = so3 ? QuaternionConfig::LAYER_SO3_EQUIVARIANT : QuaternionConfig::LAYER_STANDARD;
			cfg.qnn.activationMode = so3 ? QuaternionConfig::ACT_POLAR_TANH : QuaternionConfig::ACT_SPLIT;
			cfg.qnn.outputReadout = classify ? QuaternionConfig::READOUT_REAL_PART
			                                 : QuaternionConfig::READOUT_SPLIT_COMPONENTS;
			ASSERT("Dense twin setTrainingConfig succeeds", nets[general]->setTrainingConfig(cfg).ok());
			// The first run allocates the state; the twin is pinned afterwards.
			ASSERT("Dense twin init test() succeeds", nets[general]->test(&di).ok());
			ASSERT("Plain dense networks select the specialization", nets[general]->tensorQnn.plainDense);
			nets[general]->tensorQnn.plainDense = (general == 0u);
			glades::Terminator term;
			term.setEpoch(6);
			ASSERT("Dense twin setTerminator succeeds", nets[general]->setTerminator(term).ok());
			ASSERT("Dense twin training succeeds", nets[general]->train(&di).ok());
			ASSERT("Dense twin keeps its row function", nets[general]->tensorQnn.plainDense == (general == 0u));
		}

		std::vector<glades::NNetwork::TensorQNNState::ParamBlock> denseBlocks, generalBlocks;
		nets[0]->tensorQnn.collectParams(denseBlocks);
		nets[1]->tensorQnn.collectParams(generalBlocks);
		unsigned int mismatches = 0u;
		unsigned int compared = 0u;
		for (size_t b = 0u; b < denseBlocks.size(); ++b)
		{
			const QuatVec* dense[3] = { denseBlocks[b].w, denseBlocks[b].m, denseBlocks[b].v };
			const QuatVec* general[3] = { generalBlocks[b].w, generalBlocks[b].m, generalBlocks[b].v };
			for (unsigned int a = 0u; a < 3u; ++a)
			{
				for (size_t i = 0u; i < dense[a]->size(); ++i)
				{
					for (unsigned int lane = 0u; lane < 4u; ++lane)
					{
						if ((*dense[a])[i].component(lane) != (*general[a])[i].component(lane))
							++mismatches;
						++compared;
					}
				}
			}
		}
		double maxOutDiff = 0.0;
		for (unsigned int r = 0u; r < rows; ++r)
		{
			std::vector<float> x(realIn, 0.0f);
			for (unsigned int c = 0u; c < realIn; ++c)
				x[c] = di.trainMatrix[r][c];
			const double d = max_abs_diff(predict(*nets[0], x, realOut), predict(*nets[1], x, realOut));
			if (d > maxOutDiff)
				maxOutDiff = d;
		}
		printf("  [dense] %-9s %-14s %u parameter and moment lanes compared, %u differ, max output diff %.1e\n",
		       so3 ? "SO(3)" : "standard", classify ? "classification" : "regression", compared, mismatches, maxOutDiff);
		ASSERT("Dense twin comparison is not vacuous", compared > 500u);
		ASSERT("Dense specialization and general row function train to identical parameters", mismatches == 0u);
		ASSERT("Dense specialization and general row function predict identically", maxOutDiff == 0.0);
		delete nets[0];
		delete nets[1];
	}

	// --- CUDA batch path vs CPU path ----------------------------------------
#ifdef GLADES_HAVE_CUDA
	if (!glades::gpu::initDevice())
	{
		printf("  [cuda] no CUDA device visible: batch-path parity test skipped\n");
	}
	else
	{
		for (unsigned int variant = 0u; variant < 4u; ++variant)
		{
			const bool so3 = (variant & 1u) != 0u;
			const bool classify = (variant & 2u) != 0u;
			const unsigned int realIn = 12u;
			const unsigned int realOut = classify ? 3u : 4u;
			const unsigned int rows = 40u;

			glades::NumberInput di;
			di.trainMatrix = shmea::GMatrix(rows, shmea::GVector<float>(realIn, 0.0f));
			di.trainExpectedMatrix = shmea::GMatrix(rows, shmea::GVector<float>(realOut, 0.0f));
			glades::rng::Engine eng;
			glades::rng::seed_engine(eng, 8800u + variant);
			for (unsigned int r = 0u; r < rows; ++r)
			{
				for (unsigned int c = 0u; c < realIn; ++c)
					di.trainMatrix[r][c] = glades::rng::uniform_float(eng, -1.0f, 1.0f);
				if (classify)
					di.trainExpectedMatrix[r][r % realOut] = 1.0f;
				else
					for (unsigned int k = 0u; k < realOut; ++k)
						di.trainExpectedMatrix[r][k] = glades::rng::uniform_float(eng, -0.8f, 0.8f);
			}
			di.testMatrix = di.trainMatrix;
			di.testExpectedMatrix = di.trainExpectedMatrix;
			di.loaded = true;

			// Batch 16 over 40 rows also exercises the short final batch.
			glades::NNetwork* nets[2] = { NULL, NULL };
			for (unsigned int device = 0u; device < 2u; ++device)
			{
				glades::NNInfo* info = make_info(
				    "qnn_cuda_parity", 0.01f, widths(6u, 5u), glades::GMath::TANH, realOut, glades::GMath::LINEAR, 16,
				    classify ? glades::OutputLayerInfo::CLASSIFICATION : glades::OutputLayerInfo::REGRESSION);
				nets[device] = new glades::NNetwork(info, glades::NNetwork::TYPE_QNN);
				delete info;
				nets[device]->setSeed(9900u + variant);
				glades::TrainingConfig cfg = nets[device]->getTrainingConfig();
				cfg.optimizer.type = glades::OptimizerConfig::ADAMW;
				cfg.qnn.layerMode = so3 ? QuaternionConfig::LAYER_SO3_EQUIVARIANT : QuaternionConfig::LAYER_STANDARD;
				cfg.qnn.activationMode = so3 ? QuaternionConfig::ACT_POLAR_TANH : QuaternionConfig::ACT_SPLIT;
				cfg.qnn.outputReadout = classify ? QuaternionConfig::READOUT_REAL_PART
				                                 : QuaternionConfig::READOUT_SPLIT_COMPONENTS;
				cfg.qnn.device = (device == 1u) ? QuaternionConfig::DEVICE_CUDA : QuaternionConfig::DEVICE_CPU;
				ASSERT("CUDA parity setTrainingConfig succeeds", nets[device]->setTrainingConfig(cfg).ok());
				glades::Terminator term;
				term.setEpoch(6);
				ASSERT("CUDA parity setTerminator succeeds", nets[device]->setTerminator(term).ok());
				ASSERT("CUDA parity training succeeds", nets[device]->train(&di).ok());
			}

			std::vector<glades::NNetwork::TensorQNNState::ParamBlock> cpuBlocks, gpuBlocks;
			nets[0]->tensorQnn.collectParams(cpuBlocks);
			nets[1]->tensorQnn.collectParams(gpuBlocks);
			double maxDiff = 0.0;
			double maxWeight = 0.0;
			for (size_t b = 0u; b < cpuBlocks.size(); ++b)
			{
				for (size_t i = 0u; i < cpuBlocks[b].w->size(); ++i)
				{
					const double d = static_cast<double>(((*cpuBlocks[b].w)[i] - (*gpuBlocks[b].w)[i]).norm());
					const double w = static_cast<double>((*cpuBlocks[b].w)[i].norm());
					if (d > maxDiff) maxDiff = d;
					if (w > maxWeight) maxWeight = w;
				}
			}
			printf("  [cuda] %-9s %-14s max |W_cpu - W_cuda| = %.3e (max |W| = %.3f)\n",
			       so3 ? "SO(3)" : "standard", classify ? "classification" : "regression", maxDiff, maxWeight);
			ASSERT("CUDA batch path matches the CPU path after training", maxDiff < 5e-4);
			delete nets[0];
			delete nets[1];
		}

		// Multi-epoch CUDA determinism regression test: stream-ordered H2D/D2H
		// transfers on computeStream() must produce bit-identical weights across runs.
		{
			glades::NumberInput diDet;
			const unsigned int nDetRows = 256u;
			diDet.trainMatrix = shmea::GMatrix(nDetRows, shmea::GVector<float>(16u, 0.0f));
			diDet.trainExpectedMatrix = shmea::GMatrix(nDetRows, shmea::GVector<float>(1u, 0.0f));
			glades::rng::Engine detEng;
			glades::rng::seed_engine(detEng, 20261202ULL);
			for (unsigned int r = 0u; r < nDetRows; ++r)
			{
				float y = 0.0f;
				for (unsigned int c = 0u; c < 16u; ++c)
				{
					const float v = glades::rng::uniform_float(detEng, -1.0f, 1.0f);
					diDet.trainMatrix[r][c] = v;
					y += (c & 1u) ? -0.1f * v : 0.15f * v;
				}
				diDet.trainExpectedMatrix[r][0] = y;
			}
			glades::NNetwork* runs[2] = { NULL, NULL };
			for (unsigned int run = 0u; run < 2u; ++run)
			{
				glades::NNInfo* info = make_info(
				    "qnn_cuda_det", 0.003f, widths(12u, 12u), glades::GMath::TANH, 1u, glades::GMath::LINEAR, 64,
				    glades::OutputLayerInfo::REGRESSION);
				runs[run] = new glades::NNetwork(info, glades::NNetwork::TYPE_QNN);
				delete info;
				runs[run]->setSeed(424242u);
				glades::TrainingConfig cfg = runs[run]->getTrainingConfig();
				cfg.optimizer.type = glades::OptimizerConfig::ADAMW;
				cfg.qnn.inputPacking = QuaternionConfig::PACK_GROUPS_OF_4;
				cfg.qnn.outputReadout = QuaternionConfig::READOUT_REAL_PART;
				cfg.qnn.layerMode = QuaternionConfig::LAYER_STANDARD;
				cfg.qnn.activationMode = QuaternionConfig::ACT_SPLIT;
				cfg.qnn.device = QuaternionConfig::DEVICE_CUDA;
				ASSERT("CUDA determinism setTrainingConfig succeeds", runs[run]->setTrainingConfig(cfg).ok());
				glades::Terminator term;
				term.setEpoch(6);
				ASSERT("CUDA determinism setTerminator succeeds", runs[run]->setTerminator(term).ok());
				ASSERT("CUDA determinism train succeeds", runs[run]->train(&diDet).ok());
			}
			std::vector<glades::NNetwork::TensorQNNState::ParamBlock> b0, b1;
			runs[0]->tensorQnn.collectParams(b0);
			runs[1]->tensorQnn.collectParams(b1);
			double maxDetDiff = 0.0;
			for (size_t b = 0u; b < b0.size(); ++b)
			{
				for (size_t i = 0u; i < b0[b].w->size(); ++i)
				{
					const double d = static_cast<double>(((*b0[b].w)[i] - (*b1[b].w)[i]).norm());
					if (d > maxDetDiff) maxDetDiff = d;
				}
			}
			printf("  [cuda] determinism 6-epoch batch=64 max |W_run1 - W_run2| = %.3e\n", maxDetDiff);
			ASSERT("CUDA batch path is bit-identical across repeated runs", maxDetDiff == 0.0);
			delete runs[0];
			delete runs[1];
		}

		// Unsupported options are rejected instead of silently ignored.
		NetCase bad = cases[0];
		glades::NNetwork* net = build_net(bad, 77u, kProbeLr);
		glades::TrainingConfig cfg = net->getTrainingConfig();
		cfg.qnn.device = QuaternionConfig::DEVICE_CUDA;
		ASSERT("CUDA rejection setTrainingConfig succeeds", net->setTrainingConfig(cfg).ok());
		glades::NumberInput di;
		fill_single(di, make_input(bad, 5u), make_target(bad.realOut, 6u));
		glades::Terminator term;
		term.setEpoch(1);
		ASSERT("CUDA rejection setTerminator succeeds", net->setTerminator(term).ok());
		ASSERT("DEVICE_CUDA rejects normalized / residual networks", !net->train(&di).ok());
		delete net;
	}
#endif

	// -----------------------------------------------------------------
	// 8. TYPE_DFF decoupled AdamW optimizer parity and invariants
	// -----------------------------------------------------------------
	{
		// 8a. Convergence, determinism, and gradient-clipping sanity on nonlinear regression.
		glades::NumberInput di;
		const unsigned int nRows = 64u;
		const unsigned int inDim = 4u;
		const unsigned int outDim = 2u;
		di.trainMatrix = shmea::GMatrix(nRows, shmea::GVector<float>(inDim, 0.0f));
		di.trainExpectedMatrix = shmea::GMatrix(nRows, shmea::GVector<float>(outDim, 0.0f));
		glades::rng::Engine eng;
		glades::rng::seed_engine(eng, 20261201ULL);
		for (unsigned int r = 0u; r < nRows; ++r)
		{
			const float x0 = glades::rng::uniform_float(eng, -1.0f, 1.0f);
			const float x1 = glades::rng::uniform_float(eng, -1.0f, 1.0f);
			const float x2 = glades::rng::uniform_float(eng, -1.0f, 1.0f);
			const float x3 = glades::rng::uniform_float(eng, -1.0f, 1.0f);
			di.trainMatrix[r][0] = x0;
			di.trainMatrix[r][1] = x1;
			di.trainMatrix[r][2] = x2;
			di.trainMatrix[r][3] = x3;
			di.trainExpectedMatrix[r][0] = 0.6f * x0 * x1 - 0.35f * x2 + 0.15f * x3;
			di.trainExpectedMatrix[r][1] = -0.4f * x0 + 0.5f * x2 * x3;
		}
		di.testMatrix = di.trainMatrix;
		di.testExpectedMatrix = di.trainExpectedMatrix;
		di.loaded = true;

		glades::NNetwork* nets[2] = { NULL, NULL };
		double finalMse[2] = { 0.0, 0.0 };
		for (unsigned int k = 0u; k < 2u; ++k)
		{
			shmea::GPointer<glades::InputLayerInfo> in(new glades::InputLayerInfo(
			    16, 0.01f, 0.0f, 0.0f, 1e-3f, 0.0f, glades::GMath::TANH, 1.0f));
			std::vector< shmea::GPointer<glades::HiddenLayerInfo> > hidden;
			hidden.push_back(shmea::GPointer<glades::HiddenLayerInfo>(new glades::HiddenLayerInfo(
			    16, 0.01f, 0.0f, 0.0f, 1e-3f, 0.0f, glades::GMath::LINEAR, 1.0f)));
			shmea::GPointer<glades::OutputLayerInfo> out(new glades::OutputLayerInfo(
			    static_cast<int>(outDim), glades::OutputLayerInfo::REGRESSION));
			glades::NNInfo* info = new glades::NNInfo(shmea::GString("dff_adamw_ut"), in, hidden, out);
			nets[k] = new glades::NNetwork(info, glades::NNetwork::TYPE_DFF);
			delete info;
			nets[k]->setSeed(4242ULL);
			glades::TrainingConfig cfg = nets[k]->getTrainingConfig();
			cfg.optimizer.type = glades::OptimizerConfig::ADAMW;
			cfg.globalGradClipNorm = 1.0f;
			ASSERT("DFF AdamW setTrainingConfig succeeds", nets[k]->setTrainingConfig(cfg).ok());
			glades::Terminator term;
			term.setEpoch(60);
			ASSERT("DFF AdamW setTerminator succeeds", nets[k]->setTerminator(term).ok());
			ASSERT("DFF AdamW training succeeds", nets[k]->train(&di).ok());
			ASSERT("DFF AdamW optimizerStep advances", nets[k]->tensorDff.optimizerStep == 60ULL * 4ULL);

			double sse = 0.0;
			for (unsigned int r = 0u; r < nRows; ++r)
			{
				std::vector<float> xv(inDim);
				for (unsigned int c = 0u; c < inDim; ++c)
					xv[c] = di.trainMatrix[r][c];
				const std::vector<float> pv = predict(*nets[k], xv, outDim);
				for (unsigned int j = 0u; j < outDim; ++j)
				{
					const double d = static_cast<double>(pv[j]) - static_cast<double>(di.trainExpectedMatrix[r][j]);
					sse += d * d;
				}
			}
			finalMse[k] = sse / static_cast<double>(nRows * outDim);
		}
		printf("  [dff-adamw] nonlinear regression MSE = %.6f (step=%llu)\n",
		       finalMse[0], static_cast<unsigned long long>(nets[0]->tensorDff.optimizerStep));
		ASSERT("DFF AdamW converges to low MSE", finalMse[0] < 0.01);
		ASSERT("DFF AdamW is bit-deterministic across runs", finalMse[0] == finalMse[1]);
		for (size_t t = 0u; t < nets[0]->tensorDff.T.size(); ++t)
		{
			ASSERT("DFF AdamW W bit-identical", nets[0]->tensorDff.T[t].W == nets[1]->tensorDff.T[t].W);
			ASSERT("DFF AdamW bias bit-identical", nets[0]->tensorDff.T[t].bias == nets[1]->tensorDff.T[t].bias);
			ASSERT("DFF AdamW v2W allocated", nets[0]->tensorDff.T[t].v2W.size() == nets[0]->tensorDff.T[t].W.size());
			ASSERT("DFF AdamW v2Bias allocated", nets[0]->tensorDff.T[t].v2Bias.size() == nets[0]->tensorDff.T[t].bias.size());
		}
		delete nets[0];
		delete nets[1];

		// 8b. Exact decoupled weight decay check on zero-gradient step (weights decay by 1 - lr*wd2, biases unchanged).
		shmea::GPointer<glades::InputLayerInfo> in2(new glades::InputLayerInfo(
		    1, 0.1f, 0.0f, 0.0f, 0.5f, 0.0f, glades::GMath::LINEAR, 1.0f));
		std::vector< shmea::GPointer<glades::HiddenLayerInfo> > hid2;
		hid2.push_back(shmea::GPointer<glades::HiddenLayerInfo>(new glades::HiddenLayerInfo(
		    2, 0.1f, 0.0f, 0.0f, 0.5f, 0.0f, glades::GMath::LINEAR, 1.0f)));
		shmea::GPointer<glades::OutputLayerInfo> out2(new glades::OutputLayerInfo(
		    1, glades::OutputLayerInfo::REGRESSION));
		glades::NNInfo* info2 = new glades::NNInfo(shmea::GString("dff_adamw_wd"), in2, hid2, out2);
		glades::NNetwork* wdNet = new glades::NNetwork(info2, glades::NNetwork::TYPE_DFF);
		delete info2;
		wdNet->setSeed(17ULL);
		glades::TrainingConfig cfg2 = wdNet->getTrainingConfig();
		cfg2.optimizer.type = glades::OptimizerConfig::ADAMW;
		ASSERT("DFF AdamW wd setTrainingConfig succeeds", wdNet->setTrainingConfig(cfg2).ok());
		glades::NumberInput di2;
		di2.trainMatrix = shmea::GMatrix(1, shmea::GVector<float>(2, 0.0f));
		di2.trainExpectedMatrix = shmea::GMatrix(1, shmea::GVector<float>(1, 0.0f));
		di2.testMatrix = di2.trainMatrix;
		di2.testExpectedMatrix = di2.trainExpectedMatrix;
		di2.loaded = true;
		// First run 0-gradient step with x=0, y=0 (initial bias=0 => pred=0 => grad=0) after setting known weights/bias.
		glades::Terminator term2;
		term2.setEpoch(1);
		ASSERT("DFF AdamW wd init train succeeds", wdNet->setTerminator(term2).ok());
		ASSERT("DFF AdamW wd init step", wdNet->train(&di2).ok());
		// Now set explicit weights and matching target so grad == 0 exactly on next step.
		wdNet->tensorDff.T[0].W.assign(wdNet->tensorDff.T[0].W.size(), 2.0f);
		wdNet->tensorDff.T[0].bias.assign(wdNet->tensorDff.T[0].bias.size(), 0.25f);
		wdNet->tensorDff.T[0].vW.assign(wdNet->tensorDff.T[0].W.size(), 0.0f);
		wdNet->tensorDff.T[0].v2W.assign(wdNet->tensorDff.T[0].W.size(), 0.0f);
		wdNet->tensorDff.T[0].vBias.assign(wdNet->tensorDff.T[0].bias.size(), 0.0f);
		wdNet->tensorDff.T[0].v2Bias.assign(wdNet->tensorDff.T[0].bias.size(), 0.0f);
		wdNet->tensorDff.T[1].W.assign(wdNet->tensorDff.T[1].W.size(), 1.5f);
		wdNet->tensorDff.T[1].bias.assign(wdNet->tensorDff.T[1].bias.size(), 0.5f);
		wdNet->tensorDff.T[1].vW.assign(wdNet->tensorDff.T[1].W.size(), 0.0f);
		wdNet->tensorDff.T[1].v2W.assign(wdNet->tensorDff.T[1].W.size(), 0.0f);
		wdNet->tensorDff.T[1].vBias.assign(wdNet->tensorDff.T[1].bias.size(), 0.0f);
		wdNet->tensorDff.T[1].v2Bias.assign(wdNet->tensorDff.T[1].bias.size(), 0.0f);
		// With x=[0,0]: h=[0.25, 0.25], y_hat = 1.5*0.25 + 1.5*0.25 + 0.5 = 1.25 -> set y=1.25 so delta=0.
		di2.trainExpectedMatrix[0][0] = 1.25f;
		ASSERT("DFF AdamW zero-grad decoupled decay step succeeds", wdNet->train(&di2).ok());
		// Expected: W0 *= (1 - 0.1*0.5) = 0.95 => 1.90; W1 => 1.425; biases unchanged (0.25, 0.5).
		ASSERT("DFF AdamW decoupled decay shrinks W0 exactly", std::fabs(wdNet->tensorDff.T[0].W[0] - 1.90f) < 1e-6f);
		ASSERT("DFF AdamW decoupled decay shrinks W1 exactly", std::fabs(wdNet->tensorDff.T[1].W[0] - 1.425f) < 1e-6f);
		ASSERT("DFF AdamW does not decay bias0", std::fabs(wdNet->tensorDff.T[0].bias[0] - 0.25f) < 1e-6f);
		ASSERT("DFF AdamW does not decay bias1", std::fabs(wdNet->tensorDff.T[1].bias[0] - 0.50f) < 1e-6f);
		delete wdNet;
	}

	printf("[PASS] Extended QNN engine tests complete.\n");
}
