// Model arms for the QNN evaluation-program benchmark worker: declaration,
// network construction, and analytical parameter / FLOP accounting.
#ifndef BENCH_QNN_EVAL_MODEL_H
#define BENCH_QNN_EVAL_MODEL_H

#include "eval_common.h"

#include "Backend/Database/GLogger.h"
#include "Backend/Machine Learning/GMath/gmath.h"
#include "Backend/Machine Learning/Structure/hiddenlayerinfo.h"
#include "Backend/Machine Learning/Structure/inputlayerinfo.h"
#include "Backend/Machine Learning/Structure/nninfo.h"
#include "Backend/Machine Learning/Structure/outputlayerinfo.h"

#include <string>
#include <vector>

namespace qeval {

typedef glades::QuaternionConfig QC;

// One model + training recipe. Built with the qnn()/dff() helpers and the
// chained setters so task files read as a table of arms.
struct Arm
{
	std::string id;
	std::string label;
	int netType;
	std::vector<unsigned int> hidden;
	QC::LayerMode layerMode;
	QC::ActivationMode actMode;
	QC::NormMode normMode;
	bool residual;
	unsigned int lowRank;
	// Token mode uses the task's tokenCount; `attention` blocks follow the
	// first hidden layers.
	bool tokenMode;
	unsigned int attention;
	glades::OptimizerConfig::Type optimizer;
	float lr;
	float momentum;
	float wd2;
	unsigned int epochs;
	int batch;
	// Total training copies under random rotations (1 = no augmentation).
	unsigned int augment;
	// Per-feature z-scoring of the inputs (non-equivariant baselines only).
	bool standardize;
	bool cuda;
	unsigned int channelPerm;

	Arm()
	    : netType(glades::NNetwork::TYPE_QNN), layerMode(QC::LAYER_STANDARD), actMode(QC::ACT_SPLIT),
	      normMode(QC::NORM_NONE), residual(false), lowRank(0u), tokenMode(false), attention(0u),
	      optimizer(glades::OptimizerConfig::ADAMW), lr(0.01f), momentum(0.0f), wd2(1e-5f),
	      epochs(200u), batch(16), augment(1u), standardize(false), cuda(false), channelPerm(0u)
	{
	}

	Arm& withNorm(QC::NormMode m) { normMode = m; return *this; }
	Arm& withResidual() { residual = true; return *this; }
	Arm& withLowRank(unsigned int r) { lowRank = r; return *this; }
	Arm& withTokens(unsigned int attentionBlocks) { tokenMode = true; attention = attentionBlocks; return *this; }
	Arm& withLr(float v) { lr = v; return *this; }
	Arm& withWd(float v) { wd2 = v; return *this; }
	Arm& withEpochs(unsigned int v) { epochs = v; return *this; }
	Arm& withBatch(int v) { batch = v; return *this; }
	Arm& withAugment(unsigned int copies) { augment = copies; return *this; }
	Arm& withStandardizedInputs() { standardize = true; return *this; }
	Arm& withCuda() { cuda = true; return *this; }
	Arm& withChannelPerm(unsigned int p) { channelPerm = p; return *this; }
	Arm& withSgdm(float lrValue)
	{
		optimizer = glades::OptimizerConfig::SGD_MOMENTUM;
		lr = lrValue;
		momentum = 0.9f;
		return *this;
	}
	Arm& withAdamW(float lrValue)
	{
		optimizer = glades::OptimizerConfig::ADAMW;
		lr = lrValue;
		momentum = 0.0f;
		return *this;
	}

	bool isQnn() const { return netType == glades::NNetwork::TYPE_QNN; }
};

inline std::vector<unsigned int> layer_widths(unsigned int h1, unsigned int h2, unsigned int h3)
{
	std::vector<unsigned int> v;
	v.push_back(h1);
	if (h2 > 0u)
		v.push_back(h2);
	if (h3 > 0u)
		v.push_back(h3);
	return v;
}

inline Arm qnn(const char* id, const char* label, QC::LayerMode layerMode, QC::ActivationMode actMode,
               unsigned int h1, unsigned int h2 = 0u, unsigned int h3 = 0u)
{
	Arm a;
	a.id = id;
	a.label = label;
	a.layerMode = layerMode;
	a.actMode = actMode;
	a.hidden = layer_widths(h1, h2, h3);
	return a;
}

// TYPE_DFF trains with SGD + momentum (it has no AdamW path).
inline Arm dff(const char* id, const char* label, unsigned int h1, unsigned int h2 = 0u, unsigned int h3 = 0u)
{
	Arm a;
	a.id = id;
	a.label = label;
	a.netType = glades::NNetwork::TYPE_DFF;
	a.hidden = layer_widths(h1, h2, h3);
	a.withSgdm(0.02f);
	return a;
}

// Readout used by every QNN arm of a task: the task's target layout decides it.
struct TaskModelHints
{
	QC::OutputReadoutMode readout;
	bool perTokenReadout;

	TaskModelHints() : readout(QC::READOUT_REAL_PART), perTokenReadout(false) {}
};

inline glades::NNetwork* make_network(const Arm& arm, const TaskData& task, const TaskModelHints& hints,
                                      uint64_t seed, shmea::GLogger* logger)
{
	const int hiddenAct = glades::GMath::TANH;
	const int outAct = glades::GMath::LINEAR;
	const int outType = task.classification ? glades::OutputLayerInfo::CLASSIFICATION
	                                        : glades::OutputLayerInfo::REGRESSION;

	shmea::GPointer<glades::InputLayerInfo> in(new glades::InputLayerInfo(
	    arm.batch, arm.lr, arm.momentum, 0.0f, arm.wd2, 0.0f, hiddenAct, 1.0f));
	std::vector< shmea::GPointer<glades::HiddenLayerInfo> > hidden;
	for (size_t i = 0u; i < arm.hidden.size(); ++i)
	{
		// Layer i carries the activation of the transition that leaves it.
		const int act = (i + 1u == arm.hidden.size()) ? outAct : hiddenAct;
		hidden.push_back(shmea::GPointer<glades::HiddenLayerInfo>(new glades::HiddenLayerInfo(
		    static_cast<int>(arm.hidden[i]), arm.lr, arm.momentum, 0.0f, arm.wd2, 0.0f, act, 1.0f)));
	}
	shmea::GPointer<glades::OutputLayerInfo> out(new glades::OutputLayerInfo(
	    static_cast<int>(task.realOut), outType));
	glades::NNInfo* info = new glades::NNInfo(shmea::GString(arm.id.c_str()), in, hidden, out);

	glades::NNetwork* net = new glades::NNetwork(info, arm.netType);
	delete info;
	net->setLogger(logger);
	net->setSeed(seed);

	glades::TrainingConfig cfg = net->getTrainingConfig();
	cfg.optimizer.type = arm.optimizer;
	if (arm.isQnn())
	{
		cfg.qnn.inputPacking = QC::PACK_GROUPS_OF_4;
		cfg.qnn.outputReadout = hints.readout;
		cfg.qnn.layerMode = arm.layerMode;
		cfg.qnn.activationMode = arm.actMode;
		cfg.qnn.normMode = arm.normMode;
		cfg.qnn.residual = arm.residual;
		cfg.qnn.lowRank = arm.lowRank;
		cfg.qnn.speciesCount = task.speciesCount;
		if (arm.tokenMode)
		{
			cfg.qnn.tokenCount = task.tokenCount;
			cfg.qnn.attentionBlocks = arm.attention;
			cfg.qnn.tokenReadout = hints.perTokenReadout ? QC::TOKEN_READOUT_PER_TOKEN
			                                             : QC::TOKEN_READOUT_POOLED_MEAN;
		}
		cfg.qnn.device = arm.cuda ? QC::DEVICE_CUDA : QC::DEVICE_CPU;
	}
	if (!net->setTrainingConfig(cfg).ok())
	{
		delete net;
		return NULL;
	}
	return net;
}

// ---------------------------------------------------------------------------
// Analytical parameter and forward-FLOP accounting
//
// FLOPs count one unit per floating-point multiply or add in the forward
// pass. A Hamilton product is 16 multiplies + 12 adds; accumulating it into a
// node adds 4. Activations and normalizations are charged a flat 8 / 12 per
// quaternion (norm, transcendental, rescale).
// ---------------------------------------------------------------------------

struct ModelCost
{
	double paramsActive; // trainable scalars that receive a gradient
	double paramsStored; // scalars in the checkpoint
	double flopsForward; // per sample

	ModelCost() : paramsActive(0.0), paramsStored(0.0), flopsForward(0.0) {}
};

inline ModelCost model_cost(const Arm& arm, const TaskData& task, const TaskModelHints& hints)
{
	ModelCost c;
	if (!arm.isQnn())
	{
		unsigned int prev = task.realIn;
		for (size_t l = 0u; l <= arm.hidden.size(); ++l)
		{
			const unsigned int next = (l < arm.hidden.size()) ? arm.hidden[l] : task.realOut;
			const double w = static_cast<double>(prev) * next;
			c.paramsActive += w + next;
			c.flopsForward += (2.0 * w) + next;
			prev = next;
		}
		c.paramsStored = c.paramsActive;
		return c;
	}

	const unsigned int tokens = (arm.tokenMode && task.tokenCount > 1u) ? task.tokenCount : 1u;
	const bool perToken = (tokens > 1u) && hints.perTokenReadout;
	const bool paired = glades::quaternionLayerModeIsPaired(static_cast<unsigned int>(arm.layerMode));
	const bool so3 = (arm.layerMode == QC::LAYER_SO3_EQUIVARIANT);
	const bool dual = (arm.layerMode == QC::LAYER_SE3_DUAL_EQUIVARIANT);
	const glades::QuaternionOutputReadoutMode readout =
	    static_cast<glades::QuaternionOutputReadoutMode>(hints.readout);

	const unsigned int qTok = (task.realIn / 4u) / tokens;
	const unsigned int realOutRow = perToken ? (task.realOut / tokens) : task.realOut;
	unsigned int qOut = glades::quaternionOutputCount(realOutRow, readout);
	if (paired)
	{
		// One node per scalar for the real-part readout (see TensorQNNState::configure).
		if (readout == glades::QUAT_READOUT_REAL_PART)
			qOut *= 2u;
		else
			qOut += (qOut & 1u);
	}

	unsigned int prev = qTok;
	for (size_t l = 0u; l <= arm.hidden.size(); ++l)
	{
		const bool outputLayer = (l == arm.hidden.size());
		const unsigned int next = outputLayer ? qOut : arm.hidden[l];
		const double rowTokens = outputLayer ? (perToken ? tokens : 1.0) : tokens;
		const double pairs = static_cast<double>(prev) * next;

		if (paired)
		{
			// Two maps of 4 scalars per (node, node); 3 (Cl3) or 7 (dual) bias scalars per node.
			c.paramsActive += (2.0 * pairs) + ((dual ? 7.0 : 3.0) * (next / 2.0));
			c.paramsStored += (2.0 * pairs) + (4.0 * next);
			const double mapFlops = dual ? 48.0 : 32.0;
			c.flopsForward += rowTokens * ((mapFlops * pairs / 4.0) + ((dual ? 90.0 : 120.0) * (next / 2.0)));
		}
		else if (so3)
		{
			c.paramsActive += (4.0 * pairs) + (3.0 * next);
			c.paramsStored += (4.0 * pairs) + (4.0 * next);
			c.flopsForward += rowTokens * ((16.0 * pairs) + (29.0 * next));
		}
		else
		{
			const unsigned int rank = (arm.lowRank > 0u && arm.lowRank < ((prev < next) ? prev : next)) ? arm.lowRank : 0u;
			const double products = (rank > 0u) ? (static_cast<double>(rank) * (prev + next)) : pairs;
			const double biasActive = outputLayer ? static_cast<double>(realOutRow) : (4.0 * next);
			c.paramsActive += (4.0 * products) + biasActive;
			c.paramsStored += (4.0 * products) + (4.0 * next);
			c.flopsForward += rowTokens * (32.0 * products);
		}

		if (!outputLayer)
		{
			c.flopsForward += rowTokens * (8.0 * next);
			if (arm.normMode != QC::NORM_NONE)
				c.flopsForward += rowTokens * (12.0 * next);
			if (l < arm.attention)
			{
				// Three projections, token-pair scores, softmax and the value mix.
				const double w2 = static_cast<double>(next) * next;
				c.paramsActive += 3.0 * (so3 ? 2.0 : 4.0) * w2;
				c.paramsStored += 3.0 * 4.0 * w2;
				c.flopsForward += (3.0 * tokens * (so3 ? 8.0 : 32.0) * w2) +
				                  (static_cast<double>(tokens) * tokens * ((16.0 * next) + 4.0));
			}
		}
		prev = next;
	}

	if (task.speciesCount > 0u)
	{
		c.paramsActive += static_cast<double>(task.speciesCount) * qTok;
		c.paramsStored += 4.0 * task.speciesCount * qTok;
	}
	return c;
}

} // namespace qeval

#endif
