// Isolated benchmark worker for the QNN evaluation program.
//
// One process runs one (task, arm) pair over N seeds and prints a single JSON
// object. The driver (scripts/benchqnneval.sh) spawns one process per pair.
//
//   bench_qnn_eval --list
//   bench_qnn_eval --task NAME --arm ID [--seeds N] [--data-dir DIR] [--epoch-scale F]
//                  [--override lr=F,epochs=N,batch=N,wd=F,hidden=AxBxC,norm=N,residual=N,attention=N,augment=N]
//
// --override replaces fields of the selected arm for hyper-parameter pilots;
// published results always use the arm tables in tasks_*.cpp.
#include "eval_tasks.h"

#include "Backend/Machine Learning/main.h"
#include "Backend/Machine Learning/State/Terminator.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <time.h>
#include <vector>

namespace {

using namespace qeval;

double now_seconds()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

typedef std::map<std::string, std::vector<double> > Series;

void record(Series& series, const Metrics& m)
{
	for (Metrics::const_iterator it = m.begin(); it != m.end(); ++it)
		series[it->first].push_back(it->second);
}

void print_summary(const char* key, const std::vector<double>& values, bool withValues)
{
	const Summary s = summarize(values);
	std::printf("\"%s\": {\"mean\": %.10g, \"std\": %.10g, \"ci95\": %.10g, \"n\": %u", key, s.mean, s.std, s.ci95, s.n);
	if (withValues)
	{
		std::printf(", \"values\": [");
		for (size_t i = 0u; i < values.size(); ++i)
			std::printf("%s%.10g", (i == 0u) ? "" : ", ", values[i]);
		std::printf("]");
	}
	std::printf("}");
}

void print_series(const char* name, const Series& series)
{
	std::printf("\"%s\": {", name);
	bool first = true;
	for (Series::const_iterator it = series.begin(); it != series.end(); ++it)
	{
		if (!first)
			std::printf(", ");
		first = false;
		print_summary(it->first.c_str(), it->second, true);
	}
	std::printf("}");
}

const char* family_name(const Arm& arm)
{
	if (!arm.isQnn())
		return "dff";
	switch (arm.layerMode)
	{
	case QC::LAYER_SO3_EQUIVARIANT: return "qnn-so3";
	case QC::LAYER_SE3_DUAL_EQUIVARIANT: return "qnn-se3-dual";
	case QC::LAYER_CL3_EQUIVARIANT: return "qnn-cl3";
	default: return "qnn-std";
	}
}

// Sets the reduced-precision probe mode without touching the trained weights.
bool set_eval_precision(glades::NNetwork& net, QC::EvalPrecision precision)
{
	glades::TrainingConfig cfg = net.getTrainingConfig();
	cfg.qnn.evalPrecision = precision;
	return net.setTrainingConfig(cfg).ok();
}

// Applies "key=value,key=value" to an arm. Returns false on an unknown key.
bool apply_override(Arm& arm, const std::string& text)
{
	size_t pos = 0u;
	while (pos < text.size())
	{
		size_t end = text.find(',', pos);
		if (end == std::string::npos)
			end = text.size();
		const std::string item = text.substr(pos, end - pos);
		pos = end + 1u;
		const size_t eq = item.find('=');
		if (eq == std::string::npos)
			return false;
		const std::string key = item.substr(0u, eq);
		const std::string value = item.substr(eq + 1u);
		if (key == "lr")
			arm.lr = static_cast<float>(std::atof(value.c_str()));
		else if (key == "wd")
			arm.wd2 = static_cast<float>(std::atof(value.c_str()));
		else if (key == "epochs")
			arm.epochs = static_cast<unsigned int>(std::atoi(value.c_str()));
		else if (key == "batch")
			arm.batch = std::atoi(value.c_str());
		else if (key == "norm")
			arm.normMode = static_cast<QC::NormMode>(std::atoi(value.c_str()));
		else if (key == "residual")
			arm.residual = (std::atoi(value.c_str()) != 0);
		else if (key == "attention")
			arm.attention = static_cast<unsigned int>(std::atoi(value.c_str()));
		else if (key == "augment")
			arm.augment = static_cast<unsigned int>(std::atoi(value.c_str()));
		else if (key == "perm")
			arm.channelPerm = static_cast<unsigned int>(std::atoi(value.c_str()));
		else if (key == "cuda")
			arm.cuda = (std::atoi(value.c_str()) != 0);
		else if (key == "opt")
		{
			if (value == "adamw")
			{
				arm.optimizer = glades::OptimizerConfig::ADAMW;
				arm.momentum = 0.0f;
			}
			else if (value == "sgdm")
			{
				arm.optimizer = glades::OptimizerConfig::SGD_MOMENTUM;
				arm.momentum = 0.9f;
			}
			else
				return false;
		}
		else if (key == "hidden")
		{
			arm.hidden.clear();
			size_t h = 0u;
			while (h < value.size())
			{
				size_t x = value.find('x', h);
				if (x == std::string::npos)
					x = value.size();
				arm.hidden.push_back(static_cast<unsigned int>(std::atoi(value.substr(h, x - h).c_str())));
				h = x + 1u;
			}
		}
		else
			return false;
	}
	return true;
}

int run_pair(const TaskSpec& spec, const Arm& arm, unsigned int seeds, unsigned int seedOffset,
             const std::string& dataDir, double epochScale)
{
	shmea::GLogger quietLogger(shmea::GLogger::LOG_FATAL);
	Series metrics;
	Series cost;
	Series symmetry;
	unsigned int failed = 0u;
	unsigned int nTrain = 0u;
	unsigned int nTest = 0u;
	unsigned int epochs = static_cast<unsigned int>(static_cast<double>(arm.epochs) * epochScale + 0.5);
	if (epochs == 0u)
		epochs = 1u;
	ModelCost modelCost;
	std::string split, scalarUnit, vecUnit;

	for (unsigned int s = 0u; s < seeds; ++s)
	{
		const uint64_t seed = 1000ULL + static_cast<uint64_t>(seedOffset + s);
		TaskData task;
		TaskModelHints hints;
		std::string err;
		if (!spec.build(task, hints, seed, dataDir, err))
		{
			std::fprintf(stderr, "ERROR: task %s failed to build: %s\n", spec.name, err.c_str());
			return 2;
		}
		nTrain = task.di.getTrainSize();
		nTest = task.di.getTestSize();
		split = task.split;
		scalarUnit = task.scalarUnitName;
		vecUnit = task.vecUnitName;
		modelCost = model_cost(arm, task, hints);
		augment_train(task, arm.augment, (seed * 7919ULL) + 13ULL);

		// `task` keeps the raw rows for the symmetry probe; the network trains
		// and is scored on `data`, which carries the arm's input preprocessing.
		InputScaler scaler;
		task.channelPerm = arm.channelPerm;
		TaskData data = task;
		if (arm.channelPerm > 0u)
			apply_channel_permutation(data, arm.channelPerm);
		if (arm.standardize)
		{
			scaler = fit_scaler(data, arm.isQnn() && data.speciesCount > 0u);
			apply_scaler(data, scaler);
		}

		glades::NNetwork* net = make_network(arm, task, hints, seed, &quietLogger);
		if (!net)
		{
			std::fprintf(stderr, "ERROR: %s/%s: invalid training configuration\n", spec.name, arm.id.c_str());
			return 2;
		}
		glades::Terminator term;
		term.setEpoch(static_cast<int>(epochs));
		if (!net->setTerminator(term).ok())
		{
			delete net;
			return 2;
		}

		const double t0 = now_seconds();
		const glades::NNetworkStatus st = net->train(&data.di);
		const double trainSeconds = now_seconds() - t0;
		if (!st.ok())
		{
			std::fprintf(stderr, "WARN: %s/%s seed=%llu: training failed: %s\n", spec.name, arm.id.c_str(),
			             static_cast<unsigned long long>(seed), st.message.c_str());
			++failed;
			delete net;
			continue;
		}

		Metrics m;
		const double p0 = now_seconds();
		const bool okTest = evaluate_split(*net, data, false, "", m);
		const double predictSeconds = now_seconds() - p0;
		Metrics trainMetrics;
		if (!okTest || !evaluate_split(*net, data, true, "train_", trainMetrics))
		{
			std::fprintf(stderr, "WARN: %s/%s seed=%llu: evaluation produced non-finite predictions\n",
			             spec.name, arm.id.c_str(), static_cast<unsigned long long>(seed));
			++failed;
			delete net;
			continue;
		}
		if (trainMetrics.count("train_rmse"))
			m["train_rmse"] = trainMetrics["train_rmse"];
		if (trainMetrics.count("train_acc_pct"))
			m["train_acc_pct"] = trainMetrics["train_acc_pct"];
		if (spec.extra)
			spec.extra(*net, task, scaler, seed, m);
		record(metrics, m);

		Metrics c;
		c["train_ms"] = trainSeconds * 1e3;
		c["predict_us_per_sample"] = predictSeconds * 1e6 / static_cast<double>(nTest);
		record(cost, c);

		// Symmetry probes: |f(g x) - g f(x)| in fp32 and, for QNN arms, with
		// fp16 / bf16 storage rounding of weights and layer values.
		if (task.symmetry != SYM_NONE)
		{
			Metrics e;
			e["equiv_err_fp32"] = symmetry_error(*net, task, scaler, false, seed + 5u);
			if (task.symmetry == SYM_O3)
				e["parity_err_fp32"] = symmetry_error(*net, task, scaler, true, seed + 6u);
			if (arm.isQnn())
			{
				if (set_eval_precision(*net, QC::EVAL_FP16))
					e["equiv_err_fp16"] = symmetry_error(*net, task, scaler, false, seed + 5u);
				if (set_eval_precision(*net, QC::EVAL_BF16))
					e["equiv_err_bf16"] = symmetry_error(*net, task, scaler, false, seed + 5u);
				set_eval_precision(*net, QC::EVAL_FP32);
			}
			record(symmetry, e);
		}
		delete net;
	}

	if (failed == seeds)
	{
		std::fprintf(stderr, "ERROR: %s/%s: every seed failed\n", spec.name, arm.id.c_str());
		return 3;
	}

	std::printf("{\"task\": \"%s\", \"group\": \"%s\", \"title\": \"%s\", \"arm\": \"%s\", \"label\": \"%s\", \"family\": \"%s\", ",
	            spec.name, spec.group, spec.title, arm.id.c_str(), arm.label.c_str(), family_name(arm));
	std::printf("\"primary\": \"%s\", \"lower_is_better\": %s, ", spec.primary, spec.lowerIsBetter ? "true" : "false");
	std::printf("\"seeds\": %u, \"failed_seeds\": %u, \"epochs\": %u, \"batch\": %d, \"augment\": %u, \"standardized_inputs\": %s, ",
	            seeds, failed, epochs, arm.batch, arm.augment, arm.standardize ? "true" : "false");
	std::printf("\"optimizer\": \"%s\", \"lr\": %.6g, \"n_train\": %u, \"n_test\": %u, ",
	            (arm.optimizer == glades::OptimizerConfig::ADAMW) ? "adamw" : "sgdm", arm.lr, nTrain, nTest);
	std::printf("\"params_active\": %.0f, \"params_stored\": %.0f, \"flops_forward\": %.0f, ",
	            modelCost.paramsActive, modelCost.paramsStored, modelCost.flopsForward);
	std::printf("\"split\": \"%s\", \"scalar_unit\": \"%s\", \"vector_unit\": \"%s\", ",
	            split.c_str(), scalarUnit.c_str(), vecUnit.c_str());
	print_series("metrics", metrics);
	std::printf(", ");
	print_series("cost", cost);
	std::printf(", ");
	print_series("symmetry", symmetry);
	std::printf("}\n");
	return 0;
}

} // namespace

int main(int argc, char** argv)
{
	glades::init();

	std::string taskName;
	std::string armId;
	std::string dataDir = "artifacts/qnn-datasets/prepared";
	unsigned int seeds = 10u;
	unsigned int seedOffset = 0u;
	double epochScale = 1.0;
	std::string overrideText;
	std::string finSplit = "test";
	unsigned int finFolds = 5u;
	bool doList = false;

	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--list") == 0)
			doList = true;
		else if (std::strcmp(argv[i], "--task") == 0 && i + 1 < argc)
			taskName = argv[++i];
		else if (std::strcmp(argv[i], "--arm") == 0 && i + 1 < argc)
			armId = argv[++i];
		else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc)
			seeds = static_cast<unsigned int>(std::atoi(argv[++i]));
		else if (std::strcmp(argv[i], "--seed-offset") == 0 && i + 1 < argc)
			seedOffset = static_cast<unsigned int>(std::atoi(argv[++i]));
		else if (std::strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc)
			dataDir = argv[++i];
		else if (std::strcmp(argv[i], "--epoch-scale") == 0 && i + 1 < argc)
			epochScale = std::atof(argv[++i]);
		else if (std::strcmp(argv[i], "--override") == 0 && i + 1 < argc)
			overrideText = argv[++i];
		else if (std::strcmp(argv[i], "--fin-split") == 0 && i + 1 < argc)
			finSplit = argv[++i];
		else if (std::strcmp(argv[i], "--fin-folds") == 0 && i + 1 < argc)
			finFolds = static_cast<unsigned int>(std::atoi(argv[++i]));
		else
		{
			std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
			return 1;
		}
	}

	set_financial_eval_options(finSplit, finFolds);
	std::vector<TaskSpec> tasks;
	register_all_tasks(tasks);

	if (doList)
	{
		for (size_t t = 0u; t < tasks.size(); ++t)
		{
			std::vector<Arm> arms;
			tasks[t].arms(arms);
			for (size_t a = 0u; a < arms.size(); ++a)
				std::printf("%s\t%s\t%s\t%s\n", tasks[t].group, tasks[t].name, arms[a].id.c_str(), arms[a].label.c_str());
		}
		return 0;
	}

	if (taskName.empty() || armId.empty() || seeds == 0u || epochScale <= 0.0)
	{
		std::fprintf(stderr, "Usage: %s --task NAME --arm ID [--seeds N] [--data-dir DIR] [--epoch-scale F] [--override k=v,...]\n", argv[0]);
		return 1;
	}

	for (size_t t = 0u; t < tasks.size(); ++t)
	{
		if (taskName != tasks[t].name)
			continue;
		std::vector<Arm> arms;
		tasks[t].arms(arms);
		for (size_t a = 0u; a < arms.size(); ++a)
		{
			if (armId != arms[a].id)
				continue;
			if (!apply_override(arms[a], overrideText))
			{
				std::fprintf(stderr, "ERROR: malformed --override: %s\n", overrideText.c_str());
				return 1;
			}
			return run_pair(tasks[t], arms[a], seeds, seedOffset, dataDir, epochScale);
		}
	}
	std::fprintf(stderr, "ERROR: unknown (task, arm) pair: (%s, %s)\n", taskName.c_str(), armId.c_str());
	return 1;
}
