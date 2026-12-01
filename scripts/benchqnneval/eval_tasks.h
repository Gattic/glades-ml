// Task registry for the QNN evaluation-program benchmark worker.
#ifndef BENCH_QNN_EVAL_TASKS_H
#define BENCH_QNN_EVAL_TASKS_H

#include "eval_model.h"

#include <string>
#include <vector>

namespace qeval {

struct TaskSpec
{
	const char* name;
	// "augment" (rotation-augmentation ablation), "tier3" (real quantum
	// chemistry), "tier4" (new modalities), "scaling" (compute studies).
	const char* group;
	const char* title;
	// Builds the train/test data for one seed. `dataDir` holds the prepared
	// external datasets (scripts/benchqnneval/prep_datasets.py).
	bool (*build)(TaskData&, TaskModelHints&, uint64_t seed, const std::string& dataDir, std::string& err);
	void (*arms)(std::vector<Arm>&);
	// Optional task-specific metrics computed on the trained network. The task
	// holds raw rows; inputs fed to the network must pass through the scaler.
	void (*extra)(glades::NNetwork&, const TaskData&, const InputScaler&, uint64_t seed, Metrics&);
	// Headline metric and its direction, used for ranking and the Pareto table.
	const char* primary;
	bool lowerIsBetter;
};

void register_augment_tasks(std::vector<TaskSpec>& out);
void register_external_tasks(std::vector<TaskSpec>& out);
void register_synthetic_tasks(std::vector<TaskSpec>& out);
void register_financial_tasks(std::vector<TaskSpec>& out);
void set_financial_eval_options(const std::string& splitMode, unsigned int numFolds);
void apply_channel_permutation(TaskData& data, unsigned int perm);

inline void register_all_tasks(std::vector<TaskSpec>& out)
{
	register_augment_tasks(out);
	register_external_tasks(out);
	register_synthetic_tasks(out);
	register_financial_tasks(out);
}

} // namespace qeval

#endif
