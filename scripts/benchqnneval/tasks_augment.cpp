// Rotation-augmentation ablation on the existing Tier 1 / Tier 2 OOD tasks.
//
// docs/qnn-vs-dff.md compares the equivariant QNN against real-valued and
// standard-quaternion baselines that never see a rotated sample. These tasks
// rerun the same OOD protocols with rotation-augmented baselines:
//   xK      K randomly rotated copies of the training set, same epochs
//           (K times more gradient steps)
//   xK eq   K copies, epochs / K (the same number of gradient steps)
#include "eval_tasks.h"

#include "Backend/Machine Learning/DataObjects/QuaternionInput.h"

#include <cstdio>

namespace qeval {
namespace {

const unsigned int kCopies = 8u;

void adopt(const glades::QuaternionInput& qi, TaskData& task)
{
	Rows xs, ys, xt, yt;
	get_rows(qi, true, xs, ys);
	get_rows(qi, false, xt, yt);
	set_rows(task, xs, ys, xt, yt);
	task.symmetry = SYM_SO3;
}

bool build_so3_rot(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadSO3Rotation(128u, 256u, static_cast<unsigned int>(seed), true,
	                        glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_SPLIT_COMPONENTS))
	{
		err = "loadSO3Rotation failed";
		return false;
	}
	adopt(qi, task);
	task.outLayout.push_back(Segment(Segment::QUAT4, 0u, 1u));
	task.split = "loadSO3Rotation(oodHemisphereAndAngle): test on the held-out hemisphere and rotation-angle range";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

bool build_so3_comp(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadSO3Composition(128u, 256u, static_cast<unsigned int>(seed), true,
	                           glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_SPLIT_COMPONENTS))
	{
		err = "loadSO3Composition failed";
		return false;
	}
	adopt(qi, task);
	task.outLayout.push_back(Segment(Segment::QUAT4, 0u, 1u));
	task.split = "loadSO3Composition(oodRotatedFrame): test in the opposite reference frame";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

bool build_mol_pes(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadMolecularPES(192u, 256u, static_cast<unsigned int>(seed), true,
	                         glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_SPLIT_COMPONENTS))
	{
		err = "loadMolecularPES failed";
		return false;
	}
	adopt(qi, task);
	task.outLayout.push_back(Segment(Segment::QUAT4, 0u, 1u));
	task.split = "loadMolecularPES(oodOrientation): test on held-out molecular orientations";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

bool build_kepler(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadKeplerOrbit(192u, 256u, static_cast<unsigned int>(seed), true,
	                        glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_SPLIT_COMPONENTS))
	{
		err = "loadKeplerOrbit failed";
		return false;
	}
	adopt(qi, task);
	task.outLayout.push_back(Segment(Segment::QUAT4, 0u, 1u));
	task.split = "loadKeplerOrbit(oodOrbitalPlane): test on held-out orbital-plane inclinations";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

bool build_slater(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadSlaterKosterOrbital(192u, 256u, static_cast<unsigned int>(seed), true,
	                                glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_REAL_PART))
	{
		err = "loadSlaterKosterOrbital failed";
		return false;
	}
	adopt(qi, task);
	task.outLayout.push_back(Segment(Segment::SCALAR, 0u, 1u));
	task.split = "loadSlaterKosterOrbital(oodOrientation): test on held-out bond orientations";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

bool build_chiral(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	glades::QuaternionInput qi;
	if (!qi.loadMolecularChirality(180u, 240u, static_cast<unsigned int>(seed), true,
	                               glades::QUAT_PACK_GROUPS_OF_4, glades::QUAT_READOUT_REAL_PART))
	{
		err = "loadMolecularChirality failed";
		return false;
	}
	adopt(qi, task);
	task.classification = true;
	task.outLayout.push_back(Segment(Segment::CLASS, 0u, 3u));
	task.split = "loadMolecularChirality(oodOrientation): test on held-out molecular orientations";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

std::string shape(const char* family, unsigned int h1, unsigned int h2)
{
	char buf[96];
	if (h2 > 0u)
		std::snprintf(buf, sizeof(buf), "%s [%u, %u]", family, h1, h2);
	else
		std::snprintf(buf, sizeof(buf), "%s [%u]", family, h1);
	return std::string(buf);
}

Arm named(Arm arm, const std::string& id, const std::string& label)
{
	arm.id = id;
	arm.label = label;
	return arm;
}

// The ablation matrix shared by every task: hidden quaternion widths (q1, q2),
// width-matched DFF (w1, w2 = 4x the quaternion widths) and parameter-matched
// DFF (p1, p2), with the learning rates of the documented Tier 1 / Tier 2 runs.
void ablation_arms(std::vector<Arm>& out,
                   unsigned int q1, unsigned int q2,
                   unsigned int w1, unsigned int w2,
                   unsigned int p1, unsigned int p2,
                   float lrQnn, float lrDff, float wd, unsigned int epochs)
{
	const unsigned int eqEpochs = epochs / kCopies;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, q1, q2)
	                    .withLr(lrQnn).withWd(wd).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, q1, q2)
	                     .withLr(lrQnn).withWd(wd).withEpochs(epochs);
	const Arm wide = dff("", "", w1, w2).withSgdm(lrDff).withWd(wd).withEpochs(epochs);
	const Arm slim = dff("", "", p1, p2).withSgdm(lrDff).withWd(wd).withEpochs(epochs);

	const std::string so3Name = shape("QNN-SO3-Equiv", q1, q2);
	const std::string stdName = shape("QNN-Std", q1, q2);
	const std::string wideName = shape("DFF [width=]", w1, w2);
	const std::string slimName = shape("DFF [param=]", p1, p2);

	out.push_back(named(so3, "qnn_so3", so3Name));
	out.push_back(named(Arm(so3).withAugment(kCopies), "qnn_so3_aug8", so3Name + " + aug x8"));
	out.push_back(named(stdQ, "qnn_std", stdName));
	out.push_back(named(Arm(stdQ).withAugment(kCopies), "qnn_std_aug8", stdName + " + aug x8"));
	out.push_back(named(Arm(stdQ).withAugment(kCopies).withEpochs(eqEpochs), "qnn_std_aug8_eq", stdName + " + aug x8 eq"));
	out.push_back(named(wide, "dff_w", wideName));
	out.push_back(named(Arm(wide).withAugment(kCopies), "dff_w_aug8", wideName + " + aug x8"));
	out.push_back(named(Arm(wide).withAugment(kCopies).withEpochs(eqEpochs), "dff_w_aug8_eq", wideName + " + aug x8 eq"));
	out.push_back(named(Arm(wide).withAugment(32u), "dff_w_aug32", wideName + " + aug x32"));
	out.push_back(named(slim, "dff_p", slimName));
	out.push_back(named(Arm(slim).withAugment(kCopies), "dff_p_aug8", slimName + " + aug x8"));
}

void arms_so3_rot(std::vector<Arm>& out) { ablation_arms(out, 8u, 0u, 32u, 0u, 10u, 0u, 0.02f, 0.05f, 1e-5f, 400u); }
void arms_so3_comp(std::vector<Arm>& out) { ablation_arms(out, 6u, 0u, 24u, 0u, 8u, 0u, 0.02f, 0.05f, 1e-5f, 400u); }
void arms_mol_pes(std::vector<Arm>& out) { ablation_arms(out, 8u, 6u, 32u, 24u, 14u, 11u, 0.015f, 0.03f, 1e-5f, 400u); }
void arms_kepler(std::vector<Arm>& out) { ablation_arms(out, 8u, 6u, 32u, 24u, 14u, 11u, 0.015f, 0.02f, 1e-5f, 400u); }
void arms_slater(std::vector<Arm>& out) { ablation_arms(out, 8u, 6u, 32u, 24u, 14u, 11u, 0.015f, 0.03f, 1e-5f, 400u); }
void arms_chiral(std::vector<Arm>& out) { ablation_arms(out, 8u, 0u, 32u, 0u, 14u, 0u, 0.02f, 0.05f, 1e-4f, 304u); }

} // namespace

void register_augment_tasks(std::vector<TaskSpec>& out)
{
	const TaskSpec specs[] = {
		{ "aug_so3_rot_ood", "augment", "SO(3) vector rotation (OOD)", build_so3_rot, arms_so3_rot, NULL, "rmse", true },
		{ "aug_so3_comp_ood", "augment", "Quaternion composition (OOD)", build_so3_comp, arms_so3_comp, NULL, "rmse", true },
		{ "aug_mol_pes_ood", "augment", "H2O PES + force (OOD)", build_mol_pes, arms_mol_pes, NULL, "rmse", true },
		{ "aug_kepler_ood", "augment", "Kepler energy + LRL vector (OOD)", build_kepler, arms_kepler, NULL, "rmse", true },
		{ "aug_slater_ood", "augment", "Slater-Koster p-p overlap (OOD)", build_slater, arms_slater, NULL, "rmse", true },
		{ "aug_chiral_ood", "augment", "Molecular chirality, 3 classes (OOD)", build_chiral, arms_chiral, NULL, "acc_pct", false }
	};
	for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i)
		out.push_back(specs[i]);
}

} // namespace qeval
