// Tasks built from real external datasets (prepared by prep_datasets.py):
// MD17 energies + forces, QM9 properties, QM9 stereocentre handedness, BROAD
// inertial attitude increments and ModelNet10 point clouds.
#include "eval_tasks.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace qeval {
namespace {

struct Table
{
	std::vector<long> ints; // rows, cols, then dataset-specific integers
	std::vector<long> extra; // optional third line
	Rows rows;
};

bool read_table(const std::string& path, bool hasExtraLine, Table& table, std::string& err)
{
	std::ifstream in(path.c_str());
	if (!in)
	{
		err = "cannot open " + path + " (run scripts/benchqnneval/fetch_datasets.sh)";
		return false;
	}
	std::string line;
	std::getline(in, line); // description
	std::getline(in, line);
	{
		std::istringstream is(line);
		long v = 0;
		while (is >> v)
			table.ints.push_back(v);
	}
	if (table.ints.size() < 2u)
	{
		err = "malformed header in " + path;
		return false;
	}
	if (hasExtraLine)
	{
		std::getline(in, line);
		std::istringstream is(line);
		long v = 0;
		while (is >> v)
			table.extra.push_back(v);
	}
	const size_t rows = static_cast<size_t>(table.ints[0]);
	const size_t cols = static_cast<size_t>(table.ints[1]);
	table.rows.assign(rows, std::vector<float>(cols, 0.0f));
	for (size_t r = 0u; r < rows; ++r)
	{
		for (size_t c = 0u; c < cols; ++c)
		{
			if (!(in >> table.rows[r][c]))
			{
				err = "truncated table " + path;
				return false;
			}
		}
	}
	return true;
}

// Fisher-Yates permutation of [0, n).
std::vector<unsigned int> permutation(unsigned int n, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	std::vector<unsigned int> idx(n);
	for (unsigned int i = 0u; i < n; ++i)
		idx[i] = i;
	for (unsigned int i = n; i > 1u; --i)
	{
		unsigned int j = static_cast<unsigned int>(glades::rng::uniform_double(eng, 0.0, 1.0) * static_cast<double>(i));
		if (j >= i)
			j = i - 1u;
		std::swap(idx[i - 1u], idx[j]);
	}
	return idx;
}

struct ByColumn
{
	const Rows* rows;
	unsigned int column;
	bool operator()(unsigned int a, unsigned int b) const { return (*rows)[a][column] < (*rows)[b][column]; }
};

void mean_std(const std::vector<double>& v, double& mean, double& std)
{
	mean = 0.0;
	for (size_t i = 0u; i < v.size(); ++i)
		mean += v[i] / static_cast<double>(v.size());
	double acc = 0.0;
	for (size_t i = 0u; i < v.size(); ++i)
		acc += (v[i] - mean) * (v[i] - mean);
	std = std::sqrt(acc / static_cast<double>(v.size()));
	if (std < 1e-12)
		std = 1.0;
}

// ---------------------------------------------------------------------------
// MD17: energy + per-atom forces of one molecule
//
// Split by geometry: molecular-dynamics frames are ranked by potential
// energy; training and the in-distribution test use the relaxed 60% of
// frames, the OOD test the most strained 20%.
// ---------------------------------------------------------------------------

bool build_md17(const char* molecule, TaskData& task, TaskModelHints& hints,
                uint64_t seed, const std::string& dataDir, std::string& err)
{
	Table table;
	if (!read_table(dataDir + "/md17_" + molecule + ".txt", true, table, err))
		return false;
	const unsigned int atoms = static_cast<unsigned int>(table.ints[2]);
	const unsigned int frames = static_cast<unsigned int>(table.rows.size());
	const unsigned int nTrain = 800u, nId = 300u, nOod = 300u;

	std::vector<unsigned int> byEnergy(frames);
	for (unsigned int i = 0u; i < frames; ++i)
		byEnergy[i] = i;
	ByColumn cmp = { &table.rows, 0u };
	std::sort(byEnergy.begin(), byEnergy.end(), cmp);
	const unsigned int relaxedCount = (frames * 6u) / 10u;
	const unsigned int strainedStart = (frames * 8u) / 10u;

	const std::vector<unsigned int> relaxedOrder = permutation(relaxedCount, seed * 31u + 1u);
	const std::vector<unsigned int> strainedOrder = permutation(frames - strainedStart, seed * 31u + 2u);
	std::vector<unsigned int> pick;
	for (unsigned int i = 0u; i < nTrain + nId; ++i)
		pick.push_back(byEnergy[relaxedOrder[i]]);
	for (unsigned int i = 0u; i < nOod; ++i)
		pick.push_back(byEnergy[strainedStart + strainedOrder[i]]);

	// Normalization from the training frames only.
	std::vector<double> energies, forces;
	double radiusSq = 0.0;
	for (unsigned int i = 0u; i < nTrain; ++i)
	{
		const std::vector<float>& row = table.rows[pick[i]];
		energies.push_back(row[0]);
		double c[3] = { 0.0, 0.0, 0.0 };
		for (unsigned int a = 0u; a < atoms; ++a)
			for (unsigned int k = 0u; k < 3u; ++k)
				c[k] += row[1u + 3u * a + k] / static_cast<double>(atoms);
		for (unsigned int a = 0u; a < atoms; ++a)
		{
			for (unsigned int k = 0u; k < 3u; ++k)
			{
				const double d = row[1u + 3u * a + k] - c[k];
				radiusSq += d * d;
				forces.push_back(row[1u + 3u * atoms + 3u * a + k]);
			}
		}
	}
	double meanE = 0.0, stdE = 1.0, meanF = 0.0, stdF = 1.0;
	mean_std(energies, meanE, stdE);
	mean_std(forces, meanF, stdF);
	const double posScale = std::sqrt(radiusSq / static_cast<double>(nTrain * atoms));

	Rows xs[2], ys[2];
	for (size_t i = 0u; i < pick.size(); ++i)
	{
		const std::vector<float>& row = table.rows[pick[i]];
		double c[3] = { 0.0, 0.0, 0.0 };
		for (unsigned int a = 0u; a < atoms; ++a)
			for (unsigned int k = 0u; k < 3u; ++k)
				c[k] += row[1u + 3u * a + k] / static_cast<double>(atoms);
		std::vector<float> x(4u * atoms, 0.0f), y(4u * atoms, 0.0f);
		for (unsigned int a = 0u; a < atoms; ++a)
		{
			const long z = table.extra[a];
			x[4u * a] = (z == 1) ? 1.0f : ((z == 6) ? 2.0f : ((z == 7) ? 3.0f : 4.0f));
			// The energy is predicted on the scalar lane of every atom's output.
			y[4u * a] = static_cast<float>((row[0] - meanE) / stdE);
			for (unsigned int k = 0u; k < 3u; ++k)
			{
				x[4u * a + 1u + k] = static_cast<float>((row[1u + 3u * a + k] - c[k]) / posScale);
				y[4u * a + 1u + k] = static_cast<float>(row[1u + 3u * atoms + 3u * a + k] / stdF);
			}
		}
		const size_t part = (i < nTrain) ? 0u : 1u;
		xs[part].push_back(x);
		ys[part].push_back(y);
	}
	set_rows(task, xs[0], ys[0], xs[1], ys[1]);
	task.symmetry = SYM_SO3;
	task.outLayout.push_back(Segment(Segment::QUAT4, 0u, atoms));
	task.tokenCount = atoms;
	task.speciesCount = 5u;
	task.scalarUnit = stdE;
	task.vecUnit = stdF;
	task.scalarUnitName = "kcal/mol";
	task.vecUnitName = "kcal/mol/A";
	task.addTestPart("id", nId);
	task.addTestPart("ood", nOod);
	task.split = "frames ranked by potential energy: train and id on the relaxed 60%, ood on the most strained 20%";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	hints.perTokenReadout = true;
	return true;
}

bool build_md17_ethanol(TaskData& t, TaskModelHints& h, uint64_t s, const std::string& d, std::string& e) { return build_md17("ethanol", t, h, s, d, e); }
bool build_md17_aspirin(TaskData& t, TaskModelHints& h, uint64_t s, const std::string& d, std::string& e) { return build_md17("aspirin", t, h, s, d, e); }
bool build_md17_malonaldehyde(TaskData& t, TaskModelHints& h, uint64_t s, const std::string& d, std::string& e) { return build_md17("malonaldehyde", t, h, s, d, e); }
bool build_md17_uracil(TaskData& t, TaskModelHints& h, uint64_t s, const std::string& d, std::string& e) { return build_md17("uracil", t, h, s, d, e); }

Arm named(Arm arm, const char* id, const char* label)
{
	arm.id = id;
	arm.label = label;
	return arm;
}

// `lrSo3`: the dense equivariant arms tolerate 6e-3 on the 9- and 12-atom
// molecules and need 3e-3 on aspirin (21 atoms) in single-seed pilots.
void md17_arms(std::vector<Arm>& out, float lrSo3)
{
	const unsigned int epochs = 400u;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 48u, 48u).withLr(lrSo3).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 48u, 48u)
	                     .withLr(0.003f).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", 192u, 192u).withSgdm(0.005f).withEpochs(epochs).withStandardizedInputs();

	out.push_back(named(so3, "qnn_so3", "QNN-SO3-Equiv [48, 48]"));
	out.push_back(named(Arm(so3).withResidual().withNorm(QC::NORM_LAYER), "qnn_so3_res_norm",
	                    "QNN-SO3-Equiv [48, 48] + residual + LayerNorm"));
	out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u)
	                        .withTokens(2u).withResidual().withNorm(QC::NORM_LAYER).withLr(0.003f).withEpochs(epochs / 2u),
	                    "qnn_so3_attn", "QNN-SO3-Equiv attention, per-atom tokens [16, 16]"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std [48, 48]"));
	out.push_back(named(Arm(stdQ).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_aug8_eq", "QNN-Std [48, 48] + aug x8 eq"));
	out.push_back(named(wide, "dff_w", "DFF [width=] [192, 192]"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] [192, 192] + aug x8 eq"));
	out.push_back(named(dff("", "", 64u, 64u).withSgdm(0.005f).withEpochs(epochs).withStandardizedInputs(),
	                    "dff_p", "DFF [param=] [64, 64]"));
}

void arms_md17(std::vector<Arm>& out) { md17_arms(out, 0.006f); }
void arms_md17_aspirin(std::vector<Arm>& out) { md17_arms(out, 0.003f); }

// ---------------------------------------------------------------------------
// QM9: dipole moment, HOMO-LUMO gap and atomization energy per atom
//
// Split by molecular size: train and id on molecules with <= 8 heavy atoms,
// ood on molecules with 9 heavy atoms.
// ---------------------------------------------------------------------------

bool build_qm9(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string& dataDir, std::string& err)
{
	Table table;
	if (!read_table(dataDir + "/qm9_subset.txt", false, table, err))
		return false;
	const unsigned int maxAtoms = 29u;
	const unsigned int smallCount = static_cast<unsigned int>(table.ints[2]);
	const unsigned int largeCount = static_cast<unsigned int>(table.rows.size()) - smallCount;
	const unsigned int nTrain = 1000u, nId = 300u, nOod = 300u;

	const std::vector<unsigned int> smallOrder = permutation(smallCount, seed * 37u + 1u);
	const std::vector<unsigned int> largeOrder = permutation(largeCount, seed * 37u + 2u);
	std::vector<unsigned int> pick;
	for (unsigned int i = 0u; i < nTrain + nId; ++i)
		pick.push_back(smallOrder[i]);
	for (unsigned int i = 0u; i < nOod; ++i)
		pick.push_back(smallCount + largeOrder[i]);

	std::vector<double> target[3];
	double radiusSq = 0.0, atomCount = 0.0;
	for (unsigned int i = 0u; i < nTrain; ++i)
	{
		const std::vector<float>& row = table.rows[pick[i]];
		target[0].push_back(row[2]);
		target[1].push_back(row[3]);
		target[2].push_back(row[4] / row[0]);
		for (unsigned int a = 0u; a < static_cast<unsigned int>(row[0]); ++a)
		{
			for (unsigned int k = 0u; k < 3u; ++k)
				radiusSq += static_cast<double>(row[5u + 4u * a + 1u + k]) * row[5u + 4u * a + 1u + k];
			atomCount += 1.0;
		}
	}
	double mean[3], std[3];
	for (unsigned int k = 0u; k < 3u; ++k)
		mean_std(target[k], mean[k], std[k]);
	const double posScale = std::sqrt(radiusSq / atomCount);

	Rows xs[2], ys[2];
	for (size_t i = 0u; i < pick.size(); ++i)
	{
		const std::vector<float>& row = table.rows[pick[i]];
		std::vector<float> x(4u * maxAtoms, 0.0f), y(3u, 0.0f);
		for (unsigned int a = 0u; a < maxAtoms; ++a)
		{
			x[4u * a] = row[5u + 4u * a];
			for (unsigned int k = 0u; k < 3u; ++k)
				x[4u * a + 1u + k] = static_cast<float>(row[5u + 4u * a + 1u + k] / posScale);
		}
		y[0] = static_cast<float>((row[2] - mean[0]) / std[0]);
		y[1] = static_cast<float>((row[3] - mean[1]) / std[1]);
		y[2] = static_cast<float>(((row[4] / row[0]) - mean[2]) / std[2]);
		const size_t part = (i < nTrain) ? 0u : 1u;
		xs[part].push_back(x);
		ys[part].push_back(y);
	}
	set_rows(task, xs[0], ys[0], xs[1], ys[1]);
	task.symmetry = SYM_SO3;
	task.outLayout.push_back(Segment(Segment::SCALAR, 0u, 3u));
	task.tokenCount = maxAtoms;
	task.speciesCount = 6u;
	const char* names[3] = { "mu", "gap", "u0" };
	for (unsigned int k = 0u; k < 3u; ++k)
	{
		task.outputNames.push_back(names[k]);
		task.outputUnits.push_back(std[k]);
	}
	task.scalarUnitName = "mu [D], gap [eV], u0 [kcal/mol per atom]";
	task.addTestPart("id", nId);
	task.addTestPart("ood", nOod);
	task.split = "by molecular size: train and id on <= 8 heavy atoms, ood on 9 heavy atoms";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

void arms_qm9(std::vector<Arm>& out)
{
	const unsigned int epochs = 200u;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 12u, 12u)
	                    .withResidual().withNorm(QC::NORM_LAYER).withLr(0.003f).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 12u, 12u)
	                     .withResidual().withNorm(QC::NORM_LAYER).withLr(0.003f).withEpochs(epochs).withStandardizedInputs();
	const Arm flat = dff("", "", 128u, 64u).withSgdm(0.005f).withEpochs(epochs).withStandardizedInputs();

	out.push_back(named(Arm(so3).withTokens(1u), "qnn_so3_attn", "QNN-SO3-Equiv attention, atom tokens [12, 12]"));
	out.push_back(named(Arm(so3).withTokens(0u), "qnn_so3_pool", "QNN-SO3-Equiv atom tokens, no attention [12, 12]"));
	out.push_back(named(Arm(stdQ).withTokens(1u), "qnn_std_attn", "QNN-Std attention, atom tokens [12, 12]"));
	out.push_back(named(Arm(stdQ).withTokens(1u).withAugment(4u).withEpochs(epochs / 4u), "qnn_std_attn_aug4_eq",
	                    "QNN-Std attention [12, 12] + aug x4 eq"));
	out.push_back(named(flat, "dff_flat", "DFF flat [128, 64]"));
	out.push_back(named(Arm(flat).withAugment(4u).withEpochs(epochs / 4u), "dff_flat_aug4_eq", "DFF flat [128, 64] + aug x4 eq"));
}

// ---------------------------------------------------------------------------
// QM9 stereocentre handedness
//
// Each sample is a real tetrahedral carbon stereocentre: the bond vectors to
// its three highest-ranked substituents (Cl(3,0) pair layout: species tag in
// the scalar, bond vector in the vector grade) and the signed handedness chi
// in the pseudoscalar grade of the output.
//
// Split by orientation: QM9 stores molecules in arbitrary frames, so training
// stereocentres are first turned until the highest-ranked bond lies within
// 45 deg of +z. Test parts:
//   id      held-out stereocentres, same orientation cone
//   mirror  mirror images (enantiomers) of training stereocentres, same cone
//   rot     held-out stereocentres in arbitrary orientations
// ---------------------------------------------------------------------------

// Rotation that takes the first bond into a random direction of the 45 deg
// cone around +z, followed by a random spin about that direction.
Quaternion cone_rotation(const std::vector<float>& row, glades::rng::Engine& eng)
{
	const Quaternion a = Quaternion(0.0f, row[2], row[3], row[4]).normalized();
	const float polar = glades::rng::uniform_float(eng, 0.0f, 0.785398f);
	const float azimuth = glades::rng::uniform_float(eng, 0.0f, 6.283185f);
	const Quaternion target(0.0f, std::sin(polar) * std::cos(azimuth), std::sin(polar) * std::sin(azimuth), std::cos(polar));
	// Half-way quaternion 1 + target (x) conj(a) rotates a onto target.
	Quaternion q = Quaternion::one() + Quaternion::mulConjRight(target, a);
	q = (q.norm() < 1e-4f) ? Quaternion(0.0f, 1.0f, 0.0f, 0.0f) : q.normalized();
	const float spin = glades::rng::uniform_float(eng, 0.0f, 6.283185f);
	const Quaternion twist(std::cos(0.5f * spin), std::sin(0.5f * spin) * target.i,
	                       std::sin(0.5f * spin) * target.j, std::sin(0.5f * spin) * target.k);
	return Quaternion::mul(twist, q);
}

std::vector<float> chirality_input(const std::vector<float>& row, const Quaternion& q)
{
	std::vector<float> x(24u, 0.0f);
	for (unsigned int k = 0u; k < 3u; ++k)
	{
		const Quaternion v = Quaternion::rotateVec(q, Quaternion(0.0f, row[2u + 4u * k], row[3u + 4u * k], row[4u + 4u * k]));
		x[8u * k] = row[1u + 4u * k] / 5.0f;
		x[8u * k + 5u] = v.i / 1.5f;
		x[8u * k + 6u] = v.j / 1.5f;
		x[8u * k + 7u] = v.k / 1.5f;
	}
	return x;
}

std::vector<float> chirality_target(float chi)
{
	std::vector<float> y(8u, 0.0f);
	y[4] = chi;
	return y;
}

bool build_chirality(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string& dataDir, std::string& err)
{
	Table table;
	if (!read_table(dataDir + "/qm9_chirality.txt", false, table, err))
		return false;
	const unsigned int nTrain = 1200u, nHeld = 400u;
	const std::vector<unsigned int> order = permutation(static_cast<unsigned int>(table.rows.size()), seed * 41u + 1u);
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 41u + 2u);

	task.symmetry = SYM_O3;
	task.outLayout.push_back(Segment(Segment::PAIR8, 0u, 1u));
	task.signOutput = 4;

	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain; ++i)
	{
		const std::vector<float>& row = table.rows[order[i]];
		xTrain.push_back(chirality_input(row, cone_rotation(row, eng)));
		yTrain.push_back(chirality_target(row[0]));
	}
	for (unsigned int i = 0u; i < nHeld; ++i)
	{
		const std::vector<float>& row = table.rows[order[nTrain + i]];
		xTest.push_back(chirality_input(row, cone_rotation(row, eng)));
		yTest.push_back(chirality_target(row[0]));
	}
	// Reflection x -> -x (rotation by pi about x, then inversion) maps a
	// stereocentre to its enantiomer and keeps the first bond inside the cone.
	GroupElement mirror;
	mirror.u = Quaternion(0.0f, 1.0f, 0.0f, 0.0f);
	mirror.improper = true;
	for (unsigned int i = 0u; i < nHeld; ++i)
	{
		std::vector<float> x = xTrain[i];
		std::vector<float> y = yTrain[i];
		act_on_input(task, x, mirror);
		act_on_output(task, y, mirror);
		xTest.push_back(x);
		yTest.push_back(y);
	}
	for (unsigned int i = 0u; i < nHeld; ++i)
	{
		std::vector<float> x = xTest[i];
		std::vector<float> y = yTest[i];
		const GroupElement g = random_element(eng, SYM_O3, false);
		act_on_input(task, x, g);
		act_on_output(task, y, g);
		xTest.push_back(x);
		yTest.push_back(y);
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.addTestPart("id", nHeld);
	task.addTestPart("mirror", nHeld);
	task.addTestPart("rot", nHeld);
	task.split = "train and id: highest-ranked bond within 45 deg of +z; mirror: enantiomers of training "
	             "stereocentres in the same cone; rot: held-out stereocentres in arbitrary orientations";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

void arms_chirality(std::vector<Arm>& out)
{
	const unsigned int epochs = 120u;
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 8u, 8u).withLr(0.01f).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", 32u, 32u).withSgdm(0.02f).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(qnn("", "", QC::LAYER_CL3_EQUIVARIANT, QC::ACT_POLAR_TANH, 8u, 8u).withLr(0.01f).withEpochs(epochs),
	                    "qnn_cl3", "QNN-Cl(3,0) O(3)-equivariant [8, 8]"));
	out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 8u, 8u).withLr(0.01f).withEpochs(epochs),
	                    "qnn_so3", "QNN-SO3-Equiv [8, 8]"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std [8, 8]"));
	out.push_back(named(Arm(stdQ).withAugment(8u), "qnn_std_aug8", "QNN-Std [8, 8] + aug x8"));
	out.push_back(named(wide, "dff_w", "DFF [width=] [32, 32]"));
	out.push_back(named(Arm(wide).withAugment(8u), "dff_w_aug8", "DFF [width=] [32, 32] + aug x8"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] [32, 32] + aug x8 eq"));
}

// ---------------------------------------------------------------------------
// BROAD: body-frame attitude increment from gyroscope segments
//
// Input: 8 consecutive gyro-segment rotors; target: the optical ground-truth
// attitude increment over the window. Split by motion: train and id on slow
// rotations (different recordings), ood on fast rotations.
// ---------------------------------------------------------------------------

bool append_table_rows(const std::string& path, Rows& rows, std::string& err)
{
	Table table;
	if (!read_table(path, false, table, err))
		return false;
	rows.insert(rows.end(), table.rows.begin(), table.rows.end());
	return true;
}

void split_window_rows(const Rows& source, const std::vector<unsigned int>& order, unsigned int count,
                       Rows& xs, Rows& ys)
{
	for (unsigned int i = 0u; i < count; ++i)
	{
		const std::vector<float>& row = source[order[i]];
		xs.push_back(std::vector<float>(row.begin(), row.begin() + 32));
		ys.push_back(std::vector<float>(row.begin() + 32, row.end()));
	}
}

bool build_broad(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string& dataDir, std::string& err)
{
	Rows slowTrain, slowHeld, fast;
	if (!append_table_rows(dataDir + "/broad_01_undisturbed_slow_rotation_A.txt", slowTrain, err) ||
	    !append_table_rows(dataDir + "/broad_02_undisturbed_slow_rotation_B.txt", slowTrain, err) ||
	    !append_table_rows(dataDir + "/broad_03_undisturbed_slow_rotation_C.txt", slowHeld, err) ||
	    !append_table_rows(dataDir + "/broad_06_undisturbed_fast_rotation_A.txt", fast, err) ||
	    !append_table_rows(dataDir + "/broad_07_undisturbed_fast_rotation_B.txt", fast, err))
		return false;
	const unsigned int nTrain = 1200u, nId = 400u, nOod = 400u;
	Rows xTrain, yTrain, xTest, yTest;
	split_window_rows(slowTrain, permutation(static_cast<unsigned int>(slowTrain.size()), seed * 43u + 1u), nTrain, xTrain, yTrain);
	split_window_rows(slowHeld, permutation(static_cast<unsigned int>(slowHeld.size()), seed * 43u + 2u), nId, xTest, yTest);
	split_window_rows(fast, permutation(static_cast<unsigned int>(fast.size()), seed * 43u + 3u), nOod, xTest, yTest);
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.symmetry = SYM_SO3;
	task.outLayout.push_back(Segment(Segment::ROTQUAT4, 0u, 1u));
	task.addTestPart("id", nId);
	task.addTestPart("ood", nOod);
	task.split = "by motion: train on slow-rotation recordings A and B, id on slow-rotation recording C, ood on fast-rotation recordings";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

// Non-learned reference: compose the eight segment rotors (plain gyro integration).
void extra_broad(glades::NNetwork&, const TaskData& task, const InputScaler&, uint64_t, Metrics& m)
{
	Rows xs, ys;
	get_rows(task.di, false, xs, ys);
	size_t begin = 0u;
	for (size_t p = 0u; p < task.testPartNames.size(); ++p)
	{
		double sum = 0.0;
		for (size_t r = begin; r < begin + task.testPartSizes[p]; ++r)
		{
			Quaternion total = Quaternion::one();
			for (unsigned int k = 0u; k < 8u; ++k)
				total = total * Quaternion(xs[r][4u * k], xs[r][4u * k + 1u], xs[r][4u * k + 2u], xs[r][4u * k + 3u]);
			double dot = std::fabs(static_cast<double>(Quaternion::dot(total.normalized(),
			                       Quaternion(ys[r][0], ys[r][1], ys[r][2], ys[r][3]))));
			dot = (dot > 1.0) ? 1.0 : dot;
			sum += rad_to_deg(2.0 * std::acos(dot));
		}
		m[task.testPartNames[p] + "_gyro_integration_deg"] = sum / static_cast<double>(task.testPartSizes[p]);
		begin += task.testPartSizes[p];
	}
}

void arms_broad(std::vector<Arm>& out)
{
	const unsigned int epochs = 160u;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 12u, 12u).withLr(0.005f).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 12u, 12u).withLr(0.005f).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", 48u, 48u).withSgdm(0.01f).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(so3, "qnn_so3", "QNN-SO3-Equiv [12, 12]"));
	out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 12u, 12u, 12u)
	                        .withResidual().withNorm(QC::NORM_ROTOR).withLr(0.005f).withEpochs(epochs),
	                    "qnn_so3_deep", "QNN-SO3-Equiv [12, 12, 12] + residual + rotor norm"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std [12, 12]"));
	out.push_back(named(Arm(stdQ).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_aug8_eq", "QNN-Std [12, 12] + aug x8 eq"));
	out.push_back(named(wide, "dff_w", "DFF [width=] [48, 48]"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] [48, 48] + aug x8 eq"));
	out.push_back(named(dff("", "", 16u, 16u).withSgdm(0.01f).withEpochs(epochs).withStandardizedInputs(),
	                    "dff_p", "DFF [param=] [16, 16]"));
}

// ---------------------------------------------------------------------------
// ModelNet10 point clouds (32 surface points per shape)
//
// Train on the canonical poses. Test parts: aligned (canonical pose) and
// rotated (the same shapes under random SO(3) rotations).
// ---------------------------------------------------------------------------

struct ByRadius
{
	const float* points;
	bool operator()(unsigned int a, unsigned int b) const
	{
		const float ra = points[3u * a] * points[3u * a] + points[3u * a + 1u] * points[3u * a + 1u] + points[3u * a + 2u] * points[3u * a + 2u];
		const float rb = points[3u * b] * points[3u * b] + points[3u * b + 1u] * points[3u * b + 1u] + points[3u * b + 2u] * points[3u * b + 2u];
		return ra < rb;
	}
};

// Points sorted by radius: a rotation-invariant canonical order for the flat DFF.
// Each token is (radius, point). The cloud is centred with unit RMS radius, so
// the first two moments of the points are the same for every shape; the radius
// in the scalar lane gives every model a rotation-invariant per-point feature
// that still distinguishes shapes after pooling.
void modelnet_rows(const Table& table, unsigned int classes, unsigned int points, Rows& xs, Rows& ys)
{
	for (size_t r = 0u; r < table.rows.size(); ++r)
	{
		const std::vector<float>& row = table.rows[r];
		std::vector<unsigned int> order(points);
		for (unsigned int i = 0u; i < points; ++i)
			order[i] = i;
		ByRadius cmp = { &row[1] };
		std::sort(order.begin(), order.end(), cmp);
		std::vector<float> x(4u * points, 0.0f), y(classes, 0.0f);
		for (unsigned int i = 0u; i < points; ++i)
		{
			float radiusSq = 0.0f;
			for (unsigned int c = 0u; c < 3u; ++c)
			{
				x[4u * i + 1u + c] = row[1u + 3u * order[i] + c];
				radiusSq += x[4u * i + 1u + c] * x[4u * i + 1u + c];
			}
			x[4u * i] = std::sqrt(radiusSq);
		}
		y[static_cast<unsigned int>(row[0])] = 1.0f;
		xs.push_back(x);
		ys.push_back(y);
	}
}

bool build_modelnet(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string& dataDir, std::string& err)
{
	Table train, test;
	if (!read_table(dataDir + "/modelnet10_train.txt", false, train, err) ||
	    !read_table(dataDir + "/modelnet10_test.txt", false, test, err))
		return false;
	const unsigned int classes = static_cast<unsigned int>(train.ints[2]);
	const unsigned int points = static_cast<unsigned int>(train.ints[3]);
	Rows xTrain, yTrain, xTest, yTest;
	modelnet_rows(train, classes, points, xTrain, yTrain);
	modelnet_rows(test, classes, points, xTest, yTest);

	task.symmetry = SYM_SO3;
	task.classification = true;
	task.outLayout.push_back(Segment(Segment::CLASS, 0u, classes));
	const size_t aligned = xTest.size();
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 47u + 1u);
	for (size_t r = 0u; r < aligned; ++r)
	{
		std::vector<float> x = xTest[r];
		act_on_input(task, x, random_element(eng, SYM_SO3, false));
		xTest.push_back(x);
		yTest.push_back(yTest[r]);
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.tokenCount = points;
	task.addTestPart("aligned", static_cast<unsigned int>(aligned));
	task.addTestPart("rotated", static_cast<unsigned int>(aligned));
	task.split = "train on canonical poses; aligned: canonical test poses; rotated: the same test shapes under random SO(3) rotations";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

void arms_modelnet(std::vector<Arm>& out)
{
	// Pilot: the equivariant classifiers train slowly (the first two moments
	// of a normalized cloud carry no class information) and need a small
	// learning rate; 240 epochs for every arm, 30 x 8 copies for "aug x8 eq".
	const unsigned int epochs = 240u;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u)
	                    .withResidual().withNorm(QC::NORM_LAYER).withLr(0.0005f).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                     .withResidual().withNorm(QC::NORM_LAYER).withLr(0.003f).withEpochs(epochs).withStandardizedInputs();
	const Arm flat = dff("", "", 128u, 64u).withSgdm(0.01f).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(Arm(so3).withTokens(2u).withLr(0.001f), "qnn_so3_attn2", "QNN-SO3-Equiv, 2 attention blocks [16, 16]"));
	out.push_back(named(Arm(so3).withTokens(1u), "qnn_so3_attn", "QNN-SO3-Equiv, 1 attention block [16, 16]"));
	out.push_back(named(Arm(so3).withTokens(0u), "qnn_so3_pool", "QNN-SO3-Equiv, no attention [16, 16]"));
	out.push_back(named(Arm(stdQ).withTokens(1u), "qnn_std_attn", "QNN-Std, 1 attention block [16, 16]"));
	out.push_back(named(Arm(stdQ).withTokens(1u).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_attn_aug8_eq",
	                    "QNN-Std, 1 attention block + aug x8 eq"));
	out.push_back(named(flat, "dff_flat", "DFF flat (radius-sorted points) [128, 64]"));
	out.push_back(named(Arm(flat).withAugment(8u).withEpochs(epochs / 8u), "dff_flat_aug8_eq", "DFF flat [128, 64] + aug x8 eq"));
}

} // namespace

void register_external_tasks(std::vector<TaskSpec>& out)
{
	const TaskSpec specs[] = {
		{ "md17_ethanol", "tier3", "MD17 ethanol: energy + forces", build_md17_ethanol, arms_md17, NULL, "ood_vec_mae", true },
		{ "md17_malonaldehyde", "tier3", "MD17 malonaldehyde: energy + forces", build_md17_malonaldehyde, arms_md17, NULL, "ood_vec_mae", true },
		{ "md17_uracil", "tier3", "MD17 uracil: energy + forces", build_md17_uracil, arms_md17, NULL, "ood_vec_mae", true },
		{ "md17_aspirin", "tier3", "MD17 aspirin: energy + forces", build_md17_aspirin, arms_md17_aspirin, NULL, "ood_vec_mae", true },
		{ "qm9_props", "tier3", "QM9: dipole, HOMO-LUMO gap, atomization energy", build_qm9, arms_qm9, NULL, "ood_rmse", true },
		{ "qm9_chirality", "tier3", "QM9 stereocentre handedness", build_chirality, arms_chirality, NULL, "rot_sign_acc_pct", false },
		{ "imu_broad", "tier4", "BROAD inertial attitude increment", build_broad, arms_broad, extra_broad, "ood_rot_angle_deg", true },
		{ "modelnet10", "tier4", "ModelNet10 point clouds (32 points)", build_modelnet, arms_modelnet, NULL, "rotated_acc_pct", false }
	};
	for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i)
		out.push_back(specs[i]);
}

} // namespace qeval
