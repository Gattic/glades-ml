// Synthetic tier-4 tasks: rigid-body geometry and robot kinematics with dual
// quaternions, N-body dynamics, crystal systems under O(3), and the CUDA
// scaling study.
#include "eval_tasks.h"

#include <algorithm>
#include <cmath>

namespace qeval {
namespace {

const double kPi = 3.14159265358979323846;

float uniform(glades::rng::Engine& eng, float lo, float hi)
{
	return glades::rng::uniform_float(eng, lo, hi);
}

Quaternion random_axis(glades::rng::Engine& eng)
{
	Quaternion a(0.0f, glades::rng::standard_normal(eng), glades::rng::standard_normal(eng), glades::rng::standard_normal(eng));
	return a.normalized();
}

Quaternion axis_angle(const Quaternion& axis, float angle)
{
	const float s = sinf(0.5f * angle);
	return Quaternion(cosf(0.5f * angle), s * axis.i, s * axis.j, s * axis.k);
}

Quaternion cross(const Quaternion& a, const Quaternion& b)
{
	return Quaternion(0.0f, a.j * b.k - a.k * b.j, a.k * b.i - a.i * b.k, a.i * b.j - a.j * b.i);
}

Arm named(Arm arm, const char* id, const char* label)
{
	arm.id = id;
	arm.label = label;
	return arm;
}

// A dual quaternion as the pair (real, dual).
struct Dual
{
	Quaternion r;
	Quaternion d;

	Dual() : r(Quaternion::one()), d(Quaternion::zero()) {}
	Dual(const Quaternion& r_, const Quaternion& d_) : r(r_), d(d_) {}
};

Dual mul(const Dual& a, const Dual& b)
{
	Dual o;
	glades::qnn_ops::pairMul(a.r, a.d, b.r, b.d, 0.0f, o.r, o.d);
	return o;
}

// sigma x sigma^-1 for a unit dual quaternion sigma.
Dual conjugate_by(const Dual& sigma, const Dual& x)
{
	return mul(mul(sigma, x), Dual(sigma.r.conj(), sigma.d.conj()));
}

// Rigid motion: rotate by q, then translate by t.
Dual pose(const Quaternion& q, const Quaternion& t)
{
	return Dual(q, Quaternion::mul(t, q) * 0.5f);
}

// Rotation by `angle` about the line with unit direction w through point p.
Dual screw_rotation(const Quaternion& w, const Quaternion& p, float angle)
{
	const float s = sinf(0.5f * angle);
	const Quaternion m = cross(p, w);
	return Dual(Quaternion(cosf(0.5f * angle), s * w.i, s * w.j, s * w.k),
	            Quaternion(0.0f, s * m.i, s * m.j, s * m.k));
}

void push(std::vector<float>& row, const Dual& x)
{
	const Quaternion parts[2] = { x.r, x.d };
	for (unsigned int p = 0u; p < 2u; ++p)
	{
		row.push_back(parts[p].r);
		row.push_back(parts[p].i);
		row.push_back(parts[p].j);
		row.push_back(parts[p].k);
	}
}

// Frame change: a small one near the training frame, or an arbitrary rotation
// with a large translation (the OOD "displaced reference frame").
Dual random_frame(glades::rng::Engine& eng, bool displaced)
{
	const float maxAngle = displaced ? static_cast<float>(kPi) : static_cast<float>(kPi / 6.0);
	const float reach = displaced ? 1.0f : 0.2f;
	return pose(axis_angle(random_axis(eng), uniform(eng, 0.0f, maxAngle)),
	            Quaternion(0.0f, uniform(eng, -reach, reach), uniform(eng, -reach, reach), uniform(eng, -reach, reach)));
}

void finish_dual_task(TaskData& task, TaskModelHints& hints, const Rows& xTrain, const Rows& yTrain,
                      const Rows& xTest, const Rows& yTest, unsigned int nId, unsigned int nOod)
{
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.symmetry = SYM_SE3;
	task.addTestPart("id", nId);
	task.addTestPart("ood", nOod);
	task.split = "by reference frame: train and id near the base frame (rotation <= 30 deg, offset <= 0.2), "
	             "ood in displaced frames (any rotation, offset <= 1)";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
}

// ---------------------------------------------------------------------------
// SE(3) line transform and pose composition
// ---------------------------------------------------------------------------

Dual random_pose(glades::rng::Engine& eng)
{
	return pose(axis_angle(random_axis(eng), uniform(eng, 0.0f, static_cast<float>(kPi / 3.0))),
	            Quaternion(0.0f, uniform(eng, -0.4f, 0.4f), uniform(eng, -0.4f, 0.4f), uniform(eng, -0.4f, 0.4f)));
}

// Plucker line (direction, moment) as a pure dual quaternion.
Dual random_line(glades::rng::Engine& eng)
{
	const Quaternion w = random_axis(eng);
	const Quaternion p(0.0f, uniform(eng, -0.5f, 0.5f), uniform(eng, -0.5f, 0.5f), uniform(eng, -0.5f, 0.5f));
	return Dual(w, cross(p, w));
}

bool build_se3(bool compose, TaskData& task, TaskModelHints& hints, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 53u + (compose ? 2u : 1u));
	const unsigned int nTrain = 256u, nId = 256u, nOod = 256u;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain + nId + nOod; ++i)
	{
		const Dual a = random_pose(eng);
		const Dual b = compose ? random_pose(eng) : random_line(eng);
		const Dual out = compose ? mul(a, b) : conjugate_by(a, b);
		const Dual frame = random_frame(eng, i >= nTrain + nId);
		std::vector<float> x, y;
		push(x, conjugate_by(frame, a));
		push(x, conjugate_by(frame, b));
		push(y, conjugate_by(frame, out));
		if (i < nTrain)
		{
			xTrain.push_back(x);
			yTrain.push_back(y);
		}
		else
		{
			xTest.push_back(x);
			yTest.push_back(y);
		}
	}
	task.outLayout.push_back(Segment(Segment::PAIR8, 0u, 1u));
	finish_dual_task(task, hints, xTrain, yTrain, xTest, yTest, nId, nOod);
	return true;
}

bool build_se3_line(TaskData& t, TaskModelHints& h, uint64_t s, const std::string&, std::string&) { return build_se3(false, t, h, s); }
bool build_se3_compose(TaskData& t, TaskModelHints& h, uint64_t s, const std::string&, std::string&) { return build_se3(true, t, h, s); }

void dual_arms(std::vector<Arm>& out, unsigned int q, unsigned int w, unsigned int epochs, float lrQnn, float lrDff)
{
	const Arm dual = qnn("", "", QC::LAYER_SE3_DUAL_EQUIVARIANT, QC::ACT_POLAR_TANH, q, q).withLr(lrQnn).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, q, q).withLr(lrQnn).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", w, w).withSgdm(lrDff).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(dual, "qnn_dual", "QNN dual-quaternion SE(3)-equivariant"));
	out.push_back(named(Arm(dual).withResidual().withNorm(QC::NORM_ROTOR), "qnn_dual_res_norm",
	                    "QNN dual-quaternion + residual + rotor norm"));
	out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, q, q).withLr(lrQnn).withEpochs(epochs),
	                    "qnn_so3", "QNN-SO3-Equiv (rotation only)"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std"));
	out.push_back(named(Arm(stdQ).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_aug8_eq", "QNN-Std + SE(3) aug x8 eq"));
	out.push_back(named(wide, "dff_w", "DFF [width=]"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] + SE(3) aug x8 eq"));
	out.push_back(named(Arm(wide).withAugment(8u), "dff_w_aug8", "DFF [width=] + SE(3) aug x8"));
}

void arms_se3(std::vector<Arm>& out) { dual_arms(out, 8u, 32u, 400u, 0.01f, 0.02f); }

// ---------------------------------------------------------------------------
// Franka Emika Panda kinematics (modified Denavit-Hartenberg parameters from
// the Franka Control Interface documentation; lengths in metres)
// ---------------------------------------------------------------------------

const unsigned int kJoints = 7u;
const double kDhA[kJoints] = { 0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088 };
const double kDhD[kJoints] = { 0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0 };
const double kDhAlpha[kJoints] = { 0.0, -kPi / 2.0, kPi / 2.0, kPi / 2.0, -kPi / 2.0, kPi / 2.0, kPi / 2.0 };
const double kJointLo[kJoints] = { -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973 };
const double kJointHi[kJoints] = { 2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973 };

struct Screw
{
	Quaternion w; // unit direction
	Quaternion p; // point on the axis
};

// Joint axes in the base frame at the zero configuration. Frame i follows
// frame i-1 by Rot_x(alpha) Trans_x(a) Rot_z(theta) Trans_z(d).
void franka_screws(Screw* screws)
{
	Dual frame;
	for (unsigned int i = 0u; i < kJoints; ++i)
	{
		const Dual twist = pose(axis_angle(Quaternion(0.0f, 1.0f, 0.0f, 0.0f), static_cast<float>(kDhAlpha[i])),
		                        Quaternion::zero());
		const Dual shift = pose(Quaternion::one(), Quaternion(0.0f, static_cast<float>(kDhA[i]), 0.0f, 0.0f));
		const Dual lift = pose(Quaternion::one(), Quaternion(0.0f, 0.0f, 0.0f, static_cast<float>(kDhD[i])));
		frame = mul(mul(mul(frame, twist), shift), lift);
		screws[i].w = Quaternion::rotateVec(frame.r, Quaternion(0.0f, 0.0f, 0.0f, 1.0f));
		screws[i].p = Quaternion::mul(frame.d, frame.r.conj()) * 2.0f;
		screws[i].p.r = 0.0f;
	}
}

void random_configuration(glades::rng::Engine& eng, float* theta)
{
	// Central 70% of every joint range.
	for (unsigned int i = 0u; i < kJoints; ++i)
	{
		const double mid = 0.5 * (kJointLo[i] + kJointHi[i]);
		const double half = 0.35 * (kJointHi[i] - kJointLo[i]);
		theta[i] = static_cast<float>(mid + half * uniform(eng, -1.0f, 1.0f));
	}
}

// Forward kinematics as a product of exponentials. Input: the seven joint
// motions exp(theta_i xi_i / 2) about the world-frame joint axes of a robot
// whose base is placed by a random frame. Target: the end-effector
// displacement, their ordered product.
bool build_franka_fk(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string&)
{
	Screw screws[kJoints];
	franka_screws(screws);
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 59u + 1u);
	const unsigned int nTrain = 512u, nId = 256u, nOod = 256u;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain + nId + nOod; ++i)
	{
		float theta[kJoints];
		random_configuration(eng, theta);
		const Dual frame = random_frame(eng, i >= nTrain + nId);
		Dual total;
		std::vector<float> x, y;
		for (unsigned int j = 0u; j < kJoints; ++j)
		{
			const Dual joint = screw_rotation(screws[j].w, screws[j].p, theta[j]);
			total = mul(total, joint);
			push(x, conjugate_by(frame, joint));
		}
		push(y, conjugate_by(frame, total));
		if (i < nTrain)
		{
			xTrain.push_back(x);
			yTrain.push_back(y);
		}
		else
		{
			xTest.push_back(x);
			yTest.push_back(y);
		}
	}
	task.outLayout.push_back(Segment(Segment::PAIR8, 0u, 1u));
	finish_dual_task(task, hints, xTrain, yTrain, xTest, yTest, nId, nOod);
	return true;
}

// Physical error of the predicted end-effector displacement per test part:
// rotation angle [deg] and translation [mm].
void extra_franka_fk(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler, uint64_t, Metrics& m)
{
	Rows xs, ys;
	get_rows(task.di, false, xs, ys);
	std::vector<float> pred;
	size_t begin = 0u;
	for (size_t p = 0u; p < task.testPartNames.size(); ++p)
	{
		double rot = 0.0, trans = 0.0;
		const size_t n = task.testPartSizes[p];
		for (size_t r = begin; r < begin + n; ++r)
		{
			std::vector<float> x = xs[r];
			scaler.apply(x);
			if (!predict_row(net, x, task.realOut, pred))
				return;
			const Quaternion qp = Quaternion(pred[0], pred[1], pred[2], pred[3]);
			const Quaternion qt = Quaternion(ys[r][0], ys[r][1], ys[r][2], ys[r][3]);
			const float norm = qp.norm();
			if (norm < 1e-6f)
				return;
			double dot = std::fabs(static_cast<double>(Quaternion::dot(qp, qt))) / norm;
			dot = (dot > 1.0) ? 1.0 : dot;
			rot += rad_to_deg(2.0 * std::acos(dot));
			// t = 2 d r* for a unit dual quaternion; the prediction is divided by |r|^2.
			const Quaternion tp = Quaternion::mul(Quaternion(pred[4], pred[5], pred[6], pred[7]), qp.conj()) * (2.0f / (norm * norm));
			const Quaternion tt = Quaternion::mul(Quaternion(ys[r][4], ys[r][5], ys[r][6], ys[r][7]), qt.conj()) * 2.0f;
			const double dx = tp.i - tt.i, dy = tp.j - tt.j, dz = tp.k - tt.k;
			trans += 1000.0 * std::sqrt(dx * dx + dy * dy + dz * dz);
		}
		m[task.testPartNames[p] + "_rot_err_deg"] = rot / static_cast<double>(n);
		m[task.testPartNames[p] + "_trans_err_mm"] = trans / static_cast<double>(n);
		begin += n;
	}
}

void arms_franka_fk(std::vector<Arm>& out) { dual_arms(out, 16u, 64u, 400u, 0.005f, 0.01f); }

// Resolved-rate inverse kinematics. Input: the seven Jacobian columns (joint
// twists at the current configuration, world frame) and a desired end-effector
// twist. Target: the damped least-squares joint rates
//   qdot = J^T (J J^T + lambda^2 I)^-1 V,
// which are invariant under a change of reference frame.
bool solve6(double A[6][6], double b[6])
{
	for (unsigned int c = 0u; c < 6u; ++c)
	{
		unsigned int pivot = c;
		for (unsigned int r = c + 1u; r < 6u; ++r)
			if (std::fabs(A[r][c]) > std::fabs(A[pivot][c]))
				pivot = r;
		if (std::fabs(A[pivot][c]) < 1e-12)
			return false;
		for (unsigned int k = 0u; k < 6u; ++k)
			std::swap(A[c][k], A[pivot][k]);
		std::swap(b[c], b[pivot]);
		for (unsigned int r = c + 1u; r < 6u; ++r)
		{
			const double f = A[r][c] / A[c][c];
			for (unsigned int k = c; k < 6u; ++k)
				A[r][k] -= f * A[c][k];
			b[r] -= f * b[c];
		}
	}
	for (int r = 5; r >= 0; --r)
	{
		for (unsigned int k = static_cast<unsigned int>(r) + 1u; k < 6u; ++k)
			b[r] -= A[r][k] * b[k];
		b[r] /= A[r][r];
	}
	return true;
}

bool build_franka_ik(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string& err)
{
	Screw screws[kJoints];
	franka_screws(screws);
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 61u + 1u);
	const unsigned int nTrain = 768u, nId = 256u, nOod = 256u;
	const double lambda2 = 0.1 * 0.1;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain + nId + nOod; ++i)
	{
		float theta[kJoints];
		random_configuration(eng, theta);
		// Column j is joint axis j carried by the motion of joints 1..j-1.
		Dual columns[kJoints];
		Dual carried;
		double J[6][kJoints];
		for (unsigned int j = 0u; j < kJoints; ++j)
		{
			columns[j] = conjugate_by(carried, Dual(screws[j].w, cross(screws[j].p, screws[j].w)));
			carried = mul(carried, screw_rotation(screws[j].w, screws[j].p, theta[j]));
			J[0][j] = columns[j].r.i; J[1][j] = columns[j].r.j; J[2][j] = columns[j].r.k;
			J[3][j] = columns[j].d.i; J[4][j] = columns[j].d.j; J[5][j] = columns[j].d.k;
		}
		const Dual twist(Quaternion(0.0f, uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f)),
		                 Quaternion(0.0f, uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f)));
		double A[6][6], b[6] = { twist.r.i, twist.r.j, twist.r.k, twist.d.i, twist.d.j, twist.d.k };
		for (unsigned int r = 0u; r < 6u; ++r)
		{
			for (unsigned int c = 0u; c < 6u; ++c)
			{
				A[r][c] = (r == c) ? lambda2 : 0.0;
				for (unsigned int j = 0u; j < kJoints; ++j)
					A[r][c] += J[r][j] * J[c][j];
			}
		}
		if (!solve6(A, b))
		{
			err = "singular damped least-squares system";
			return false;
		}
		const Dual frame = random_frame(eng, i >= nTrain + nId);
		std::vector<float> x, y(kJoints, 0.0f);
		for (unsigned int j = 0u; j < kJoints; ++j)
		{
			push(x, conjugate_by(frame, columns[j]));
			for (unsigned int r = 0u; r < 6u; ++r)
				y[j] += static_cast<float>(J[r][j] * b[r]);
		}
		push(x, conjugate_by(frame, twist));
		if (i < nTrain)
		{
			xTrain.push_back(x);
			yTrain.push_back(y);
		}
		else
		{
			xTest.push_back(x);
			yTest.push_back(y);
		}
	}
	// One global output scale (the joint rates share a unit).
	double sumSq = 0.0;
	for (size_t r = 0u; r < yTrain.size(); ++r)
		for (unsigned int j = 0u; j < kJoints; ++j)
			sumSq += static_cast<double>(yTrain[r][j]) * yTrain[r][j];
	const float scale = static_cast<float>(std::sqrt(sumSq / static_cast<double>(yTrain.size() * kJoints)));
	for (size_t r = 0u; r < yTrain.size(); ++r)
		for (unsigned int j = 0u; j < kJoints; ++j)
			yTrain[r][j] /= scale;
	for (size_t r = 0u; r < yTest.size(); ++r)
		for (unsigned int j = 0u; j < kJoints; ++j)
			yTest[r][j] /= scale;

	task.outLayout.push_back(Segment(Segment::SCALAR, 0u, kJoints));
	finish_dual_task(task, hints, xTrain, yTrain, xTest, yTest, nId, nOod);
	task.scalarUnit = scale;
	task.scalarUnitName = "rad/s per unit twist";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

void arms_franka_ik(std::vector<Arm>& out) { dual_arms(out, 16u, 64u, 300u, 0.005f, 0.01f); }

// ---------------------------------------------------------------------------
// Gravitational three-body dynamics (G = 1): a star and two planets in the
// centre-of-mass frame. One-step map over dt, scored one-step and as a
// closed-loop rollout with energy and angular-momentum drift.
// Split by orbital plane: train and id within 25 deg of the z axis, ood at
// 65..115 deg.
// ---------------------------------------------------------------------------

const unsigned int kBodies = 3u;
const double kMass[kBodies] = { 1.0, 0.05, 0.05 };
const double kStep = 0.1;
const unsigned int kSubsteps = 16u;

struct State
{
	double r[kBodies][3];
	double v[kBodies][3];
};

void accelerations(const State& s, double a[kBodies][3])
{
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		a[i][0] = a[i][1] = a[i][2] = 0.0;
		for (unsigned int j = 0u; j < kBodies; ++j)
		{
			if (i == j)
				continue;
			double d[3], r2 = 0.0;
			for (unsigned int k = 0u; k < 3u; ++k)
			{
				d[k] = s.r[j][k] - s.r[i][k];
				r2 += d[k] * d[k];
			}
			const double inv = kMass[j] / (r2 * std::sqrt(r2));
			for (unsigned int k = 0u; k < 3u; ++k)
				a[i][k] += inv * d[k];
		}
	}
}

// Fourth-order Runge-Kutta over kStep in kSubsteps substeps.
State advance(State s)
{
	const double h = kStep / static_cast<double>(kSubsteps);
	for (unsigned int n = 0u; n < kSubsteps; ++n)
	{
		State k[4], tmp = s;
		double a[kBodies][3];
		for (unsigned int stage = 0u; stage < 4u; ++stage)
		{
			accelerations(tmp, a);
			for (unsigned int i = 0u; i < kBodies; ++i)
			{
				for (unsigned int c = 0u; c < 3u; ++c)
				{
					k[stage].r[i][c] = tmp.v[i][c];
					k[stage].v[i][c] = a[i][c];
				}
			}
			const double w = (stage == 2u) ? h : 0.5 * h;
			if (stage < 3u)
			{
				for (unsigned int i = 0u; i < kBodies; ++i)
				{
					for (unsigned int c = 0u; c < 3u; ++c)
					{
						tmp.r[i][c] = s.r[i][c] + w * k[stage].r[i][c];
						tmp.v[i][c] = s.v[i][c] + w * k[stage].v[i][c];
					}
				}
			}
		}
		for (unsigned int i = 0u; i < kBodies; ++i)
		{
			for (unsigned int c = 0u; c < 3u; ++c)
			{
				s.r[i][c] += (h / 6.0) * (k[0].r[i][c] + 2.0 * k[1].r[i][c] + 2.0 * k[2].r[i][c] + k[3].r[i][c]);
				s.v[i][c] += (h / 6.0) * (k[0].v[i][c] + 2.0 * k[1].v[i][c] + 2.0 * k[2].v[i][c] + k[3].v[i][c]);
			}
		}
	}
	return s;
}

double energy(const State& s)
{
	double e = 0.0;
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		e += 0.5 * kMass[i] * (s.v[i][0] * s.v[i][0] + s.v[i][1] * s.v[i][1] + s.v[i][2] * s.v[i][2]);
		for (unsigned int j = i + 1u; j < kBodies; ++j)
		{
			double r2 = 0.0;
			for (unsigned int k = 0u; k < 3u; ++k)
				r2 += (s.r[i][k] - s.r[j][k]) * (s.r[i][k] - s.r[j][k]);
			e -= kMass[i] * kMass[j] / std::sqrt(r2);
		}
	}
	return e;
}

void angular_momentum(const State& s, double L[3])
{
	L[0] = L[1] = L[2] = 0.0;
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		L[0] += kMass[i] * (s.r[i][1] * s.v[i][2] - s.r[i][2] * s.v[i][1]);
		L[1] += kMass[i] * (s.r[i][2] * s.v[i][0] - s.r[i][0] * s.v[i][2]);
		L[2] += kMass[i] * (s.r[i][0] * s.v[i][1] - s.r[i][1] * s.v[i][0]);
	}
}

// Near-circular, near-coplanar planets around the star, centre-of-mass frame.
State random_system(glades::rng::Engine& eng, bool tilted)
{
	State s;
	for (unsigned int c = 0u; c < 3u; ++c)
		s.r[0][c] = s.v[0][c] = 0.0;
	const float radius[2] = { uniform(eng, 0.8f, 1.2f), uniform(eng, 1.7f, 2.3f) };
	for (unsigned int p = 0u; p < 2u; ++p)
	{
		const float phase = uniform(eng, 0.0f, static_cast<float>(2.0 * kPi));
		const float speed = std::sqrt(static_cast<float>(kMass[0]) / radius[p]) * uniform(eng, 0.92f, 1.08f);
		const float lift = uniform(eng, -0.05f, 0.05f);
		s.r[p + 1u][0] = radius[p] * std::cos(phase);
		s.r[p + 1u][1] = radius[p] * std::sin(phase);
		s.r[p + 1u][2] = radius[p] * lift;
		s.v[p + 1u][0] = -speed * std::sin(phase);
		s.v[p + 1u][1] = speed * std::cos(phase);
		s.v[p + 1u][2] = speed * uniform(eng, -0.05f, 0.05f);
	}
	// Tilt the orbital plane away from z by the split's inclination range.
	const double lo = tilted ? 65.0 : 0.0, hi = tilted ? 115.0 : 25.0;
	const float tilt = static_cast<float>((lo + (hi - lo) * uniform(eng, 0.0f, 1.0f)) * kPi / 180.0);
	const float heading = uniform(eng, 0.0f, static_cast<float>(2.0 * kPi));
	const Quaternion q = axis_angle(Quaternion(0.0f, std::cos(heading), std::sin(heading), 0.0f), tilt);
	double com[3] = { 0.0, 0.0, 0.0 }, vcom[3] = { 0.0, 0.0, 0.0 }, total = 0.0;
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		const Quaternion r = Quaternion::rotateVec(q, Quaternion(0.0f, static_cast<float>(s.r[i][0]), static_cast<float>(s.r[i][1]), static_cast<float>(s.r[i][2])));
		const Quaternion v = Quaternion::rotateVec(q, Quaternion(0.0f, static_cast<float>(s.v[i][0]), static_cast<float>(s.v[i][1]), static_cast<float>(s.v[i][2])));
		s.r[i][0] = r.i; s.r[i][1] = r.j; s.r[i][2] = r.k;
		s.v[i][0] = v.i; s.v[i][1] = v.j; s.v[i][2] = v.k;
		total += kMass[i];
		for (unsigned int c = 0u; c < 3u; ++c)
		{
			com[c] += kMass[i] * s.r[i][c];
			vcom[c] += kMass[i] * s.v[i][c];
		}
	}
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		for (unsigned int c = 0u; c < 3u; ++c)
		{
			s.r[i][c] -= com[c] / total;
			s.v[i][c] -= vcom[c] / total;
		}
	}
	return s;
}

// Row layout: (mass, r_i) x3 then (mass, v_i) x3.
std::vector<float> state_row(const State& s)
{
	std::vector<float> x(8u * kBodies, 0.0f);
	for (unsigned int i = 0u; i < kBodies; ++i)
	{
		x[4u * i] = static_cast<float>(kMass[i]);
		x[4u * (kBodies + i)] = static_cast<float>(kMass[i]);
		for (unsigned int c = 0u; c < 3u; ++c)
		{
			x[4u * i + 1u + c] = static_cast<float>(s.r[i][c]);
			x[4u * (kBodies + i) + 1u + c] = static_cast<float>(s.v[i][c]);
		}
	}
	return x;
}

void add_samples(glades::rng::Engine& eng, bool tilted, unsigned int systems, unsigned int perSystem,
                 Rows& xs, Rows& ys)
{
	for (unsigned int n = 0u; n < systems; ++n)
	{
		State s = random_system(eng, tilted);
		for (unsigned int k = 0u; k < perSystem; ++k)
		{
			// Decorrelate the samples of one trajectory.
			for (unsigned int skip = 0u; skip < 3u; ++skip)
				s = advance(s);
			const State next = advance(s);
			std::vector<float> y(6u * kBodies, 0.0f);
			for (unsigned int i = 0u; i < kBodies; ++i)
			{
				for (unsigned int c = 0u; c < 3u; ++c)
				{
					y[3u * i + c] = static_cast<float>(next.r[i][c] - s.r[i][c]);
					y[3u * (kBodies + i) + c] = static_cast<float>(next.v[i][c] - s.v[i][c]);
				}
			}
			xs.push_back(state_row(s));
			ys.push_back(y);
			s = next;
		}
	}
}

bool build_nbody(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string&)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 67u + 1u);
	Rows xTrain, yTrain, xTest, yTest;
	add_samples(eng, false, 60u, 16u, xTrain, yTrain);
	add_samples(eng, false, 30u, 10u, xTest, yTest);
	add_samples(eng, true, 30u, 10u, xTest, yTest);

	// Isotropic scales for the position and velocity increments.
	double sumR = 0.0, sumV = 0.0;
	for (size_t r = 0u; r < yTrain.size(); ++r)
	{
		for (unsigned int c = 0u; c < 3u * kBodies; ++c)
		{
			sumR += static_cast<double>(yTrain[r][c]) * yTrain[r][c];
			sumV += static_cast<double>(yTrain[r][3u * kBodies + c]) * yTrain[r][3u * kBodies + c];
		}
	}
	const double count = static_cast<double>(yTrain.size() * 3u * kBodies);
	const float scaleR = static_cast<float>(std::sqrt(sumR / count));
	const float scaleV = static_cast<float>(std::sqrt(sumV / count));
	Rows* targets[2] = { &yTrain, &yTest };
	for (unsigned int t = 0u; t < 2u; ++t)
	{
		for (size_t r = 0u; r < targets[t]->size(); ++r)
		{
			for (unsigned int c = 0u; c < 3u * kBodies; ++c)
			{
				(*targets[t])[r][c] /= scaleR;
				(*targets[t])[r][3u * kBodies + c] /= scaleV;
			}
		}
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.symmetry = SYM_SO3;
	task.outLayout.push_back(Segment(Segment::VEC3, 0u, 2u * kBodies));
	task.aux.push_back(scaleR);
	task.aux.push_back(scaleV);
	task.addTestPart("id", 300u);
	task.addTestPart("ood", 300u);
	task.split = "by orbital plane: train and id within 25 deg of the z axis, ood tilted by 65..115 deg";
	hints.readout = QC::READOUT_VECTOR_PART;
	return true;
}

// Closed-loop rollout on tilted (ood) systems: the network's increments are
// fed back for 40 steps and compared with the integrator.
void extra_nbody(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler, uint64_t seed, Metrics& m)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 67u + 9u);
	const unsigned int systems = 16u, steps = 40u;
	double posErr = 0.0, energyDrift = 0.0, momentumDrift = 0.0;
	std::vector<float> pred;
	for (unsigned int n = 0u; n < systems; ++n)
	{
		const State start = random_system(eng, true);
		State truth = start, model = start;
		for (unsigned int k = 0u; k < steps; ++k)
		{
			truth = advance(truth);
			std::vector<float> x = state_row(model);
			scaler.apply(x);
			if (!predict_row(net, x, task.realOut, pred))
				return;
			for (unsigned int i = 0u; i < kBodies; ++i)
			{
				for (unsigned int c = 0u; c < 3u; ++c)
				{
					model.r[i][c] += task.aux[0] * pred[3u * i + c];
					model.v[i][c] += task.aux[1] * pred[3u * (kBodies + i) + c];
				}
			}
		}
		for (unsigned int i = 0u; i < kBodies; ++i)
		{
			double d2 = 0.0;
			for (unsigned int c = 0u; c < 3u; ++c)
				d2 += (model.r[i][c] - truth.r[i][c]) * (model.r[i][c] - truth.r[i][c]);
			posErr += std::sqrt(d2) / static_cast<double>(kBodies * systems);
		}
		double L0[3], L1[3];
		angular_momentum(start, L0);
		angular_momentum(model, L1);
		const double l0 = std::sqrt(L0[0] * L0[0] + L0[1] * L0[1] + L0[2] * L0[2]);
		const double dl = std::sqrt((L1[0] - L0[0]) * (L1[0] - L0[0]) + (L1[1] - L0[1]) * (L1[1] - L0[1]) + (L1[2] - L0[2]) * (L1[2] - L0[2]));
		energyDrift += std::fabs((energy(model) - energy(start)) / energy(start)) / static_cast<double>(systems);
		momentumDrift += (dl / l0) / static_cast<double>(systems);
	}
	m["rollout_pos_err"] = posErr;
	m["rollout_energy_drift"] = energyDrift;
	m["rollout_angmom_drift"] = momentumDrift;
}

void arms_nbody(std::vector<Arm>& out)
{
	const unsigned int epochs = 240u;
	const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u).withLr(0.005f).withEpochs(epochs);
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u).withLr(0.005f).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", 64u, 64u).withSgdm(0.01f).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(so3, "qnn_so3", "QNN-SO3-Equiv [16, 16], vector readout"));
	out.push_back(named(Arm(so3).withResidual().withNorm(QC::NORM_LAYER), "qnn_so3_res_norm",
	                    "QNN-SO3-Equiv [16, 16] + residual + LayerNorm"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std [16, 16]"));
	out.push_back(named(Arm(stdQ).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_aug8_eq", "QNN-Std [16, 16] + aug x8 eq"));
	out.push_back(named(wide, "dff_w", "DFF [width=] [64, 64]"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] [64, 64] + aug x8 eq"));
	out.push_back(named(Arm(wide).withAugment(8u), "dff_w_aug8", "DFF [width=] [64, 64] + aug x8"));
}

// ---------------------------------------------------------------------------
// Crystal systems from three lattice vectors (Cl(3,0) pair layout)
//
// Seven classes: triclinic, monoclinic, orthorhombic, tetragonal, trigonal
// (rhombohedral cell), hexagonal, cubic. Cell parameters are drawn with
// margins (unequal lengths differ by >= 15%, non-right angles by >= 8 deg),
// the cell is scaled to unit mean edge and the three vectors are given in
// random order. Split by orientation: train and id within 20 deg of the
// conventional setting; rot: random rotations; improper: random rotations
// combined with inversion.
// ---------------------------------------------------------------------------

const unsigned int kCrystalClasses = 7u;

float off_right_angle(glades::rng::Engine& eng)
{
	const float delta = uniform(eng, 8.0f, 30.0f);
	return (uniform(eng, 0.0f, 1.0f) < 0.5f) ? (90.0f - delta) : (90.0f + delta);
}

// Returns false when the angles do not span a cell with comfortable volume.
bool lattice_vectors(const float len[3], const float angDeg[3], Quaternion out[3])
{
	const double ca = std::cos(angDeg[0] * kPi / 180.0);
	const double cb = std::cos(angDeg[1] * kPi / 180.0);
	const double cg = std::cos(angDeg[2] * kPi / 180.0);
	const double sg = std::sin(angDeg[2] * kPi / 180.0);
	const double volume2 = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg;
	if (volume2 < 0.08)
		return false;
	const double cy = (ca - cb * cg) / sg;
	out[0] = Quaternion(0.0f, len[0], 0.0f, 0.0f);
	out[1] = Quaternion(0.0f, static_cast<float>(len[1] * cg), static_cast<float>(len[1] * sg), 0.0f);
	out[2] = Quaternion(0.0f, static_cast<float>(len[2] * cb), static_cast<float>(len[2] * cy),
	                    static_cast<float>(len[2] * std::sqrt(volume2) / sg));
	return true;
}

void random_cell(glades::rng::Engine& eng, unsigned int cls, Quaternion out[3])
{
	for (;;)
	{
		float len[3], ang[3] = { 90.0f, 90.0f, 90.0f };
		// Three clearly different edges, in random order.
		const float l0 = uniform(eng, 0.7f, 0.9f);
		const float l1 = l0 * uniform(eng, 1.15f, 1.4f);
		const float l2 = l1 * uniform(eng, 1.15f, 1.4f);
		const float distinct[3] = { l0, l1, l2 };
		const unsigned int shift = static_cast<unsigned int>(uniform(eng, 0.0f, 2.999f));
		for (unsigned int k = 0u; k < 3u; ++k)
			len[k] = distinct[(k + shift) % 3u];
		// One unique edge for the uniaxial systems.
		const float base = uniform(eng, 0.7f, 1.2f);
		const float unique = base * ((uniform(eng, 0.0f, 1.0f) < 0.5f) ? uniform(eng, 1.2f, 1.7f) : uniform(eng, 0.55f, 0.85f));

		switch (cls)
		{
		case 0u: // triclinic
			ang[0] = off_right_angle(eng);
			ang[1] = off_right_angle(eng);
			ang[2] = off_right_angle(eng);
			if (std::fabs(ang[0] - ang[1]) < 5.0f || std::fabs(ang[1] - ang[2]) < 5.0f || std::fabs(ang[0] - ang[2]) < 5.0f)
				continue;
			break;
		case 1u: // monoclinic
			ang[1] = 90.0f + uniform(eng, 8.0f, 30.0f);
			break;
		case 2u: // orthorhombic
			break;
		case 3u: // tetragonal
			len[0] = len[1] = base;
			len[2] = unique;
			break;
		case 4u: // trigonal, rhombohedral cell
			len[0] = len[1] = len[2] = base;
			ang[0] = ang[1] = ang[2] = off_right_angle(eng);
			break;
		case 5u: // hexagonal
			len[0] = len[1] = base;
			len[2] = unique;
			ang[2] = 120.0f;
			break;
		default: // cubic
			len[0] = len[1] = len[2] = base;
			break;
		}
		if (lattice_vectors(len, ang, out))
			return;
	}
}

std::vector<float> crystal_row(glades::rng::Engine& eng, unsigned int cls, int orientation)
{
	Quaternion v[3];
	random_cell(eng, cls, v);
	const float meanLength = (v[0].norm() + v[1].norm() + v[2].norm()) / 3.0f;
	// orientation 0: near the conventional setting, 1: any rotation, 2: improper.
	const float maxAngle = (orientation == 0) ? static_cast<float>(kPi / 9.0) : static_cast<float>(kPi);
	const Quaternion q = axis_angle(random_axis(eng), uniform(eng, 0.0f, maxAngle));
	const unsigned int first = static_cast<unsigned int>(uniform(eng, 0.0f, 2.999f));
	const bool swap = uniform(eng, 0.0f, 1.0f) < 0.5f;
	std::vector<float> x(24u, 0.0f);
	for (unsigned int k = 0u; k < 3u; ++k)
	{
		unsigned int src = (k + first) % 3u;
		if (swap && k > 0u)
			src = ((3u - k) + first) % 3u;
		Quaternion r = Quaternion::rotateVec(q, v[src]) * (1.0f / meanLength);
		if (orientation == 2)
			r = -r;
		x[8u * k] = 1.0f;
		x[8u * k + 5u] = r.i;
		x[8u * k + 6u] = r.j;
		x[8u * k + 7u] = r.k;
	}
	return x;
}

bool build_crystal(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string&)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 71u + 1u);
	const unsigned int perClassTrain = 120u, perClassTest = 40u;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int cls = 0u; cls < kCrystalClasses; ++cls)
	{
		std::vector<float> y(kCrystalClasses, 0.0f);
		y[cls] = 1.0f;
		for (unsigned int i = 0u; i < perClassTrain; ++i)
		{
			xTrain.push_back(crystal_row(eng, cls, 0));
			yTrain.push_back(y);
		}
	}
	for (int orientation = 0; orientation < 3; ++orientation)
	{
		for (unsigned int cls = 0u; cls < kCrystalClasses; ++cls)
		{
			std::vector<float> y(kCrystalClasses, 0.0f);
			y[cls] = 1.0f;
			for (unsigned int i = 0u; i < perClassTest; ++i)
			{
				xTest.push_back(crystal_row(eng, cls, orientation));
				yTest.push_back(y);
			}
		}
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.symmetry = SYM_O3;
	task.classification = true;
	task.outLayout.push_back(Segment(Segment::CLASS, 0u, kCrystalClasses));
	task.addTestPart("id", kCrystalClasses * perClassTest);
	task.addTestPart("rot", kCrystalClasses * perClassTest);
	task.addTestPart("improper", kCrystalClasses * perClassTest);
	task.split = "by orientation: train and id within 20 deg of the conventional setting; rot: random rotations; "
	             "improper: random rotations combined with inversion";
	hints.readout = QC::READOUT_REAL_PART;
	return true;
}

void arms_crystal(std::vector<Arm>& out)
{
	// The equivariant softmax classifiers collapse to a constant above
	// lr ~ 2e-3 (pilot), so every QNN arm uses 1e-3.
	const unsigned int epochs = 400u;
	const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u).withLr(0.001f).withEpochs(epochs).withStandardizedInputs();
	const Arm wide = dff("", "", 64u, 64u).withSgdm(0.02f).withEpochs(epochs).withStandardizedInputs();
	out.push_back(named(qnn("", "", QC::LAYER_CL3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u).withLr(0.001f).withEpochs(epochs),
	                    "qnn_cl3", "QNN-Cl(3,0) O(3)-equivariant [16, 16]"));
	out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u).withLr(0.001f).withEpochs(epochs),
	                    "qnn_so3", "QNN-SO3-Equiv [16, 16]"));
	out.push_back(named(stdQ, "qnn_std", "QNN-Std [16, 16]"));
	out.push_back(named(Arm(stdQ).withAugment(8u).withEpochs(epochs / 8u), "qnn_std_aug8_eq", "QNN-Std [16, 16] + aug x8 eq"));
	out.push_back(named(wide, "dff_w", "DFF [width=] [64, 64]"));
	out.push_back(named(Arm(wide).withAugment(8u).withEpochs(epochs / 8u), "dff_w_aug8_eq", "DFF [width=] [64, 64] + aug x8 eq"));
	out.push_back(named(Arm(wide).withAugment(8u), "dff_w_aug8", "DFF [width=] [64, 64] + aug x8"));
}

// ---------------------------------------------------------------------------
// Compute studies on a synthetic rotor chain: the product of N random rotors.
//   scale_rotor_chain    CPU vs CUDA wall-clock at growing width
//   wide_rotor_chain     the same widths trained for 200 epochs on CUDA
//   lowrank_teacher      Hamilton low-rank factorization vs full rank
// ---------------------------------------------------------------------------

bool build_rotor_chain(unsigned int rotors, unsigned int nTrain, TaskData& task, TaskModelHints& hints, uint64_t seed)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 73u + rotors);
	const unsigned int nTest = 256u;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain + nTest; ++i)
	{
		std::vector<float> x, y;
		Quaternion total = Quaternion::one();
		for (unsigned int k = 0u; k < rotors; ++k)
		{
			const Quaternion r = axis_angle(random_axis(eng), uniform(eng, 0.0f, static_cast<float>(kPi / 6.0)));
			total = total * r;
			x.push_back(r.r);
			x.push_back(r.i);
			x.push_back(r.j);
			x.push_back(r.k);
		}
		if (total.r < 0.0f)
			total = -total;
		y.push_back(total.r);
		y.push_back(total.i);
		y.push_back(total.j);
		y.push_back(total.k);
		if (i < nTrain)
		{
			xTrain.push_back(x);
			yTrain.push_back(y);
		}
		else
		{
			xTest.push_back(x);
			yTest.push_back(y);
		}
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.symmetry = SYM_SO3;
	task.outLayout.push_back(Segment(Segment::ROTQUAT4, 0u, 1u));
	task.split = "random rotors (angle <= 30 deg), independent train and test draws";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

bool build_scale_chain(TaskData& t, TaskModelHints& h, uint64_t s, const std::string&, std::string&) { return build_rotor_chain(16u, 1024u, t, h, s); }

void arms_scale_chain(std::vector<Arm>& out)
{
	static const unsigned int widths[3] = { 32u, 128u, 512u };
	static const char* ids[3][4] = {
		{ "qnn_std_w32_cpu", "qnn_std_w32_cuda", "qnn_so3_w32_cpu", "qnn_so3_w32_cuda" },
		{ "qnn_std_w128_cpu", "qnn_std_w128_cuda", "qnn_so3_w128_cpu", "qnn_so3_w128_cuda" },
		{ "qnn_std_w512_cpu", "qnn_std_w512_cuda", "qnn_so3_w512_cpu", "qnn_so3_w512_cuda" } };
	static const char* labels[3][4] = {
		{ "QNN-Std [32, 32] CPU", "QNN-Std [32, 32] CUDA", "QNN-SO3-Equiv [32, 32] CPU", "QNN-SO3-Equiv [32, 32] CUDA" },
		{ "QNN-Std [128, 128] CPU", "QNN-Std [128, 128] CUDA", "QNN-SO3-Equiv [128, 128] CPU", "QNN-SO3-Equiv [128, 128] CUDA" },
		{ "QNN-Std [512, 512] CPU", "QNN-Std [512, 512] CUDA", "QNN-SO3-Equiv [512, 512] CPU", "QNN-SO3-Equiv [512, 512] CUDA" } };
	for (unsigned int w = 0u; w < 3u; ++w)
	{
		// Identical recipe on both devices: batch 256, 4 epochs, lr scaled down with width.
		const float lr = 0.004f / std::sqrt(static_cast<float>(widths[w]) / 32.0f);
		const Arm stdQ = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, widths[w], widths[w]).withLr(lr).withEpochs(4u).withBatch(256);
		const Arm so3 = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, widths[w], widths[w]).withLr(lr).withEpochs(4u).withBatch(256);
		out.push_back(named(stdQ, ids[w][0], labels[w][0]));
		out.push_back(named(Arm(stdQ).withCuda(), ids[w][1], labels[w][1]));
		out.push_back(named(so3, ids[w][2], labels[w][2]));
		out.push_back(named(Arm(so3).withCuda(), ids[w][3], labels[w][3]));
	}
}

// The throughput recipe stops after 16 optimizer steps. These arms run the
// device path for 200 epochs at the same widths and learning rates, to show
// what the wide networks reach when they are trained.
void arms_wide_chain(std::vector<Arm>& out)
{
	static const unsigned int widths[3] = { 32u, 128u, 512u };
	static const char* ids[3][2] = {
		{ "qnn_std_w32_cuda", "qnn_so3_w32_cuda" },
		{ "qnn_std_w128_cuda", "qnn_so3_w128_cuda" },
		{ "qnn_std_w512_cuda", "qnn_so3_w512_cuda" } };
	static const char* labels[3][2] = {
		{ "QNN-Std [32, 32] CUDA", "QNN-SO3-Equiv [32, 32] CUDA" },
		{ "QNN-Std [128, 128] CUDA", "QNN-SO3-Equiv [128, 128] CUDA" },
		{ "QNN-Std [512, 512] CUDA", "QNN-SO3-Equiv [512, 512] CUDA" } };
	for (unsigned int w = 0u; w < 3u; ++w)
	{
		const float lr = 0.004f / std::sqrt(static_cast<float>(widths[w]) / 32.0f);
		out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, widths[w], widths[w]).withLr(lr).withEpochs(200u).withBatch(256).withCuda(),
		                    ids[w][0], labels[w][0]));
		out.push_back(named(qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, widths[w], widths[w]).withLr(lr).withEpochs(200u).withBatch(256).withCuda(),
		                    ids[w][1], labels[w][1]));
	}
}

// ---------------------------------------------------------------------------
// Hamilton low-rank factorization: teacher-student compression study
//
// The teacher is a standard quaternion network 4 -> 32 -> 32 -> 1 (split tanh)
// whose hidden transition has Hamilton rank 4 (W = U (x) V). Students share
// the widths and differ in the factorization rank, so the study measures what
// a rank budget costs when the target is exactly representable at rank 4.
// ---------------------------------------------------------------------------

const unsigned int kTeacherIn = 4u, kTeacherWidth = 32u, kTeacherRank = 4u;

void random_weights(glades::rng::Engine& eng, std::vector<Quaternion>& w, size_t count, float limit)
{
	w.resize(count);
	for (size_t i = 0u; i < count; ++i)
		w[i] = Quaternion(uniform(eng, -limit, limit), uniform(eng, -limit, limit),
		                  uniform(eng, -limit, limit), uniform(eng, -limit, limit));
}

// out[m] = sum_n W[m][n] (x) in[n], optionally followed by split tanh.
void teacher_layer(const std::vector<Quaternion>& w, const std::vector<Quaternion>& in, unsigned int outCount,
                   bool squash, std::vector<Quaternion>& out)
{
	out.assign(outCount, Quaternion::zero());
	for (unsigned int m = 0u; m < outCount; ++m)
	{
		for (size_t n = 0u; n < in.size(); ++n)
			out[m] += Quaternion::mul(w[m * in.size() + n], in[n]);
		if (squash)
			out[m] = Quaternion(std::tanh(out[m].r), std::tanh(out[m].i), std::tanh(out[m].j), std::tanh(out[m].k));
	}
}

bool build_lowrank_teacher(TaskData& task, TaskModelHints& hints, uint64_t seed, const std::string&, std::string&)
{
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed * 79u + 1u);
	std::vector<Quaternion> w1, v2, u2, w3;
	random_weights(eng, w1, kTeacherWidth * kTeacherIn, 0.6f);
	random_weights(eng, v2, kTeacherRank * kTeacherWidth, 0.3f);
	random_weights(eng, u2, kTeacherWidth * kTeacherRank, 0.6f);
	random_weights(eng, w3, kTeacherWidth, 0.3f);

	const unsigned int nTrain = 2048u, nTest = 512u;
	Rows xTrain, yTrain, xTest, yTest;
	for (unsigned int i = 0u; i < nTrain + nTest; ++i)
	{
		std::vector<Quaternion> in(kTeacherIn), h1, mid, h2, out;
		std::vector<float> x, y;
		for (unsigned int n = 0u; n < kTeacherIn; ++n)
		{
			in[n] = Quaternion(uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f), uniform(eng, -1.0f, 1.0f));
			x.push_back(in[n].r);
			x.push_back(in[n].i);
			x.push_back(in[n].j);
			x.push_back(in[n].k);
		}
		teacher_layer(w1, in, kTeacherWidth, true, h1);
		teacher_layer(v2, h1, kTeacherRank, false, mid);
		teacher_layer(u2, mid, kTeacherWidth, true, h2);
		teacher_layer(w3, h2, 1u, false, out);
		y.push_back(out[0].r);
		y.push_back(out[0].i);
		y.push_back(out[0].j);
		y.push_back(out[0].k);
		if (i < nTrain)
		{
			xTrain.push_back(x);
			yTrain.push_back(y);
		}
		else
		{
			xTest.push_back(x);
			yTest.push_back(y);
		}
	}
	set_rows(task, xTrain, yTrain, xTest, yTest);
	task.outLayout.push_back(Segment(Segment::SCALAR, 0u, 4u));
	task.split = "independent uniform draws; targets from a fixed-seed teacher with a rank-4 hidden transition";
	hints.readout = QC::READOUT_SPLIT_COMPONENTS;
	return true;
}

void arms_lowrank_teacher(std::vector<Arm>& out)
{
	const Arm full = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, kTeacherWidth, kTeacherWidth).withLr(0.003f).withEpochs(120u);
	out.push_back(named(full, "qnn_std_full", "QNN-Std [32, 32] full rank"));
	out.push_back(named(Arm(full).withLowRank(16u), "qnn_std_r16", "QNN-Std [32, 32] rank 16"));
	out.push_back(named(Arm(full).withLowRank(8u), "qnn_std_r8", "QNN-Std [32, 32] rank 8"));
	out.push_back(named(Arm(full).withLowRank(4u), "qnn_std_r4", "QNN-Std [32, 32] rank 4 (teacher rank)"));
	out.push_back(named(Arm(full).withLowRank(2u), "qnn_std_r2", "QNN-Std [32, 32] rank 2"));
	// Full-rank networks of smaller width: [19, 19] has 1,980 parameters against
	// 1,924 for the rank-4 student, [12, 12] about half of that.
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 19u, 19u).withLr(0.003f).withEpochs(120u),
	                    "qnn_std_narrow19", "QNN-Std [19, 19] full rank (parameters of rank 4)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 12u, 12u).withLr(0.003f).withEpochs(120u),
	                    "qnn_std_narrow", "QNN-Std [12, 12] full rank (half the parameters of rank 4)"));
}

} // namespace

void register_synthetic_tasks(std::vector<TaskSpec>& out)
{
	const TaskSpec specs[] = {
		{ "se3_line_transform", "tier4", "SE(3) transform of a Plucker line", build_se3_line, arms_se3, NULL, "ood_rmse", true },
		{ "se3_pose_compose", "tier4", "SE(3) pose composition", build_se3_compose, arms_se3, NULL, "ood_rmse", true },
		{ "franka_fk", "tier4", "Franka Panda forward kinematics (product of exponentials)", build_franka_fk, arms_franka_fk, extra_franka_fk, "ood_trans_err_mm", true },
		{ "franka_diff_ik", "tier4", "Franka Panda resolved-rate inverse kinematics", build_franka_ik, arms_franka_ik, NULL, "ood_rmse", true },
		{ "nbody_rollout", "tier4", "Three-body dynamics: one step and 40-step rollout", build_nbody, arms_nbody, extra_nbody, "ood_rmse", true },
		{ "crystal_system", "tier4", "Crystal system from lattice vectors (7 classes)", build_crystal, arms_crystal, NULL, "improper_acc_pct", false },
		{ "scale_rotor_chain", "scaling", "CPU vs CUDA at growing width (16-rotor chain)", build_scale_chain, arms_scale_chain, NULL, "rot_angle_deg", true },
		{ "wide_rotor_chain", "scaling", "Wide networks on the CUDA path, 200 epochs (16-rotor chain)", build_scale_chain, arms_wide_chain, NULL, "rot_angle_deg", true },
		{ "lowrank_teacher", "scaling", "Hamilton low-rank factorization (rank-4 teacher)", build_lowrank_teacher, arms_lowrank_teacher, NULL, "rmse", true }
	};
	for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i)
		out.push_back(specs[i]);
}

} // namespace qeval
