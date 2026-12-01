// Shared types and helpers for the QNN evaluation-program benchmark worker.
//
// A task is a NumberInput (rows of input quaternions + real targets) plus a
// description of how its inputs and outputs transform under the task's
// symmetry group. That description drives rotation augmentation, the
// equivariance-error probe and the layout-aware metrics, so individual tasks
// only build data.
#ifndef BENCH_QNN_EVAL_COMMON_H
#define BENCH_QNN_EVAL_COMMON_H

#include "Backend/Machine Learning/DataObjects/NumberInput.h"
#include "Backend/Machine Learning/GMath/quaternion.h"
#include "Backend/Machine Learning/Networks/network.h"
#include "Backend/Machine Learning/Networks/qnn_ops.h"
#include "Backend/Machine Learning/rng.h"

#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace qeval {

using glades::Quaternion;

// How the input quaternions of a task transform.
enum Symmetry
{
	SYM_NONE = 0,
	SYM_SO3 = 1, // every input quaternion (s, v): v rotates, s is invariant
	SYM_SE3 = 2, // dual-quaternion pairs under the adjoint action
	SYM_O3 = 3   // Cl(3,0) pairs: rotor conjugation, parity negates the odd part
};

// A run of real outputs with one transformation law.
struct Segment
{
	enum Kind
	{
		SCALAR,       // invariant
		PSEUDOSCALAR, // invariant under rotations, sign flip under parity
		VEC3,         // polar vector triples
		AXIAL3,       // axial vector triples (no sign flip under parity)
		QUAT4,        // (s, v) quaternions: conjugation
		ROTQUAT4,     // unit rotation quaternions: conjugation, scored by geodesic angle
		PAIR8,        // paired nodes transforming like the task inputs
		CLASS         // one-hot class block (one item, `count` classes)
	};
	Kind kind;
	unsigned int offset;
	unsigned int count;

	Segment(Kind k, unsigned int off, unsigned int n) : kind(k), offset(off), count(n) {}
};

struct GroupElement
{
	Quaternion u;  // unit rotor
	Quaternion t;  // pure translation (SYM_SE3)
	bool improper; // SYM_O3 only

	GroupElement() : u(Quaternion::one()), t(Quaternion::zero()), improper(false) {}
};

struct TaskData
{
	glades::NumberInput di;
	unsigned int realIn;
	unsigned int realOut;
	Symmetry symmetry;
	std::vector<Segment> outLayout;
	bool classification;
	// Structural hints for token-mode arms.
	unsigned int tokenCount;
	unsigned int speciesCount;
	// Physical units of one normalized unit of scalar / vector output.
	double scalarUnit;
	double vecUnit;
	std::string scalarUnitName;
	std::string vecUnitName;
	// Human-readable definition of the train/test split.
	std::string split;
	// Consecutive blocks of the test matrix that are scored separately
	// (for example "id" and "ood"); empty = one unnamed block.
	std::vector<std::string> testPartNames;
	std::vector<unsigned int> testPartSizes;
	// Optional per-output reporting: "<name>_mae" in the given unit.
	std::vector<std::string> outputNames;
	std::vector<double> outputUnits;
	// >= 0: this output is a signed label; "sign_acc_pct" scores its sign.
	int signOutput;
	// Task-specific constants for the task's own metric hook.
	std::vector<double> aux;
	// Channel permutation id applied to 4-float quaternion blocks (0 = identity).
	unsigned int channelPerm;

	TaskData()
	    : realIn(0u), realOut(0u), symmetry(SYM_NONE), classification(false),
	      tokenCount(0u), speciesCount(0u), scalarUnit(1.0), vecUnit(1.0), signOutput(-1),
	      channelPerm(0u)
	{
	}

	void addTestPart(const std::string& name, unsigned int rows)
	{
		testPartNames.push_back(name);
		testPartSizes.push_back(rows);
	}
};

typedef std::map<std::string, double> Metrics;
typedef std::vector< std::vector<float> > Rows;

// ---------------------------------------------------------------------------
// Data plumbing
// ---------------------------------------------------------------------------

inline void fill_matrix(shmea::GMatrix& m, const Rows& rows)
{
	const unsigned int cols = rows.empty() ? 0u : static_cast<unsigned int>(rows[0].size());
	m = shmea::GMatrix(rows.size(), shmea::GVector<float>(cols, 0.0f));
	for (size_t r = 0u; r < rows.size(); ++r)
	{
		for (unsigned int c = 0u; c < cols; ++c)
			m[r][c] = rows[r][c];
	}
}

inline void set_rows(TaskData& task, const Rows& xTrain, const Rows& yTrain,
                     const Rows& xTest, const Rows& yTest)
{
	fill_matrix(task.di.trainMatrix, xTrain);
	fill_matrix(task.di.trainExpectedMatrix, yTrain);
	fill_matrix(task.di.testMatrix, xTest);
	fill_matrix(task.di.testExpectedMatrix, yTest);
	task.di.loaded = true;
	task.realIn = static_cast<unsigned int>(xTrain[0].size());
	task.realOut = static_cast<unsigned int>(yTrain[0].size());
}

inline void get_row(const glades::NumberInput& di, bool train, unsigned int r,
                    std::vector<float>& x, std::vector<float>& y)
{
	const float* xp = NULL;
	const float* yp = NULL;
	unsigned int xn = 0u;
	unsigned int yn = 0u;
	if (train)
	{
		di.getTrainRowView(r, xp, xn);
		di.getTrainExpectedRowView(r, yp, yn);
	}
	else
	{
		di.getTestRowView(r, xp, xn);
		di.getTestExpectedRowView(r, yp, yn);
	}
	x.assign(xp, xp + xn);
	y.assign(yp, yp + yn);
}

inline void get_rows(const glades::NumberInput& di, bool train, Rows& xs, Rows& ys)
{
	const unsigned int n = train ? di.getTrainSize() : di.getTestSize();
	xs.resize(n);
	ys.resize(n);
	for (unsigned int r = 0u; r < n; ++r)
		get_row(di, train, r, xs[r], ys[r]);
}

// ---------------------------------------------------------------------------
// Group actions
// ---------------------------------------------------------------------------

inline Quaternion random_unit(glades::rng::Engine& eng)
{
	return Quaternion(glades::rng::standard_normal(eng), glades::rng::standard_normal(eng),
	                  glades::rng::standard_normal(eng), glades::rng::standard_normal(eng)).normalized();
}

inline GroupElement random_element(glades::rng::Engine& eng, Symmetry sym, bool improper)
{
	GroupElement g;
	g.u = random_unit(eng);
	if (sym == SYM_SE3)
	{
		g.t = Quaternion(0.0f, glades::rng::uniform_float(eng, -1.0f, 1.0f),
		                 glades::rng::uniform_float(eng, -1.0f, 1.0f),
		                 glades::rng::uniform_float(eng, -1.0f, 1.0f));
	}
	g.improper = improper && (sym == SYM_O3);
	return g;
}

inline void act_pairs(float* v, unsigned int reals, Symmetry sym, const GroupElement& g)
{
	for (unsigned int k = 0u; k + 7u < reals; k += 8u)
	{
		const Quaternion q1(v[k], v[k + 1u], v[k + 2u], v[k + 3u]);
		const Quaternion q2(v[k + 4u], v[k + 5u], v[k + 6u], v[k + 7u]);
		Quaternion o1, o2;
		if (sym == SYM_SE3)
			glades::qnn_ops::dualAdjoint(g.u, g.t, q1, q2, o1, o2);
		else
			glades::qnn_ops::cl3Action(g.u, g.improper, q1, q2, o1, o2);
		v[k] = o1.r;
		v[k + 1u] = o1.i;
		v[k + 2u] = o1.j;
		v[k + 3u] = o1.k;
		v[k + 4u] = o2.r;
		v[k + 5u] = o2.i;
		v[k + 6u] = o2.j;
		v[k + 7u] = o2.k;
	}
}

// Rotates the vector lanes of (s, v) quaternions; scalar lanes are untouched,
// so integer species ids stay exact.
inline void act_quats(float* v, unsigned int reals, const GroupElement& g)
{
	for (unsigned int k = 0u; k + 3u < reals; k += 4u)
	{
		const Quaternion r = Quaternion::rotateVec(g.u, Quaternion(0.0f, v[k + 1u], v[k + 2u], v[k + 3u]));
		v[k + 1u] = r.i;
		v[k + 2u] = r.j;
		v[k + 3u] = r.k;
	}
}

inline void act_on_input(const TaskData& task, std::vector<float>& x, const GroupElement& g)
{
	if (task.symmetry == SYM_SO3)
		act_quats(&x[0], static_cast<unsigned int>(x.size()), g);
	else if (task.symmetry == SYM_SE3 || task.symmetry == SYM_O3)
		act_pairs(&x[0], static_cast<unsigned int>(x.size()), task.symmetry, g);
}

inline void act_on_output(const TaskData& task, std::vector<float>& y, const GroupElement& g)
{
	for (size_t s = 0u; s < task.outLayout.size(); ++s)
	{
		const Segment& seg = task.outLayout[s];
		float* p = &y[seg.offset];
		switch (seg.kind)
		{
		case Segment::PSEUDOSCALAR:
			if (g.improper)
			{
				for (unsigned int i = 0u; i < seg.count; ++i)
					p[i] = -p[i];
			}
			break;
		case Segment::VEC3:
		case Segment::AXIAL3:
			for (unsigned int i = 0u; i < seg.count; ++i)
			{
				Quaternion r = Quaternion::rotateVec(g.u, Quaternion(0.0f, p[3u * i], p[3u * i + 1u], p[3u * i + 2u]));
				if (g.improper && seg.kind == Segment::VEC3)
					r = -r;
				p[3u * i] = r.i;
				p[3u * i + 1u] = r.j;
				p[3u * i + 2u] = r.k;
			}
			break;
		case Segment::QUAT4:
		case Segment::ROTQUAT4:
			act_quats(p, seg.count * 4u, g);
			break;
		case Segment::PAIR8:
			act_pairs(p, seg.count * 8u, task.symmetry, g);
			break;
		case Segment::SCALAR:
		case Segment::CLASS:
			break;
		}
	}
}

// Appends (copies - 1) randomly transformed copies of every training row. Only
// proper rotations (and translations for SYM_SE3) are used: this is the
// rotation-augmentation arm, not a parity augmentation.
inline void augment_train(TaskData& task, unsigned int copies, uint64_t seed)
{
	if (copies <= 1u || task.symmetry == SYM_NONE)
		return;
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	Rows xs, ys, xt, yt;
	get_rows(task.di, true, xs, ys);
	get_rows(task.di, false, xt, yt);
	const size_t n = xs.size();
	for (unsigned int c = 1u; c < copies; ++c)
	{
		for (size_t r = 0u; r < n; ++r)
		{
			std::vector<float> x = xs[r];
			std::vector<float> y = ys[r];
			const GroupElement g = random_element(eng, task.symmetry, false);
			act_on_input(task, x, g);
			act_on_output(task, y, g);
			xs.push_back(x);
			ys.push_back(y);
		}
	}
	set_rows(task, xs, ys, xt, yt);
}

// ---------------------------------------------------------------------------
// Per-feature input standardization for the non-equivariant baselines
//
// A real-valued MLP is normally fed z-scored features; isotropic scaling is
// all an equivariant network may use. The scaler is fitted on the training
// rows (after augmentation) and applied to every row the baseline sees.
// ---------------------------------------------------------------------------

struct InputScaler
{
	std::vector<float> mean;
	std::vector<float> invStd;

	bool active() const { return !mean.empty(); }

	void apply(std::vector<float>& x) const
	{
		for (size_t c = 0u; c < mean.size() && c < x.size(); ++c)
			x[c] = (x[c] - mean[c]) * invStd[c];
	}
};

// `keepScalarLanes` leaves every fourth feature untouched (integer species
// ids consumed by the QNN species embedding).
inline InputScaler fit_scaler(const TaskData& task, bool keepScalarLanes)
{
	Rows xs, ys;
	get_rows(task.di, true, xs, ys);
	InputScaler scaler;
	scaler.mean.assign(task.realIn, 0.0f);
	scaler.invStd.assign(task.realIn, 1.0f);
	for (unsigned int c = 0u; c < task.realIn; ++c)
	{
		if (keepScalarLanes && (c % 4u) == 0u)
			continue;
		double mean = 0.0;
		for (size_t r = 0u; r < xs.size(); ++r)
			mean += static_cast<double>(xs[r][c]) / static_cast<double>(xs.size());
		double var = 0.0;
		for (size_t r = 0u; r < xs.size(); ++r)
			var += (xs[r][c] - mean) * (xs[r][c] - mean) / static_cast<double>(xs.size());
		scaler.mean[c] = static_cast<float>(mean);
		// Constant features (padding, fixed tags) are only centred.
		scaler.invStd[c] = (var > 1e-12) ? static_cast<float>(1.0 / std::sqrt(var)) : 1.0f;
	}
	return scaler;
}

// Rewrites the task's train and test inputs in place.
inline void apply_scaler(TaskData& task, const InputScaler& scaler)
{
	Rows xs, ys, xt, yt;
	get_rows(task.di, true, xs, ys);
	get_rows(task.di, false, xt, yt);
	for (size_t r = 0u; r < xs.size(); ++r)
		scaler.apply(xs[r]);
	for (size_t r = 0u; r < xt.size(); ++r)
		scaler.apply(xt[r]);
	set_rows(task, xs, ys, xt, yt);
}

// ---------------------------------------------------------------------------
// Prediction and metrics
// ---------------------------------------------------------------------------

inline bool predict_row(glades::NNetwork& net, const std::vector<float>& x,
                        unsigned int realOut, std::vector<float>& out)
{
	glades::NumberInput single;
	single.testMatrix = shmea::GMatrix(1, shmea::GVector<float>(x.size(), 0.0f));
	single.testExpectedMatrix = shmea::GMatrix(1, shmea::GVector<float>(realOut, 0.0f));
	for (size_t c = 0u; c < x.size(); ++c)
		single.testMatrix[0][c] = x[c];
	single.trainMatrix = single.testMatrix;
	single.trainExpectedMatrix = single.testExpectedMatrix;
	single.loaded = true;
	if (!net.test(&single).ok())
		return false;
	shmea::GList res = net.getResults();
	if (res.size() != realOut * 2u)
		return false;
	out.assign(realOut, 0.0f);
	for (unsigned int k = 0u; k < realOut; ++k)
	{
		out[k] = res.getFloat(k * 2u + 1u);
		if (!std::isfinite(out[k]))
			return false;
	}
	return true;
}

inline double rad_to_deg(double r)
{
	return r * (180.0 / 3.14159265358979323846);
}

struct MetricAccum
{
	double sse, sst, count;        // all regression outputs
	double scalarAbs, scalarSq, scalarN;
	double vecAbs, vecSq, vecN;    // per vector component
	double angleSum, angleN;       // per vector
	double rotSum, rotN;           // per rotation quaternion
	double correct, ce, clsN;

	MetricAccum()
	    : sse(0.0), sst(0.0), count(0.0), scalarAbs(0.0), scalarSq(0.0), scalarN(0.0),
	      vecAbs(0.0), vecSq(0.0), vecN(0.0), angleSum(0.0), angleN(0.0),
	      rotSum(0.0), rotN(0.0), correct(0.0), ce(0.0), clsN(0.0)
	{
	}
};

inline void accumulate_scalar(MetricAccum& acc, float p, float y)
{
	const double d = static_cast<double>(p) - static_cast<double>(y);
	acc.scalarAbs += std::fabs(d);
	acc.scalarSq += d * d;
	acc.scalarN += 1.0;
}

inline void accumulate_vector(MetricAccum& acc, const float* p, const float* y)
{
	double dot = 0.0, np = 0.0, ny = 0.0;
	for (unsigned int c = 0u; c < 3u; ++c)
	{
		const double d = static_cast<double>(p[c]) - static_cast<double>(y[c]);
		acc.vecAbs += std::fabs(d);
		acc.vecSq += d * d;
		acc.vecN += 1.0;
		dot += static_cast<double>(p[c]) * y[c];
		np += static_cast<double>(p[c]) * p[c];
		ny += static_cast<double>(y[c]) * y[c];
	}
	if (np > 1e-12 && ny > 1e-12)
	{
		double cosA = dot / std::sqrt(np * ny);
		cosA = (cosA > 1.0) ? 1.0 : ((cosA < -1.0) ? -1.0 : cosA);
		acc.angleSum += rad_to_deg(std::acos(cosA));
		acc.angleN += 1.0;
	}
}

inline unsigned int segment_width(Segment::Kind kind)
{
	switch (kind)
	{
	case Segment::VEC3:
	case Segment::AXIAL3:
		return 3u;
	case Segment::QUAT4:
	case Segment::ROTQUAT4:
		return 4u;
	case Segment::PAIR8:
		return 8u;
	default:
		return 1u;
	}
}

inline void accumulate_row(const TaskData& task, const std::vector<double>& meanY,
                           const std::vector<float>& pred, const std::vector<float>& y,
                           MetricAccum& acc)
{
	for (size_t s = 0u; s < task.outLayout.size(); ++s)
	{
		const Segment& seg = task.outLayout[s];
		const float* p = &pred[seg.offset];
		const float* t = &y[seg.offset];
		if (seg.kind == Segment::CLASS)
		{
			unsigned int argP = 0u, argT = 0u;
			for (unsigned int c = 1u; c < seg.count; ++c)
			{
				if (p[c] > p[argP]) argP = c;
				if (t[c] > t[argT]) argT = c;
			}
			acc.correct += (argP == argT) ? 1.0 : 0.0;
			acc.ce += -std::log((p[argT] > 1e-7f) ? static_cast<double>(p[argT]) : 1e-7);
			acc.clsN += 1.0;
			continue;
		}

		const unsigned int width = segment_width(seg.kind);
		for (unsigned int i = 0u; i < seg.count * width; ++i)
		{
			const double d = static_cast<double>(p[i]) - static_cast<double>(t[i]);
			const double dy = static_cast<double>(t[i]) - meanY[seg.offset + i];
			acc.sse += d * d;
			acc.sst += dy * dy;
			acc.count += 1.0;
		}

		for (unsigned int i = 0u; i < seg.count; ++i)
		{
			const float* pi = p + (i * width);
			const float* ti = t + (i * width);
			if (seg.kind == Segment::SCALAR || seg.kind == Segment::PSEUDOSCALAR)
			{
				accumulate_scalar(acc, pi[0], ti[0]);
			}
			else if (seg.kind == Segment::VEC3 || seg.kind == Segment::AXIAL3)
			{
				accumulate_vector(acc, pi, ti);
			}
			else if (seg.kind == Segment::QUAT4)
			{
				accumulate_scalar(acc, pi[0], ti[0]);
				accumulate_vector(acc, pi + 1, ti + 1);
			}
			else if (seg.kind == Segment::PAIR8)
			{
				// Scalar and vector parts of both quaternions of the pair.
				for (unsigned int part = 0u; part < 2u; ++part)
				{
					accumulate_scalar(acc, pi[4u * part], ti[4u * part]);
					accumulate_vector(acc, pi + (4u * part) + 1u, ti + (4u * part) + 1u);
				}
			}
			else if (seg.kind == Segment::ROTQUAT4)
			{
				// Geodesic angle between rotations; q and -q are the same rotation.
				double dot = 0.0, np = 0.0, nt = 0.0;
				for (unsigned int c = 0u; c < 4u; ++c)
				{
					dot += static_cast<double>(pi[c]) * ti[c];
					np += static_cast<double>(pi[c]) * pi[c];
					nt += static_cast<double>(ti[c]) * ti[c];
				}
				if (np > 1e-12 && nt > 1e-12)
				{
					double c = std::fabs(dot) / std::sqrt(np * nt);
					c = (c > 1.0) ? 1.0 : c;
					acc.rotSum += rad_to_deg(2.0 * std::acos(c));
					acc.rotN += 1.0;
				}
			}
		}
	}
}

inline void finish_metrics(const TaskData& task, const MetricAccum& acc, const std::string& prefix, Metrics& out)
{
	if (acc.count > 0.0)
	{
		out[prefix + "rmse"] = std::sqrt(acc.sse / acc.count);
		out[prefix + "r2"] = (acc.sst > 1e-12) ? (1.0 - (acc.sse / acc.sst)) : 0.0;
	}
	if (acc.scalarN > 0.0)
	{
		out[prefix + "scalar_mae"] = task.scalarUnit * acc.scalarAbs / acc.scalarN;
		out[prefix + "scalar_rmse"] = task.scalarUnit * std::sqrt(acc.scalarSq / acc.scalarN);
	}
	if (acc.vecN > 0.0)
	{
		out[prefix + "vec_mae"] = task.vecUnit * acc.vecAbs / acc.vecN;
		out[prefix + "vec_rmse"] = task.vecUnit * std::sqrt(acc.vecSq / acc.vecN);
	}
	if (acc.angleN > 0.0)
		out[prefix + "vec_angle_deg"] = acc.angleSum / acc.angleN;
	if (acc.rotN > 0.0)
		out[prefix + "rot_angle_deg"] = acc.rotSum / acc.rotN;
	if (acc.clsN > 0.0)
	{
		out[prefix + "acc_pct"] = 100.0 * acc.correct / acc.clsN;
		out[prefix + "ce"] = acc.ce / acc.clsN;
	}
}

// Layout-aware metrics for rows [begin, end). R^2 uses that block's own
// per-output target mean.
inline void block_metrics(const TaskData& task, const Rows& ys, const Rows& preds,
                          size_t begin, size_t end, const std::string& prefix, Metrics& out)
{
	if (end <= begin)
		return;
	const double n = static_cast<double>(end - begin);
	std::vector<double> meanY(task.realOut, 0.0);
	for (size_t r = begin; r < end; ++r)
	{
		for (unsigned int k = 0u; k < task.realOut; ++k)
			meanY[k] += static_cast<double>(ys[r][k]) / n;
	}
	MetricAccum acc;
	for (size_t r = begin; r < end; ++r)
		accumulate_row(task, meanY, preds[r], ys[r], acc);
	finish_metrics(task, acc, prefix, out);

	for (size_t k = 0u; k < task.outputNames.size() && k < task.realOut; ++k)
	{
		double absErr = 0.0;
		for (size_t r = begin; r < end; ++r)
			absErr += std::fabs(static_cast<double>(preds[r][k]) - static_cast<double>(ys[r][k]));
		out[prefix + task.outputNames[k] + "_mae"] = task.outputUnits[k] * absErr / n;
	}
	if (task.signOutput >= 0)
	{
		double agree = 0.0;
		for (size_t r = begin; r < end; ++r)
			agree += ((preds[r][task.signOutput] > 0.0f) == (ys[r][task.signOutput] > 0.0f)) ? 1.0 : 0.0;
		out[prefix + "sign_acc_pct"] = 100.0 * agree / n;
	}
}

// Metrics on the train split, or on the test split and each of its named parts.
inline bool evaluate_split(glades::NNetwork& net, const TaskData& task, bool train,
                           const std::string& prefix, Metrics& out)
{
	Rows xs, ys;
	get_rows(task.di, train, xs, ys);
	if (xs.empty())
		return false;
	Rows preds(xs.size());
	for (size_t r = 0u; r < xs.size(); ++r)
	{
		if (!predict_row(net, xs[r], task.realOut, preds[r]))
			return false;
	}
	block_metrics(task, ys, preds, 0u, xs.size(), prefix, out);
	if (!train)
	{
		size_t begin = 0u;
		for (size_t p = 0u; p < task.testPartNames.size(); ++p)
		{
			block_metrics(task, ys, preds, begin, begin + task.testPartSizes[p],
			              prefix + task.testPartNames[p] + "_", out);
			begin += task.testPartSizes[p];
		}
	}
	return true;
}

// max over sampled test rows and random group elements of |f(g x) - g f(x)|.
// `task` holds the raw (unscaled) rows; `scaler` is the input preprocessing
// of the arm, applied after the group action. Returns a negative value when
// a prediction fails.
inline double symmetry_error(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler,
                             bool improper, uint64_t seed)
{
	if (task.symmetry == SYM_NONE)
		return 0.0;
	glades::rng::Engine eng;
	glades::rng::seed_engine(eng, seed);
	const unsigned int n = task.di.getTestSize();
	const unsigned int trials = (n < 24u) ? n : 24u;
	double maxErr = 0.0;
	std::vector<float> x, y, fx, gx, fgx;
	for (unsigned int i = 0u; i < trials; ++i)
	{
		get_row(task.di, false, (i * 7919u) % n, x, y);
		const GroupElement g = random_element(eng, task.symmetry, improper);
		gx = x;
		act_on_input(task, gx, g);
		scaler.apply(x);
		scaler.apply(gx);
		if (!predict_row(net, x, task.realOut, fx) || !predict_row(net, gx, task.realOut, fgx))
			return -1.0;
		act_on_output(task, fx, g);
		for (unsigned int k = 0u; k < task.realOut; ++k)
		{
			const double d = std::fabs(static_cast<double>(fgx[k]) - static_cast<double>(fx[k]));
			if (d > maxErr)
				maxErr = d;
		}
	}
	return maxErr;
}

// ---------------------------------------------------------------------------
// Statistics across seeds
// ---------------------------------------------------------------------------

struct Summary
{
	double mean;
	double std;
	double ci95; // half-width of the two-sided 95% Student-t interval
	unsigned int n;
};

inline double student_t_975(unsigned int dof)
{
	static const double table[30] = {
		12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
		2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
		2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042 };
	if (dof == 0u)
		return 0.0;
	return (dof <= 30u) ? table[dof - 1u] : 1.960;
}

inline Summary summarize(const std::vector<double>& v)
{
	Summary s;
	s.mean = 0.0;
	s.std = 0.0;
	s.ci95 = 0.0;
	s.n = static_cast<unsigned int>(v.size());
	if (v.empty())
		return s;
	for (size_t i = 0u; i < v.size(); ++i)
		s.mean += v[i];
	s.mean /= static_cast<double>(v.size());
	if (v.size() > 1u)
	{
		double acc = 0.0;
		for (size_t i = 0u; i < v.size(); ++i)
			acc += (v[i] - s.mean) * (v[i] - s.mean);
		s.std = std::sqrt(acc / static_cast<double>(v.size() - 1u));
		s.ci95 = student_t_975(s.n - 1u) * s.std / std::sqrt(static_cast<double>(s.n));
	}
	return s;
}

} // namespace qeval

#endif
