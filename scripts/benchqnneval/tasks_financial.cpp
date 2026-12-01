// Financial time-series benchmark tasks (F1..F7) on local 1m/5m ardiem datasets.
// Prepared by scripts/benchqnneval/prep_financial.py into artifacts/qnn-datasets/financial/.
//
// Each seed index s = seed - 1000 maps to:
//   fold = s % numFolds   (default 5 expanding-window purged walk-forward folds)
//   rep  = s / numFolds   (distinct initialization / shuffle seed per fold)
//
// Standardization (+-5 sigma winsorization on inputs, z-scoring on inputs and targets)
// is fitted strictly on the selected fold's training rows; extra() unstandardizes
// predictions back to raw physical/log units so every metric is directly comparable
// to the Persistence, HAR-RV, and Ridge baselines in manifest.json.
#include "eval_tasks.h"
#include "fin_binary.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace qeval {
namespace {

std::string gFinSplit = "test"; // "val" for Phase 2 tuning, "test" for locked Phase 3 eval
unsigned int gFinFolds = 5u;

// Cache loaded binary datasets across seeds within one worker process.
std::map<std::string, FinDataset> gDatasetCache;

const FinDataset* get_fin_dataset(const std::string& dataDir, const std::string& fileName, std::string& err)
{
	// Resolve relative to financial/ sibling if user passed default prepared/ dir.
	std::string path = dataDir + "/" + fileName;
	FILE* probe = std::fopen(path.c_str(), "rb");
	if (probe)
	{
		std::fclose(probe);
	}
	else
	{
		path = "artifacts/qnn-datasets/financial/" + fileName;
	}

	std::map<std::string, FinDataset>::const_iterator it = gDatasetCache.find(path);
	if (it != gDatasetCache.end())
		return &it->second;

	FinDataset ds;
	if (!load_qfin_binary(path, ds, err))
		return NULL;
	gDatasetCache[path] = ds;
	return &gDatasetCache[path];
}

// Channel permutation tables for 4-component quaternion blocks:
//   perm 0: identity      (r, i, j, k) -> (0, 1, 2, 3)
//   perm 1: swap r <-> i  (i, r, j, k) -> (1, 0, 2, 3)
//   perm 2: cyclic shift  (i, j, k, r) -> (1, 2, 3, 0)
inline void permute_quat_vec(std::vector<float>& v, unsigned int perm)
{
	if (perm == 0u)
		return;
	static const unsigned int kPerm[3][4] = {
		{ 0u, 1u, 2u, 3u },
		{ 1u, 0u, 2u, 3u },
		{ 1u, 2u, 3u, 0u }
	};
	const unsigned int* p = kPerm[(perm < 3u) ? perm : 0u];
	for (size_t i = 0u; i + 3u < v.size(); i += 4u)
	{
		const float tmp[4] = { v[i], v[i + 1u], v[i + 2u], v[i + 3u] };
		v[i] = tmp[p[0]];
		v[i + 1u] = tmp[p[1]];
		v[i + 2u] = tmp[p[2]];
		v[i + 3u] = tmp[p[3]];
	}
}

inline void unpermute_quat_vec(std::vector<float>& v, unsigned int perm)
{
	if (perm == 0u)
		return;
	static const unsigned int kInv[3][4] = {
		{ 0u, 1u, 2u, 3u },
		{ 1u, 0u, 2u, 3u },
		{ 3u, 0u, 1u, 2u }
	};
	const unsigned int* p = kInv[(perm < 3u) ? perm : 0u];
	for (size_t i = 0u; i + 3u < v.size(); i += 4u)
	{
		const float tmp[4] = { v[i], v[i + 1u], v[i + 2u], v[i + 3u] };
		v[i] = tmp[p[0]];
		v[i + 1u] = tmp[p[1]];
		v[i + 2u] = tmp[p[2]];
		v[i + 3u] = tmp[p[3]];
	}
}

Arm named(Arm a, const char* id, const char* label)
{
	a.id = id;
	a.label = label;
	return a;
}

double peak_rss_mb()
{
	struct rusage ru;
	if (getrusage(RUSAGE_SELF, &ru) == 0)
		return static_cast<double>(ru.ru_maxrss) / 1024.0;
	return 0.0;
}

// Core builder for purged walk-forward financial tasks.
// task.aux stores [yMean[0..dOut-1], yStd[0..dOut-1], foldIdx, isValSplit].
bool build_fin_task(const std::string& fileName, const std::string& dataDir,
                    uint64_t seed, QC::OutputReadoutMode readout, unsigned int tokenCount,
                    uint32_t maxTrainPrefix,
                    TaskData& task, TaskModelHints& hints, std::string& err)
{
	const FinDataset* ds = get_fin_dataset(dataDir, fileName, err);
	if (!ds)
		return false;
	if (ds->folds.empty())
	{
		err = "dataset has no walk-forward folds: " + fileName;
		return false;
	}

	const unsigned int activeFolds =
	    (gFinFolds > 0u && gFinFolds <= ds->folds.size()) ? gFinFolds : static_cast<unsigned int>(ds->folds.size());
	const unsigned int sIdx = (seed >= 1000ULL) ? static_cast<unsigned int>(seed - 1000ULL) : static_cast<unsigned int>(seed);
	const unsigned int foldIdx = sIdx % activeFolds;
	const FinFold& f = ds->folds[foldIdx];

	uint32_t trBegin = f.trainBegin;
	uint32_t trEnd = f.trainEnd;
	const bool useVal = (gFinSplit == "val");
	uint32_t evBegin = useVal ? f.valBegin : f.testBegin;
	uint32_t evEnd = useVal ? f.valEnd : f.testEnd;

	// For scaling studies (fin_btc_scale_*), construct a strict chronological
	// prefix of size N_total (80% train, purge, 20% test) from the full 1m dataset.
	if (maxTrainPrefix > 0u)
	{
		const uint32_t avail = ds->nRows;
		const uint32_t total = (maxTrainPrefix <= avail) ? maxTrainPrefix : avail;
		const uint32_t purge = ds->purgeGap;
		const uint32_t evCount = total / 5u;
		trBegin = 0u;
		trEnd = (total > evCount + purge) ? (total - evCount - purge) : (total / 2u);
		evBegin = trEnd + purge;
		evEnd = total;
	}

	const uint32_t nTr = trEnd - trBegin;
	const uint32_t nEv = evEnd - evBegin;
	const uint32_t dIn = ds->dIn;
	const uint32_t dOut = ds->dOut;

	// Fit input mean/std and target mean/std strictly on [trBegin, trEnd).
	std::vector<double> xMean(dIn, 0.0), xVar(dIn, 0.0);
	std::vector<double> yMean(dOut, 0.0), yVar(dOut, 0.0);
	const double invTr = 1.0 / static_cast<double>(nTr);
	for (uint32_t r = trBegin; r < trEnd; ++r)
	{
		const float* xr = &ds->X[static_cast<size_t>(r) * dIn];
		const float* yr = &ds->Y[static_cast<size_t>(r) * dOut];
		for (uint32_t c = 0u; c < dIn; ++c)
			xMean[c] += static_cast<double>(xr[c]) * invTr;
		for (uint32_t k = 0u; k < dOut; ++k)
			yMean[k] += static_cast<double>(yr[k]) * invTr;
	}
	for (uint32_t r = trBegin; r < trEnd; ++r)
	{
		const float* xr = &ds->X[static_cast<size_t>(r) * dIn];
		const float* yr = &ds->Y[static_cast<size_t>(r) * dOut];
		for (uint32_t c = 0u; c < dIn; ++c)
		{
			const double d = static_cast<double>(xr[c]) - xMean[c];
			xVar[c] += d * d * invTr;
		}
		for (uint32_t k = 0u; k < dOut; ++k)
		{
			const double d = static_cast<double>(yr[k]) - yMean[k];
			yVar[k] += d * d * invTr;
		}
	}
	std::vector<float> xM(dIn), xInvS(dIn), yM(dOut), yS(dOut), yInvS(dOut);
	for (uint32_t c = 0u; c < dIn; ++c)
	{
		xM[c] = static_cast<float>(xMean[c]);
		const double s = std::sqrt(xVar[c]);
		xInvS[c] = static_cast<float>(1.0 / ((s > 1e-8) ? s : 1.0));
	}
	for (uint32_t k = 0u; k < dOut; ++k)
	{
		yM[k] = static_cast<float>(yMean[k]);
		const double s = std::sqrt(yVar[k]);
		yS[k] = static_cast<float>((s > 1e-8) ? s : 1.0);
		yInvS[k] = 1.0f / yS[k];
	}

	// Fill NumberInput matrices directly without intermediate Rows copy.
	task.di.trainMatrix = shmea::GMatrix(nTr, shmea::GVector<float>(dIn, 0.0f));
	task.di.trainExpectedMatrix = shmea::GMatrix(nTr, shmea::GVector<float>(dOut, 0.0f));
	for (uint32_t i = 0u; i < nTr; ++i)
	{
		const float* xr = &ds->X[static_cast<size_t>(trBegin + i) * dIn];
		const float* yr = &ds->Y[static_cast<size_t>(trBegin + i) * dOut];
		for (uint32_t c = 0u; c < dIn; ++c)
		{
			float z = (xr[c] - xM[c]) * xInvS[c];
			if (z > 5.0f) z = 5.0f;
			else if (z < -5.0f) z = -5.0f;
			task.di.trainMatrix[i][c] = z;
		}
		for (uint32_t k = 0u; k < dOut; ++k)
			task.di.trainExpectedMatrix[i][k] = (yr[k] - yM[k]) * yInvS[k];
	}

	task.di.testMatrix = shmea::GMatrix(nEv, shmea::GVector<float>(dIn, 0.0f));
	task.di.testExpectedMatrix = shmea::GMatrix(nEv, shmea::GVector<float>(dOut, 0.0f));
	for (uint32_t i = 0u; i < nEv; ++i)
	{
		const float* xr = &ds->X[static_cast<size_t>(evBegin + i) * dIn];
		const float* yr = &ds->Y[static_cast<size_t>(evBegin + i) * dOut];
		for (uint32_t c = 0u; c < dIn; ++c)
		{
			float z = (xr[c] - xM[c]) * xInvS[c];
			if (z > 5.0f) z = 5.0f;
			else if (z < -5.0f) z = -5.0f;
			task.di.testMatrix[i][c] = z;
		}
		for (uint32_t k = 0u; k < dOut; ++k)
			task.di.testExpectedMatrix[i][k] = (yr[k] - yM[k]) * yInvS[k];
	}

	task.di.loaded = true;
	task.realIn = dIn;
	task.realOut = dOut;
	task.symmetry = SYM_NONE;
	task.classification = false;
	task.tokenCount = tokenCount;
	task.speciesCount = 0u;
	task.outLayout.clear();
	for (uint32_t k = 0u; k < dOut; ++k)
		task.outLayout.push_back(Segment(Segment::SCALAR, k, 1u));
	hints.readout = readout;
	hints.perTokenReadout = false;

	// Save unstandardization constants in task.aux.
	task.aux.clear();
	for (uint32_t k = 0u; k < dOut; ++k)
		task.aux.push_back(yMean[k]);
	for (uint32_t k = 0u; k < dOut; ++k)
		task.aux.push_back(static_cast<double>(yS[k]));
	task.aux.push_back(static_cast<double>(foldIdx));
	task.aux.push_back(useVal ? 1.0 : 0.0);

	char splitBuf[256];
	if (maxTrainPrefix > 0u)
	{
		std::snprintf(splitBuf, sizeof(splitBuf), "chronological prefix N=%u (train=%u, purge=%u, test=%u)",
		              maxTrainPrefix, nTr, ds->purgeGap, nEv);
	}
	else
	{
		std::snprintf(splitBuf, sizeof(splitBuf), "purged expanding walk-forward (%u folds, eval=%s, purge=%u)",
		              activeFolds, gFinSplit.c_str(), ds->purgeGap);
	}
	task.split = splitBuf;
	return true;
}

// Predict test set in raw physical units, handling optional channelPerm transparently.
bool predict_raw_test(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler,
                      std::vector< std::vector<double> >& yPredRaw,
                      std::vector< std::vector<double> >& yTrueRaw)
{
	const unsigned int n = task.di.getTestSize();
	const unsigned int dOut = task.realOut;
	if (n == 0u || task.aux.size() < 2u * dOut)
		return false;

	const unsigned int perm = task.channelPerm;
	yPredRaw.assign(n, std::vector<double>(dOut, 0.0));
	yTrueRaw.assign(n, std::vector<double>(dOut, 0.0));

	std::vector<float> x, y, pred;
	for (unsigned int r = 0u; r < n; ++r)
	{
		get_row(task.di, false, r, x, y);
		if (perm > 0u)
			permute_quat_vec(x, perm);
		scaler.apply(x);
		if (!predict_row(net, x, dOut, pred))
			return false;
		if (perm > 0u && dOut == 4u)
			unpermute_quat_vec(pred, perm);
		for (unsigned int k = 0u; k < dOut; ++k)
		{
			const double mu = task.aux[k];
			const double sd = task.aux[dOut + k];
			yPredRaw[r][k] = static_cast<double>(pred[k]) * sd + mu;
			yTrueRaw[r][k] = static_cast<double>(y[k]) * sd + mu;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// Domain-specific metric hooks (extra)
// ---------------------------------------------------------------------------

void extra_volatility(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler,
                      uint64_t, Metrics& m)
{
	std::vector< std::vector<double> > yp, yt;
	if (!predict_raw_test(net, task, scaler, yp, yt))
		return;
	const size_t n = yp.size();
	const unsigned int dOut = task.realOut;
	std::vector<double> meanY(dOut, 0.0);
	for (size_t r = 0u; r < n; ++r)
		for (unsigned int k = 0u; k < dOut; ++k)
			meanY[k] += yt[r][k] / static_cast<double>(n);

	double sse = 0.0, sst = 0.0, qlike = 0.0;
	for (size_t r = 0u; r < n; ++r)
	{
		for (unsigned int k = 0u; k < dOut; ++k)
		{
			const double err = yp[r][k] - yt[r][k];
			sse += err * err;
			const double dy = yt[r][k] - meanY[k];
			sst += dy * dy;
			double diff = 2.0 * (yt[r][k] - yp[r][k]);
			if (diff > 15.0) diff = 15.0;
			else if (diff < -15.0) diff = -15.0;
			qlike += std::exp(diff) - diff - 1.0;
		}
	}
	const double denom = static_cast<double>(n * dOut);
	m["raw_rmse"] = std::sqrt(sse / denom);
	m["raw_r2"] = (sst > 1e-12) ? (1.0 - sse / sst) : 0.0;
	m["qlike"] = qlike / denom;
	m["peak_rss_mb"] = peak_rss_mb();
}

void extra_ohlc4(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler,
                 uint64_t, Metrics& m)
{
	std::vector< std::vector<double> > yp, yt;
	if (!predict_raw_test(net, task, scaler, yp, yt))
		return;
	const size_t n = yp.size();
	double meanY[4] = { 0.0, 0.0, 0.0, 0.0 };
	for (size_t r = 0u; r < n; ++r)
		for (unsigned int k = 0u; k < 4u; ++k)
			meanY[k] += yt[r][k] / static_cast<double>(n);

	double sse = 0.0, sst = 0.0;
	double compSse[4] = { 0.0, 0.0, 0.0, 0.0 };
	size_t validBars = 0u;
	for (size_t r = 0u; r < n; ++r)
	{
		for (unsigned int k = 0u; k < 4u; ++k)
		{
			const double err = yp[r][k] - yt[r][k];
			sse += err * err;
			compSse[k] += err * err;
			const double dy = yt[r][k] - meanY[k];
			sst += dy * dy;
		}
		const double rc = yp[r][0], ro = yp[r][1], rh = yp[r][2], rl = yp[r][3];
		if (rh >= -1e-7 && rl <= 1e-7 && (ro + rh) >= rc - 1e-7 && (ro + rl) <= rc + 1e-7)
			++validBars;
	}
	const double rawRmse = std::sqrt(sse / static_cast<double>(n * 4u));
	m["raw_rmse"] = rawRmse;
	m["raw_rmse_bps"] = rawRmse * 10000.0;
	m["raw_r2"] = (sst > 1e-12) ? (1.0 - sse / sst) : 0.0;
	m["valid_bar_pct"] = 100.0 * static_cast<double>(validBars) / static_cast<double>(n);
	m["rc_rmse_bps"] = std::sqrt(compSse[0] / static_cast<double>(n)) * 10000.0;
	m["ro_rmse_bps"] = std::sqrt(compSse[1] / static_cast<double>(n)) * 10000.0;
	m["rh_rmse_bps"] = std::sqrt(compSse[2] / static_cast<double>(n)) * 10000.0;
	m["rl_rmse_bps"] = std::sqrt(compSse[3] / static_cast<double>(n)) * 10000.0;
	m["peak_rss_mb"] = peak_rss_mb();
}

double spearman_corr(const std::vector<double>& a, const std::vector<double>& b)
{
	const size_t n = a.size();
	if (n < 3u)
		return 0.0;
	std::vector< std::pair<double, size_t> > va(n), vb(n);
	for (size_t i = 0u; i < n; ++i)
	{
		va[i] = std::make_pair(a[i], i);
		vb[i] = std::make_pair(b[i], i);
	}
	std::sort(va.begin(), va.end());
	std::sort(vb.begin(), vb.end());
	std::vector<double> ra(n), rb(n);
	for (size_t i = 0u; i < n; ++i)
	{
		ra[va[i].second] = static_cast<double>(i);
		rb[vb[i].second] = static_cast<double>(i);
	}
	const double meanR = 0.5 * static_cast<double>(n - 1u);
	double cov = 0.0, v1 = 0.0, v2 = 0.0;
	for (size_t i = 0u; i < n; ++i)
	{
		const double d1 = ra[i] - meanR;
		const double d2 = rb[i] - meanR;
		cov += d1 * d2;
		v1 += d1 * d1;
		v2 += d2 * d2;
	}
	return (v1 > 1e-12 && v2 > 1e-12) ? (cov / std::sqrt(v1 * v2)) : 0.0;
}

double annualized_sharpe(const std::vector<double>& rets, double periodsPerYear)
{
	if (rets.size() < 3u)
		return 0.0;
	double mean = 0.0;
	for (size_t i = 0u; i < rets.size(); ++i)
		mean += rets[i];
	mean /= static_cast<double>(rets.size());
	double var = 0.0;
	for (size_t i = 0u; i < rets.size(); ++i)
		var += (rets[i] - mean) * (rets[i] - mean);
	const double sd = std::sqrt(var / static_cast<double>(rets.size() - 1u));
	return (sd > 1e-12) ? (mean / sd * std::sqrt(periodsPerYear)) : 0.0;
}

void extra_xasset_ret(glades::NNetwork& net, const TaskData& task, const InputScaler& scaler,
                      uint64_t, Metrics& m)
{
	std::vector< std::vector<double> > yp, yt;
	if (!predict_raw_test(net, task, scaler, yp, yt))
		return;
	const size_t n = yp.size();
	double sse = 0.0, sst = 0.0;
	double meanY[4] = { 0.0, 0.0, 0.0, 0.0 };
	for (size_t r = 0u; r < n; ++r)
		for (unsigned int k = 0u; k < 4u; ++k)
			meanY[k] += yt[r][k] / static_cast<double>(n);

	double icSum = 0.0, rankIcSum = 0.0;
	size_t dirHits = 0u, dirTot = 0u;
	for (unsigned int k = 0u; k < 4u; ++k)
	{
		std::vector<double> pk(n), tk(n);
		double mp = 0.0;
		for (size_t r = 0u; r < n; ++r)
		{
			pk[r] = yp[r][k];
			tk[r] = yt[r][k];
			mp += pk[r] / static_cast<double>(n);
			const double err = pk[r] - tk[r];
			sse += err * err;
			const double dy = tk[r] - meanY[k];
			sst += dy * dy;
			if (tk[r] != 0.0)
			{
				++dirTot;
				if ((pk[r] > 0.0) == (tk[r] > 0.0))
					++dirHits;
			}
		}
		double cov = 0.0, vp = 0.0, vt = 0.0;
		for (size_t r = 0u; r < n; ++r)
		{
			const double dp = pk[r] - mp;
			const double dt = tk[r] - meanY[k];
			cov += dp * dt;
			vp += dp * dp;
			vt += dt * dt;
		}
		icSum += (vp > 1e-18 && vt > 1e-18) ? (cov / std::sqrt(vp * vt)) : 0.0;
		rankIcSum += spearman_corr(pk, tk);
	}

	// Non-overlapping 30m portfolio Sharpe (step = 6 five-minute bars; 13 periods/day * 252 days = 3276/yr).
	std::vector<double> rGross, rNet5, rNet10;
	double prevW[4] = { 0.0, 0.0, 0.0, 0.0 };
	for (size_t r = 0u; r < n; r += 6u)
	{
		double w[4];
		double portR = 0.0;
		double turnover = 0.0;
		for (unsigned int k = 0u; k < 4u; ++k)
		{
			w[k] = (yp[r][k] > 0.0) ? 0.25 : ((yp[r][k] < 0.0) ? -0.25 : 0.0);
			portR += w[k] * yt[r][k];
			turnover += std::fabs(w[k] - prevW[k]);
			prevW[k] = w[k];
		}
		rGross.push_back(portR);
		// Round-trip cost c bps => one-way cost per unit traded is (c/2) bps.
		rNet5.push_back(portR - (2.5e-4 * turnover));
		rNet10.push_back(portR - (5.0e-4 * turnover));
	}

	const double rawRmse = std::sqrt(sse / static_cast<double>(n * 4u));
	m["raw_rmse"] = rawRmse;
	m["raw_rmse_bps"] = rawRmse * 10000.0;
	m["raw_r2"] = (sst > 1e-12) ? (1.0 - sse / sst) : 0.0;
	m["mean_ic"] = icSum / 4.0;
	m["mean_rank_ic"] = rankIcSum / 4.0;
	m["dir_acc_pct"] = (dirTot > 0u) ? (100.0 * static_cast<double>(dirHits) / static_cast<double>(dirTot)) : 50.0;
	m["sharpe_gross"] = annualized_sharpe(rGross, 13.0 * 252.0);
	m["sharpe_5bps"] = annualized_sharpe(rNet5, 13.0 * 252.0);
	m["sharpe_10bps"] = annualized_sharpe(rNet10, 13.0 * 252.0);
	m["peak_rss_mb"] = peak_rss_mb();
}

// ---------------------------------------------------------------------------
// Task builders (F1..F7)
// ---------------------------------------------------------------------------

bool build_spy_vol(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_spy_vol.bin", d, seed, QC::READOUT_REAL_PART, 12u, 0u, t, h, e);
}
bool build_btc_vol(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_vol.bin", d, seed, QC::READOUT_REAL_PART, 12u, 0u, t, h, e);
}
bool build_spy_ohlc4(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_spy_ohlc4.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 0u, t, h, e);
}
bool build_btc_ohlc4(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_ohlc4.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 0u, t, h, e);
}
bool build_xasset4_ret(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_xasset4_ret.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 0u, t, h, e);
}
bool build_xasset4_vol(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_xasset4_vol.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 0u, t, h, e);
}

bool build_btc_scale_10k(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_1m.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 10000u, t, h, e);
}
bool build_btc_scale_50k(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_1m.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 50000u, t, h, e);
}
bool build_btc_scale_200k(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_1m.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 200000u, t, h, e);
}
bool build_btc_scale_800k(TaskData& t, TaskModelHints& h, uint64_t seed, const std::string& d, std::string& e)
{
	return build_fin_task("fin_btc_1m.bin", d, seed, QC::READOUT_SPLIT_COMPONENTS, 8u, 800000u, t, h, e);
}

// ---------------------------------------------------------------------------
// Arm tables — hyperparameters locked strictly on validation splits (Phase 2)
// (--fin-split val --fin-folds 2 --seeds 6) prior to any Phase 3 test run.
// ---------------------------------------------------------------------------

struct FinRecipe
{
	unsigned int epochs;
	unsigned int attnEpochs;
	int batch;
	float qSplitAdamLr, qSplitAdamWd;
	float qPolarAdamLr, qPolarAdamWd;
	float qSgdmLr, qSgdmWd;
	float qLowRankLr, qLowRankWd;
	float qAttnLr, qAttnWd;
	float dffParamAdamLr, dffParamAdamWd;
	float dffParamSgdmLr, dffParamSgdmWd;
	float dffWidthAdamLr, dffWidthAdamWd;
	float dffWidthSgdmLr, dffWidthSgdmWd;
};

void add_core_arms(std::vector<Arm>& out, unsigned int dffParamH1, unsigned int dffParamH2,
                   const FinRecipe& r, bool includePerms, bool includeAttn)
{
	// QNN dense arms (CUDA-accelerated dense standard / SO3)
	const Arm qSplitAdam = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                           .withAdamW(r.qSplitAdamLr).withWd(r.qSplitAdamWd)
	                           .withEpochs(r.epochs).withBatch(r.batch).withCuda();
	const Arm qPolarAdam = qnn("", "", QC::LAYER_STANDARD, QC::ACT_POLAR_TANH, 16u, 16u)
	                           .withAdamW(r.qPolarAdamLr).withWd(r.qPolarAdamWd)
	                           .withEpochs(r.epochs).withBatch(r.batch).withCuda();
	const Arm qSplitSgdm = qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                           .withSgdm(r.qSgdmLr).withWd(r.qSgdmWd)
	                           .withEpochs(r.epochs).withBatch(r.batch).withCuda();
	const Arm qPolarSgdm = qnn("", "", QC::LAYER_STANDARD, QC::ACT_POLAR_TANH, 16u, 16u)
	                           .withSgdm(r.qSgdmLr).withWd(r.qSgdmWd)
	                           .withEpochs(r.epochs).withBatch(r.batch).withCuda();
	const Arm qSo3Adam = qnn("", "", QC::LAYER_SO3_EQUIVARIANT, QC::ACT_POLAR_TANH, 16u, 16u)
	                         .withAdamW(r.qPolarAdamLr).withWd(r.qPolarAdamWd)
	                         .withEpochs(r.epochs).withBatch(r.batch).withCuda();

	out.push_back(named(qSplitAdam, "qnn_std_split_adamw", "QNN-Std Split [16, 16] (AdamW, CUDA)"));
	out.push_back(named(qPolarAdam, "qnn_std_polar_adamw", "QNN-Std Polar [16, 16] (AdamW, CUDA)"));
	out.push_back(named(qSplitSgdm, "qnn_std_split_sgdm", "QNN-Std Split [16, 16] (SGD+M, CUDA)"));
	out.push_back(named(qPolarSgdm, "qnn_std_polar_sgdm", "QNN-Std Polar [16, 16] (SGD+M, CUDA)"));
	out.push_back(named(qSo3Adam, "qnn_so3_polar_adamw", "QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW)"));

	// Low-rank Hamilton compression (CPU path; gpu_qnn.cu intentionally rejects low-rank)
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                        .withLowRank(4u).withAdamW(r.qLowRankLr).withWd(r.qLowRankWd)
	                        .withEpochs(r.epochs).withBatch(r.batch),
	                    "qnn_lowrank4_adamw", "QNN-Std LowRank r=4 [16, 16] (AdamW)"));

	if (includeAttn)
	{
		out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 8u, 8u)
		                        .withTokens(1u).withResidual().withNorm(QC::NORM_LAYER)
		                        .withAdamW(r.qAttnLr).withWd(r.qAttnWd)
		                        .withEpochs(r.attnEpochs).withBatch(r.batch),
		                    "qnn_token_attn_adamw", "QNN-Token-Attn [8, 8] 1 blk (AdamW)"));
	}

	if (includePerms)
	{
		out.push_back(named(Arm(qSplitAdam).withChannelPerm(1u), "qnn_std_split_perm1",
		                    "QNN-Std Split [16, 16] perm(i,r,j,k) (AdamW)"));
		out.push_back(named(Arm(qSplitAdam).withChannelPerm(2u), "qnn_std_split_perm2",
		                    "QNN-Std Split [16, 16] perm(i,j,k,r) (AdamW)"));
	}

	// Strictly optimizer-matched & parameter/width-matched TYPE_DFF baselines
	char pLabelA[96], pLabelS[96];
	std::snprintf(pLabelA, sizeof(pLabelA), "DFF [%u, %u] [param=] (AdamW)", dffParamH1, dffParamH2);
	std::snprintf(pLabelS, sizeof(pLabelS), "DFF [%u, %u] [param=] (SGD+M)", dffParamH1, dffParamH2);

	out.push_back(named(dff("", "", dffParamH1, dffParamH2)
	                        .withAdamW(r.dffParamAdamLr).withWd(r.dffParamAdamWd)
	                        .withEpochs(r.epochs).withBatch(r.batch),
	                    "dff_param_adamw", pLabelA));
	out.push_back(named(dff("", "", dffParamH1, dffParamH2)
	                        .withSgdm(r.dffParamSgdmLr).withWd(r.dffParamSgdmWd)
	                        .withEpochs(r.epochs).withBatch(r.batch),
	                    "dff_param_sgdm", pLabelS));
	out.push_back(named(dff("", "", 64u, 64u)
	                        .withAdamW(r.dffWidthAdamLr).withWd(r.dffWidthAdamWd)
	                        .withEpochs(r.epochs).withBatch(r.batch),
	                    "dff_width_adamw", "DFF [64, 64] [width=] (AdamW)"));
	out.push_back(named(dff("", "", 64u, 64u)
	                        .withSgdm(r.dffWidthSgdmLr).withWd(r.dffWidthSgdmWd)
	                        .withEpochs(r.epochs).withBatch(r.batch),
	                    "dff_width_sgdm", "DFF [64, 64] [width=] (SGD+M)"));
}

FinRecipe vol_recipe(unsigned int epochs, int batch)
{
	// Calibrated on fin_spy_vol val split (2 folds x 3 seeds).
	FinRecipe r = {
	    epochs, 15u, batch,
	    5e-4f, 1e-2f,  // qSplitAdam
	    3e-3f, 1e-3f,  // qPolarAdam
	    5e-3f, 1e-4f,  // qSgdm
	    1e-3f, 1e-3f,  // qLowRank
	    3e-3f, 1e-3f,  // qAttn
	    5e-4f, 1e-2f,  // dffParamAdam
	    1e-2f, 1e-4f,  // dffParamSgdm
	    3e-3f, 1e-4f,  // dffWidthAdam
	    1e-2f, 1e-4f   // dffWidthSgdm
	};
	return r;
}

FinRecipe ohlc4_recipe(unsigned int epochs, int batch)
{
	// Calibrated on fin_spy_ohlc4 val split (2 folds x 3 seeds).
	FinRecipe r = {
	    epochs, 15u, batch,
	    1e-3f, 1e-2f,  // qSplitAdam
	    1e-3f, 1e-2f,  // qPolarAdam
	    5e-3f, 1e-3f,  // qSgdm
	    1e-3f, 1e-2f,  // qLowRank
	    1e-3f, 1e-2f,  // qAttn
	    1e-3f, 1e-2f,  // dffParamAdam
	    5e-3f, 1e-3f,  // dffParamSgdm
	    1e-3f, 1e-2f,  // dffWidthAdam
	    5e-3f, 1e-3f   // dffWidthSgdm
	};
	return r;
}

FinRecipe xasset_ret_recipe(unsigned int epochs, int batch)
{
	// Calibrated on fin_xasset4_ret val split (2 folds x 3 seeds).
	FinRecipe r = {
	    epochs, 15u, batch,
	    3e-4f, 5e-2f,  // qSplitAdam
	    3e-4f, 5e-2f,  // qPolarAdam
	    1e-2f, 5e-2f,  // qSgdm
	    3e-4f, 5e-2f,  // qLowRank
	    3e-4f, 5e-2f,  // qAttn
	    3e-3f, 5e-2f,  // dffParamAdam
	    1e-2f, 5e-2f,  // dffParamSgdm
	    3e-4f, 5e-2f,  // dffWidthAdam
	    5e-3f, 5e-2f   // dffWidthSgdm
	};
	return r;
}

void arms_spy_vol(std::vector<Arm>& out)
{
	add_core_arms(out, 32u, 12u, vol_recipe(25u, 256), true, true);
}

void arms_btc_vol(std::vector<Arm>& out)
{
	add_core_arms(out, 32u, 12u, vol_recipe(20u, 256), false, false);
}

void arms_spy_ohlc4(std::vector<Arm>& out)
{
	add_core_arms(out, 34u, 16u, ohlc4_recipe(20u, 256), true, true);
}

void arms_btc_ohlc4(std::vector<Arm>& out)
{
	add_core_arms(out, 34u, 16u, ohlc4_recipe(20u, 256), false, false);
}

void arms_xasset4_ret(std::vector<Arm>& out)
{
	add_core_arms(out, 34u, 16u, xasset_ret_recipe(20u, 128), true, true);
}

void arms_xasset4_vol(std::vector<Arm>& out)
{
	add_core_arms(out, 34u, 16u, vol_recipe(25u, 128), false, true);
}

void arms_btc_scale(std::vector<Arm>& out)
{
	const unsigned int epochs = 6u;
	const int batch = 256;
	const float lr = 1e-3f;
	const float wd = 1e-2f;

	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "qnn_w16_cpu", "QNN-Std Split [16, 16] (CPU)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 16u, 16u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch).withCuda(),
	                    "qnn_w16_cuda", "QNN-Std Split [16, 16] (CUDA)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 32u, 32u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "qnn_w32_cpu", "QNN-Std Split [32, 32] (CPU)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 32u, 32u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch).withCuda(),
	                    "qnn_w32_cuda", "QNN-Std Split [32, 32] (CUDA)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 64u, 64u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "qnn_w64_cpu", "QNN-Std Split [64, 64] (CPU)"));
	out.push_back(named(qnn("", "", QC::LAYER_STANDARD, QC::ACT_SPLIT, 64u, 64u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch).withCuda(),
	                    "qnn_w64_cuda", "QNN-Std Split [64, 64] (CUDA)"));
	out.push_back(named(dff("", "", 34u, 16u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "dff_param_w16", "DFF [34, 16] [param=w16] (CPU)"));
	out.push_back(named(dff("", "", 72u, 40u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "dff_param_w32", "DFF [72, 40] [param=w32] (CPU)"));
	out.push_back(named(dff("", "", 64u, 64u)
	                        .withAdamW(lr).withWd(wd).withEpochs(epochs).withBatch(batch),
	                    "dff_width_w16", "DFF [64, 64] [width=w16] (CPU)"));
}

} // namespace

void set_financial_eval_options(const std::string& splitMode, unsigned int numFolds)
{
	if (splitMode == "val" || splitMode == "test")
		gFinSplit = splitMode;
	if (numFolds > 0u)
		gFinFolds = numFolds;
}

void apply_channel_permutation(TaskData& data, unsigned int perm)
{
	if (perm == 0u)
		return;
	data.channelPerm = perm;
	const unsigned int nTr = data.di.getTrainSize();
	const unsigned int nTe = data.di.getTestSize();
	std::vector<float> tmp;
	for (unsigned int r = 0u; r < nTr; ++r)
	{
		tmp.resize(data.realIn);
		for (unsigned int c = 0u; c < data.realIn; ++c)
			tmp[c] = data.di.trainMatrix[r][c];
		permute_quat_vec(tmp, perm);
		for (unsigned int c = 0u; c < data.realIn; ++c)
			data.di.trainMatrix[r][c] = tmp[c];
		if (data.realOut == 4u)
		{
			tmp.resize(4u);
			for (unsigned int k = 0u; k < 4u; ++k)
				tmp[k] = data.di.trainExpectedMatrix[r][k];
			permute_quat_vec(tmp, perm);
			for (unsigned int k = 0u; k < 4u; ++k)
				data.di.trainExpectedMatrix[r][k] = tmp[k];
		}
	}
	for (unsigned int r = 0u; r < nTe; ++r)
	{
		tmp.resize(data.realIn);
		for (unsigned int c = 0u; c < data.realIn; ++c)
			tmp[c] = data.di.testMatrix[r][c];
		permute_quat_vec(tmp, perm);
		for (unsigned int c = 0u; c < data.realIn; ++c)
			data.di.testMatrix[r][c] = tmp[c];
		if (data.realOut == 4u)
		{
			tmp.resize(4u);
			for (unsigned int k = 0u; k < 4u; ++k)
				tmp[k] = data.di.testExpectedMatrix[r][k];
			permute_quat_vec(tmp, perm);
			for (unsigned int k = 0u; k < 4u; ++k)
				data.di.testExpectedMatrix[r][k] = tmp[k];
		}
	}
}

void register_financial_tasks(std::vector<TaskSpec>& out)
{
	const TaskSpec specs[] = {
		{ "fin_spy_vol",      "financial",       "SPY 5m: next-1h log realized volatility",       build_spy_vol,      arms_spy_vol,      extra_volatility, "raw_rmse",     true  },
		{ "fin_btc_vol",      "financial",       "BTC-USD 5m: next-1h log realized volatility",   build_btc_vol,      arms_btc_vol,      extra_volatility, "raw_rmse",     true  },
		{ "fin_spy_ohlc4",    "financial",       "SPY 5m: next-bar stationary OHLC4",             build_spy_ohlc4,    arms_spy_ohlc4,    extra_ohlc4,      "raw_rmse_bps", true  },
		{ "fin_btc_ohlc4",    "financial",       "BTC-USD 5m: next-bar stationary OHLC4",         build_btc_ohlc4,    arms_btc_ohlc4,    extra_ohlc4,      "raw_rmse_bps", true  },
		{ "fin_xasset4_ret",  "financial",       "Cross-asset 4-tuple (SPY,TSLA,XOM,VXX) 30m ret",build_xasset4_ret,  arms_xasset4_ret,  extra_xasset_ret, "mean_ic",      false },
		{ "fin_xasset4_vol",  "financial",       "Cross-asset 4-tuple (SPY,TSLA,XOM,VXX) 1h vol", build_xasset4_vol,  arms_xasset4_vol,  extra_volatility, "raw_rmse",     true  },
		{ "fin_btc_scale_10k","financial_scale", "BTC-USD 1m OHLC4 scaling (N=10k)",              build_btc_scale_10k,arms_btc_scale,    extra_ohlc4,      "raw_rmse_bps", true  },
		{ "fin_btc_scale_50k","financial_scale", "BTC-USD 1m OHLC4 scaling (N=50k)",              build_btc_scale_50k,arms_btc_scale,    extra_ohlc4,      "raw_rmse_bps", true  },
		{ "fin_btc_scale_200k","financial_scale","BTC-USD 1m OHLC4 scaling (N=200k)",             build_btc_scale_200k,arms_btc_scale,   extra_ohlc4,      "raw_rmse_bps", true  },
		{ "fin_btc_scale_800k","financial_scale","BTC-USD 1m OHLC4 scaling (N=800k)",             build_btc_scale_800k,arms_btc_scale,   extra_ohlc4,      "raw_rmse_bps", true  }
	};
	for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i)
		out.push_back(specs[i]);
}

} // namespace qeval
