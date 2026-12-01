// Fast binary reader for QFIN datasets emitted by scripts/benchqnneval/prep_financial.py.
#ifndef BENCH_QNN_EVAL_FIN_BINARY_H
#define BENCH_QNN_EVAL_FIN_BINARY_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qeval {

struct FinFold
{
	uint32_t trainBegin;
	uint32_t trainEnd;
	uint32_t valBegin;
	uint32_t valEnd;
	uint32_t testBegin;
	uint32_t testEnd;
};

struct FinDataset
{
	uint32_t nRows;
	uint32_t dIn;
	uint32_t dOut;
	uint32_t dAux;
	uint32_t purgeGap;
	std::vector<FinFold> folds;
	std::vector<float> X;
	std::vector<float> Y;
	std::vector<float> Aux;
	std::vector<int64_t> timestamps;

	FinDataset() : nRows(0u), dIn(0u), dOut(0u), dAux(0u), purgeGap(0u) {}
};

inline bool load_qfin_binary(const std::string& path, FinDataset& out, std::string& err)
{
	FILE* fp = std::fopen(path.c_str(), "rb");
	if (!fp)
	{
		err = "cannot open " + path + " (run python3 scripts/benchqnneval/prep_financial.py)";
		return false;
	}

	char magic[4];
	if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "QFIN", 4) != 0)
	{
		std::fclose(fp);
		err = "invalid QFIN magic in " + path;
		return false;
	}

	uint32_t hdr[7] = { 0 };
	if (std::fread(hdr, sizeof(uint32_t), 7, fp) != 7)
	{
		std::fclose(fp);
		err = "truncated QFIN header in " + path;
		return false;
	}
	if (hdr[0] != 1u)
	{
		std::fclose(fp);
		err = "unsupported QFIN version in " + path;
		return false;
	}

	out.nRows = hdr[1];
	out.dIn = hdr[2];
	out.dOut = hdr[3];
	out.dAux = hdr[4];
	const uint32_t numFolds = hdr[5];
	out.purgeGap = hdr[6];

	out.folds.resize(numFolds);
	for (uint32_t f = 0u; f < numFolds; ++f)
	{
		uint32_t raw[6] = { 0 };
		if (std::fread(raw, sizeof(uint32_t), 6, fp) != 6)
		{
			std::fclose(fp);
			err = "truncated QFIN fold table in " + path;
			return false;
		}
		out.folds[f].trainBegin = raw[0];
		out.folds[f].trainEnd = raw[1];
		out.folds[f].valBegin = raw[2];
		out.folds[f].valEnd = raw[3];
		out.folds[f].testBegin = raw[4];
		out.folds[f].testEnd = raw[5];
	}

	const size_t xCount = static_cast<size_t>(out.nRows) * static_cast<size_t>(out.dIn);
	const size_t yCount = static_cast<size_t>(out.nRows) * static_cast<size_t>(out.dOut);
	const size_t auxCount = static_cast<size_t>(out.nRows) * static_cast<size_t>(out.dAux);

	out.X.resize(xCount);
	out.Y.resize(yCount);
	out.Aux.resize(auxCount);
	out.timestamps.resize(out.nRows);

	if ((xCount > 0u && std::fread(&out.X[0], sizeof(float), xCount, fp) != xCount) ||
	    (yCount > 0u && std::fread(&out.Y[0], sizeof(float), yCount, fp) != yCount) ||
	    (auxCount > 0u && std::fread(&out.Aux[0], sizeof(float), auxCount, fp) != auxCount) ||
	    (out.nRows > 0u && std::fread(&out.timestamps[0], sizeof(int64_t), out.nRows, fp) != out.nRows))
	{
		std::fclose(fp);
		err = "truncated QFIN payload in " + path;
		return false;
	}

	std::fclose(fp);
	return true;
}

} // namespace qeval

#endif
