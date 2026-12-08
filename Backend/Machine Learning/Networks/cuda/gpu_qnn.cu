// CUDA batch path for dense Quaternion Neural Networks (TYPE_QNN).
// Kernel math mirrors the host reference in ../qnn_ops.h.
#include "gpu_qnn.h"
#include "gpu_buffer.h"
#include "gpu_device.h"

#ifdef GLADES_HAVE_CUDA

#include <cuda_runtime.h>
#include <vector>

namespace glades {
namespace gpu {
namespace {

const int QNN_BLOCK = 128;

// Hamilton product a (x) b.
__device__ __forceinline__ void qmul(const float* a, const float* b, float* o)
{
	o[0] = (a[0] * b[0]) - (a[1] * b[1]) - (a[2] * b[2]) - (a[3] * b[3]);
	o[1] = (a[0] * b[1]) + (a[1] * b[0]) + (a[2] * b[3]) - (a[3] * b[2]);
	o[2] = (a[0] * b[2]) - (a[1] * b[3]) + (a[2] * b[0]) + (a[3] * b[1]);
	o[3] = (a[0] * b[3]) + (a[1] * b[2]) - (a[2] * b[1]) + (a[3] * b[0]);
}

// a (x) conj(b)
__device__ __forceinline__ void qmul_conj_right(const float* a, const float* b, float* o)
{
	o[0] = (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]) + (a[3] * b[3]);
	o[1] = -(a[0] * b[1]) + (a[1] * b[0]) - (a[2] * b[3]) + (a[3] * b[2]);
	o[2] = -(a[0] * b[2]) + (a[1] * b[3]) + (a[2] * b[0]) - (a[3] * b[1]);
	o[3] = -(a[0] * b[3]) - (a[1] * b[2]) + (a[2] * b[1]) + (a[3] * b[0]);
}

// conj(a) (x) b
__device__ __forceinline__ void qmul_conj_left(const float* a, const float* b, float* o)
{
	o[0] = (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]) + (a[3] * b[3]);
	o[1] = (a[0] * b[1]) - (a[1] * b[0]) - (a[2] * b[3]) + (a[3] * b[2]);
	o[2] = (a[0] * b[2]) + (a[1] * b[3]) - (a[2] * b[0]) - (a[3] * b[1]);
	o[3] = (a[0] * b[3]) - (a[1] * b[2]) + (a[2] * b[1]) - (a[3] * b[0]);
}

// s(r) = tanh(r) / r and s'(r) / r as functions of r^2 (Taylor series near 0).
__device__ __forceinline__ void polar_scale(float r2, float& s, float& spOverR)
{
	if (r2 < 1e-6f)
	{
		s = 1.0f - (r2 / 3.0f) + ((2.0f / 15.0f) * r2 * r2);
		spOverR = -(2.0f / 3.0f) + ((8.0f / 15.0f) * r2);
	}
	else
	{
		const float r = sqrtf(r2);
		const float t = tanhf(r);
		s = t / r;
		spOverR = ((r * (1.0f - (t * t))) - t) / (r2 * r);
	}
}

// z[b][m] = bias[m] + sum_n W[m][n] (x) a[b][n]
__global__ void k_forward_standard(const float* W, const float* bias, const float* aIn, float* z,
                                   int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= batch * qOut)
		return;
	const int b = idx / qOut;
	const int m = idx % qOut;
	float acc[4] = { bias[4 * m], bias[4 * m + 1], bias[4 * m + 2], bias[4 * m + 3] };
	for (int n = 0; n < qIn; ++n)
	{
		float p[4];
		qmul(W + (4 * ((m * qIn) + n)), aIn + (4 * ((b * qIn) + n)), p);
		acc[0] += p[0];
		acc[1] += p[1];
		acc[2] += p[2];
		acc[3] += p[3];
	}
	for (int c = 0; c < 4; ++c)
		z[(4 * idx) + c] = acc[c];
}

// L = (b.r + sum W.r a.r, sum W.i a.vec), R = (b.i + sum W.j a.r, sum W.k a.vec),
// z = (b.j, 0, 0, 0) + L (x) R
__global__ void k_forward_so3(const float* W, const float* bias, const float* aIn,
                              float* z, float* eqL, float* eqR,
                              int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= batch * qOut)
		return;
	const int b = idx / qOut;
	const int m = idx % qOut;
	float l[4] = { bias[4 * m], 0.0f, 0.0f, 0.0f };
	float r[4] = { bias[4 * m + 1], 0.0f, 0.0f, 0.0f };
	for (int n = 0; n < qIn; ++n)
	{
		const float* w = W + (4 * ((m * qIn) + n));
		const float* a = aIn + (4 * ((b * qIn) + n));
		l[0] += w[0] * a[0];
		l[1] += w[1] * a[1];
		l[2] += w[1] * a[2];
		l[3] += w[1] * a[3];
		r[0] += w[2] * a[0];
		r[1] += w[3] * a[1];
		r[2] += w[3] * a[2];
		r[3] += w[3] * a[3];
	}
	float p[4];
	qmul(l, r, p);
	p[0] += bias[4 * m + 2];
	for (int c = 0; c < 4; ++c)
	{
		eqL[(4 * idx) + c] = l[c];
		eqR[(4 * idx) + c] = r[c];
		z[(4 * idx) + c] = p[c];
	}
}

__global__ void k_activate(const float* z, float* a, int count, int mode)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= count)
		return;
	const float* zq = z + (4 * idx);
	float* aq = a + (4 * idx);
	if (mode == QNN_DEVICE_ACT_POLAR_TANH)
	{
		float s, spOverR;
		polar_scale((zq[0] * zq[0]) + (zq[1] * zq[1]) + (zq[2] * zq[2]) + (zq[3] * zq[3]), s, spOverR);
		for (int c = 0; c < 4; ++c)
			aq[c] = zq[c] * s;
	}
	else
	{
		for (int c = 0; c < 4; ++c)
			aq[c] = tanhf(zq[c]);
	}
}

// delta = dL/dz from g = dL/da, with the CPU path's clipping rules.
__global__ void k_activation_backward(const float* z, const float* a, const float* g, float* delta,
                                      int count, int mode, float clip)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= count)
		return;
	const float* zq = z + (4 * idx);
	const float* aq = a + (4 * idx);
	const float* gq = g + (4 * idx);
	float d[4];
	if (mode == QNN_DEVICE_ACT_POLAR_TANH)
	{
		float s, spOverR;
		polar_scale((zq[0] * zq[0]) + (zq[1] * zq[1]) + (zq[2] * zq[2]) + (zq[3] * zq[3]), s, spOverR);
		const float coeff = spOverR * ((gq[0] * zq[0]) + (gq[1] * zq[1]) + (gq[2] * zq[2]) + (gq[3] * zq[3]));
		for (int c = 0; c < 4; ++c)
			d[c] = (s * gq[c]) + (coeff * zq[c]);
		if (clip > 0.0f)
		{
			const float dn = sqrtf((d[0] * d[0]) + (d[1] * d[1]) + (d[2] * d[2]) + (d[3] * d[3]));
			if (dn > clip)
			{
				for (int c = 0; c < 4; ++c)
					d[c] *= (clip / dn);
			}
		}
	}
	else
	{
		for (int c = 0; c < 4; ++c)
		{
			d[c] = gq[c] * (1.0f - (aq[c] * aq[c]));
			if (clip > 0.0f)
				d[c] = fminf(clip, fmaxf(-clip, d[c]));
		}
	}
	for (int c = 0; c < 4; ++c)
		delta[(4 * idx) + c] = d[c];
}

// gW[m][n] = sum_b delta[b][m] (x) conj(a[b][n])
__global__ void k_weight_grads_standard(const float* delta, const float* aIn, float* gW,
                                        int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= qOut * qIn)
		return;
	const int m = idx / qIn;
	const int n = idx % qIn;
	float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (int b = 0; b < batch; ++b)
	{
		float p[4];
		qmul_conj_right(delta + (4 * ((b * qOut) + m)), aIn + (4 * ((b * qIn) + n)), p);
		for (int c = 0; c < 4; ++c)
			acc[c] += p[c];
	}
	for (int c = 0; c < 4; ++c)
		gW[(4 * idx) + c] = acc[c];
}

// gBias[m] = sum_b delta[b][m]
__global__ void k_bias_grads_standard(const float* delta, float* gBias, int batch, int qOut)
{
	const int m = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (m >= qOut)
		return;
	float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (int b = 0; b < batch; ++b)
	{
		for (int c = 0; c < 4; ++c)
			acc[c] += delta[(4 * ((b * qOut) + m)) + c];
	}
	for (int c = 0; c < 4; ++c)
		gBias[(4 * m) + c] = acc[c];
}

// gA[b][n] = sum_m conj(W[m][n]) (x) delta[b][m]
__global__ void k_input_grads_standard(const float* W, const float* delta, float* gA,
                                       int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= batch * qIn)
		return;
	const int b = idx / qIn;
	const int n = idx % qIn;
	float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (int m = 0; m < qOut; ++m)
	{
		float p[4];
		qmul_conj_left(W + (4 * ((m * qIn) + n)), delta + (4 * ((b * qOut) + m)), p);
		for (int c = 0; c < 4; ++c)
			acc[c] += p[c];
	}
	for (int c = 0; c < 4; ++c)
		gA[(4 * idx) + c] = acc[c];
}

// gL = delta (x) conj(R), gR = conj(L) (x) delta
__global__ void k_so3_factor_grads(const float* delta, const float* eqL, const float* eqR,
                                   float* gL, float* gR, int count)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= count)
		return;
	qmul_conj_right(delta + (4 * idx), eqR + (4 * idx), gL + (4 * idx));
	qmul_conj_left(eqL + (4 * idx), delta + (4 * idx), gR + (4 * idx));
}

__global__ void k_weight_grads_so3(const float* gL, const float* gR, const float* aIn, float* gW,
                                   int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= qOut * qIn)
		return;
	const int m = idx / qIn;
	const int n = idx % qIn;
	float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (int b = 0; b < batch; ++b)
	{
		const float* l = gL + (4 * ((b * qOut) + m));
		const float* r = gR + (4 * ((b * qOut) + m));
		const float* a = aIn + (4 * ((b * qIn) + n));
		acc[0] += l[0] * a[0];
		acc[1] += (l[1] * a[1]) + (l[2] * a[2]) + (l[3] * a[3]);
		acc[2] += r[0] * a[0];
		acc[3] += (r[1] * a[1]) + (r[2] * a[2]) + (r[3] * a[3]);
	}
	for (int c = 0; c < 4; ++c)
		gW[(4 * idx) + c] = acc[c];
}

// gBias[m] = sum_b (gL.r, gR.r, delta.r, 0)
__global__ void k_bias_grads_so3(const float* gL, const float* gR, const float* delta, float* gBias,
                                 int batch, int qOut)
{
	const int m = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (m >= qOut)
		return;
	float acc[3] = { 0.0f, 0.0f, 0.0f };
	for (int b = 0; b < batch; ++b)
	{
		const int off = 4 * ((b * qOut) + m);
		acc[0] += gL[off];
		acc[1] += gR[off];
		acc[2] += delta[off];
	}
	gBias[4 * m] = acc[0];
	gBias[4 * m + 1] = acc[1];
	gBias[4 * m + 2] = acc[2];
	gBias[4 * m + 3] = 0.0f;
}

__global__ void k_input_grads_so3(const float* W, const float* gL, const float* gR, float* gA,
                                  int batch, int qIn, int qOut)
{
	const int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
	if (idx >= batch * qIn)
		return;
	const int b = idx / qIn;
	const int n = idx % qIn;
	float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (int m = 0; m < qOut; ++m)
	{
		const float* w = W + (4 * ((m * qIn) + n));
		const float* l = gL + (4 * ((b * qOut) + m));
		const float* r = gR + (4 * ((b * qOut) + m));
		acc[0] += (w[0] * l[0]) + (w[2] * r[0]);
		acc[1] += (w[1] * l[1]) + (w[3] * r[1]);
		acc[2] += (w[1] * l[2]) + (w[3] * r[2]);
		acc[3] += (w[1] * l[3]) + (w[3] * r[3]);
	}
	for (int c = 0; c < 4; ++c)
		gA[(4 * idx) + c] = acc[c];
}

inline int grid_for(size_t count)
{
	return static_cast<int>((count + static_cast<size_t>(QNN_BLOCK) - 1u) / static_cast<size_t>(QNN_BLOCK));
}

inline bool launch_ok()
{
	return cudaGetLastError() == cudaSuccess;
}

} // namespace

// Device buffers. Arrays of GpuBuffer because GpuBuffer is not copyable.
struct GpuQnnBuffers
{
	std::vector<unsigned int> qSizes;
	bool so3;
	unsigned int maxBatch;
	unsigned int batch; // rows of the last forward()
	std::vector<int> activations;

	// Indexed by transition.
	GpuBuffer<float>* W;
	GpuBuffer<float>* bias;
	GpuBuffer<float>* gW;
	GpuBuffer<float>* gBias;
	// Indexed by layer.
	GpuBuffer<float>* a;
	GpuBuffer<float>* z;
	GpuBuffer<float>* delta;
	GpuBuffer<float>* eqL;
	GpuBuffer<float>* eqR;
	GpuBuffer<float>* gL;
	GpuBuffer<float>* gR;
	GpuBuffer<float>* gradA;

	GpuQnnBuffers()
	    : so3(false), maxBatch(0u), batch(0u), W(0), bias(0), gW(0), gBias(0),
	      a(0), z(0), delta(0), eqL(0), eqR(0), gL(0), gR(0), gradA(0)
	{
	}

	~GpuQnnBuffers()
	{
		delete[] W;
		delete[] bias;
		delete[] gW;
		delete[] gBias;
		delete[] a;
		delete[] z;
		delete[] delta;
		delete[] eqL;
		delete[] eqR;
		delete[] gL;
		delete[] gR;
		delete[] gradA;
	}

	bool allocate(const unsigned int* sizes, unsigned int numLayers, bool so3Bilinear, unsigned int rows)
	{
		qSizes.assign(sizes, sizes + numLayers);
		so3 = so3Bilinear;
		maxBatch = rows;
		const unsigned int numTransitions = numLayers - 1u;
		W = new GpuBuffer<float>[numTransitions];
		bias = new GpuBuffer<float>[numTransitions];
		gW = new GpuBuffer<float>[numTransitions];
		gBias = new GpuBuffer<float>[numTransitions];
		a = new GpuBuffer<float>[numLayers];
		z = new GpuBuffer<float>[numLayers];
		delta = new GpuBuffer<float>[numLayers];
		eqL = new GpuBuffer<float>[numLayers];
		eqR = new GpuBuffer<float>[numLayers];
		gL = new GpuBuffer<float>[numLayers];
		gR = new GpuBuffer<float>[numLayers];
		gradA = new GpuBuffer<float>[numLayers];

		for (unsigned int t = 0u; t < numTransitions; ++t)
		{
			const size_t w = 4u * static_cast<size_t>(sizes[t + 1u]) * sizes[t];
			const size_t b = 4u * static_cast<size_t>(sizes[t + 1u]);
			if (!W[t].allocate(w) || !gW[t].allocate(w) || !bias[t].allocate(b) || !gBias[t].allocate(b))
				return false;
		}
		for (unsigned int l = 0u; l < numLayers; ++l)
		{
			const size_t count = 4u * static_cast<size_t>(rows) * sizes[l];
			if (!a[l].allocate(count) || !gradA[l].allocate(count))
				return false;
			if (l == 0u)
				continue;
			if (!z[l].allocate(count) || !delta[l].allocate(count))
				return false;
			if (so3 && (!eqL[l].allocate(count) || !eqR[l].allocate(count) ||
			            !gL[l].allocate(count) || !gR[l].allocate(count)))
				return false;
		}
		return true;
	}
};

GpuQnnState::GpuQnnState() : buf(0)
{
}

GpuQnnState::~GpuQnnState()
{
	delete buf;
}

bool GpuQnnState::matches(const unsigned int* qSizes, unsigned int numLayers, bool so3Bilinear, unsigned int batch) const
{
	if (!buf || buf->qSizes.size() != numLayers || buf->so3 != so3Bilinear || batch > buf->maxBatch)
		return false;
	for (unsigned int l = 0u; l < numLayers; ++l)
	{
		if (buf->qSizes[l] != qSizes[l])
			return false;
	}
	return true;
}

bool GpuQnnState::configure(const unsigned int* qSizes, unsigned int numLayers, bool so3Bilinear, unsigned int maxBatch)
{
	delete buf;
	buf = 0;
	// The device (and its canonical compute stream) must exist before any buffer.
	if (numLayers < 2u || maxBatch == 0u || !initDevice())
		return false;
	buf = new GpuQnnBuffers();
	if (!buf->allocate(qSizes, numLayers, so3Bilinear, maxBatch))
	{
		delete buf;
		buf = 0;
		return false;
	}
	return true;
}

bool GpuQnnState::forward(const float* const* W, const float* const* bias, const float* inputs,
                          unsigned int batch, const int* activations, float* outZ)
{
	if (!buf || batch == 0u || batch > buf->maxBatch)
		return false;
	const unsigned int numLayers = static_cast<unsigned int>(buf->qSizes.size());
	const unsigned int numTransitions = numLayers - 1u;
	buf->batch = batch;
	buf->activations.assign(activations, activations + numTransitions);

	cudaStream_t stream = computeStream();
	for (unsigned int t = 0u; t < numTransitions; ++t)
	{
		if (cudaMemcpyAsync(buf->W[t].data(), W[t], buf->W[t].bytes(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
		    cudaMemcpyAsync(buf->bias[t].data(), bias[t], buf->bias[t].bytes(), cudaMemcpyHostToDevice, stream) != cudaSuccess)
			return false;
	}
	const size_t inBytes = 4u * static_cast<size_t>(batch) * buf->qSizes[0] * sizeof(float);
	if (cudaMemcpyAsync(buf->a[0].data(), inputs, inBytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
		return false;
	for (unsigned int t = 0u; t < numTransitions; ++t)
	{
		const int qIn = static_cast<int>(buf->qSizes[t]);
		const int qOut = static_cast<int>(buf->qSizes[t + 1u]);
		const size_t count = static_cast<size_t>(batch) * buf->qSizes[t + 1u];
		if (buf->so3)
		{
			k_forward_so3<<<grid_for(count), QNN_BLOCK, 0, stream>>>(
			    buf->W[t].data(), buf->bias[t].data(), buf->a[t].data(),
			    buf->z[t + 1u].data(), buf->eqL[t + 1u].data(), buf->eqR[t + 1u].data(),
			    static_cast<int>(batch), qIn, qOut);
		}
		else
		{
			k_forward_standard<<<grid_for(count), QNN_BLOCK, 0, stream>>>(
			    buf->W[t].data(), buf->bias[t].data(), buf->a[t].data(), buf->z[t + 1u].data(),
			    static_cast<int>(batch), qIn, qOut);
		}
		if (!launch_ok())
			return false;
		if (activations[t] != QNN_DEVICE_ACT_NONE)
		{
			k_activate<<<grid_for(count), QNN_BLOCK, 0, stream>>>(
			    buf->z[t + 1u].data(), buf->a[t + 1u].data(), static_cast<int>(count), activations[t]);
			if (!launch_ok())
				return false;
		}
	}
	const size_t outBytes = 4u * static_cast<size_t>(batch) * buf->qSizes[numLayers - 1u] * sizeof(float);
	if (cudaMemcpyAsync(outZ, buf->z[numLayers - 1u].data(), outBytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
		return false;
	return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool GpuQnnState::backward(const float* outDelta, float gradClip, float* const* gW, float* const* gBias)
{
	if (!buf || buf->batch == 0u)
		return false;
	const unsigned int numLayers = static_cast<unsigned int>(buf->qSizes.size());
	const unsigned int numTransitions = numLayers - 1u;
	const int batch = static_cast<int>(buf->batch);

	cudaStream_t stream = computeStream();
	const size_t outDeltaBytes = 4u * static_cast<size_t>(buf->batch) * buf->qSizes[numLayers - 1u] * sizeof(float);
	if (cudaMemcpyAsync(buf->delta[numLayers - 1u].data(), outDelta, outDeltaBytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
		return false;
	for (int ti = static_cast<int>(numTransitions) - 1; ti >= 0; --ti)
	{
		const unsigned int t = static_cast<unsigned int>(ti);
		const int qIn = static_cast<int>(buf->qSizes[t]);
		const int qOut = static_cast<int>(buf->qSizes[t + 1u]);
		const size_t outCount = static_cast<size_t>(buf->batch) * buf->qSizes[t + 1u];
		const size_t inCount = static_cast<size_t>(buf->batch) * buf->qSizes[t];
		const size_t pairs = static_cast<size_t>(buf->qSizes[t + 1u]) * buf->qSizes[t];

		if (buf->so3)
		{
			k_so3_factor_grads<<<grid_for(outCount), QNN_BLOCK, 0, stream>>>(
			    buf->delta[t + 1u].data(), buf->eqL[t + 1u].data(), buf->eqR[t + 1u].data(),
			    buf->gL[t + 1u].data(), buf->gR[t + 1u].data(), static_cast<int>(outCount));
			k_weight_grads_so3<<<grid_for(pairs), QNN_BLOCK, 0, stream>>>(
			    buf->gL[t + 1u].data(), buf->gR[t + 1u].data(), buf->a[t].data(), buf->gW[t].data(), batch, qIn, qOut);
			k_bias_grads_so3<<<grid_for(buf->qSizes[t + 1u]), QNN_BLOCK, 0, stream>>>(
			    buf->gL[t + 1u].data(), buf->gR[t + 1u].data(), buf->delta[t + 1u].data(), buf->gBias[t].data(), batch, qOut);
			if (t > 0u)
			{
				k_input_grads_so3<<<grid_for(inCount), QNN_BLOCK, 0, stream>>>(
				    buf->W[t].data(), buf->gL[t + 1u].data(), buf->gR[t + 1u].data(), buf->gradA[t].data(), batch, qIn, qOut);
			}
		}
		else
		{
			k_weight_grads_standard<<<grid_for(pairs), QNN_BLOCK, 0, stream>>>(
			    buf->delta[t + 1u].data(), buf->a[t].data(), buf->gW[t].data(), batch, qIn, qOut);
			k_bias_grads_standard<<<grid_for(buf->qSizes[t + 1u]), QNN_BLOCK, 0, stream>>>(
			    buf->delta[t + 1u].data(), buf->gBias[t].data(), batch, qOut);
			if (t > 0u)
			{
				k_input_grads_standard<<<grid_for(inCount), QNN_BLOCK, 0, stream>>>(
				    buf->W[t].data(), buf->delta[t + 1u].data(), buf->gradA[t].data(), batch, qIn, qOut);
			}
		}
		if (!launch_ok())
			return false;

		if (t > 0u)
		{
			// Layer t was produced by transition t - 1 and its activation.
			k_activation_backward<<<grid_for(inCount), QNN_BLOCK, 0, stream>>>(
			    buf->z[t].data(), buf->a[t].data(), buf->gradA[t].data(), buf->delta[t].data(),
			    static_cast<int>(inCount), buf->activations[t - 1u], gradClip);
			if (!launch_ok())
				return false;
		}
		if (cudaMemcpyAsync(gW[t], buf->gW[t].data(), buf->gW[t].bytes(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
		    cudaMemcpyAsync(gBias[t], buf->gBias[t].data(), buf->gBias[t].bytes(), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
			return false;
	}
	return cudaStreamSynchronize(stream) == cudaSuccess;
}

} // namespace gpu
} // namespace glades

#endif // GLADES_HAVE_CUDA
