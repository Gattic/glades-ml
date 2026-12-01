// CUDA batch path for dense Quaternion Neural Networks (TYPE_QNN).
//
// One minibatch is evaluated on the device per call pair:
//   forward():  upload parameters + encoded inputs, run every transition and
//               hidden activation, download the output pre-activations.
//   backward(): upload dL/dz of the output layer, run the backward pass,
//               download the parameter gradients summed over the batch.
// The loss, readout, output activation and the optimizer stay on the host
// (sgd_qnn.cpp), so the device path cannot drift from the CPU definition of
// the objective. Supported: LAYER_STANDARD and LAYER_SO3_EQUIVARIANT with
// split-tanh or polar-tanh hidden activations.
#pragma once

#include <cstddef>

namespace glades {
namespace gpu {

// Hidden activation applied after a transition on the device.
enum QnnDeviceActivation
{
	QNN_DEVICE_ACT_NONE = 0,       // output transition: the host applies the activation
	QNN_DEVICE_ACT_SPLIT_TANH = 1, // component-wise tanh
	QNN_DEVICE_ACT_POLAR_TANH = 2  // tanh(|z|) / |z| * z
};

#ifdef GLADES_HAVE_CUDA

struct GpuQnnBuffers;

class GpuQnnState
{
public:
	GpuQnnState();
	~GpuQnnState();

	// qSizes: quaternion layer widths [Q_in, H_1, ..., Q_out]. so3Bilinear
	// selects the SO(3)-equivariant bilinear transition for every layer.
	bool configure(const unsigned int* qSizes, unsigned int numLayers, bool so3Bilinear, unsigned int maxBatch);
	bool matches(const unsigned int* qSizes, unsigned int numLayers, bool so3Bilinear, unsigned int batch) const;

	// W[t]: [qOut][qIn][4], bias[t]: [qOut][4], inputs: [batch][Q_in][4],
	// activations[t]: QnnDeviceActivation, outZ: [batch][Q_out][4].
	bool forward(const float* const* W, const float* const* bias, const float* inputs,
	             unsigned int batch, const int* activations, float* outZ);

	// outDelta: [batch][Q_out][4] dL/dz of the output layer. gradClip is the
	// per-element clip of the hidden deltas (0 disables), as on the CPU path.
	// gW[t] / gBias[t] receive gradients summed over the batch.
	bool backward(const float* outDelta, float gradClip, float* const* gW, float* const* gBias);

private:
	GpuQnnBuffers* buf;

	GpuQnnState(const GpuQnnState&);
	GpuQnnState& operator=(const GpuQnnState&);
};

#else // !GLADES_HAVE_CUDA

class GpuQnnState
{
public:
	bool configure(const unsigned int*, unsigned int, bool, unsigned int) { return false; }
	bool matches(const unsigned int*, unsigned int, bool, unsigned int) const { return false; }
	bool forward(const float* const*, const float* const*, const float*, unsigned int, const int*, float*) { return false; }
	bool backward(const float*, float, float* const*, float* const*) { return false; }
};

#endif // GLADES_HAVE_CUDA

} // namespace gpu
} // namespace glades
