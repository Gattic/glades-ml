// Copyright 2026 Robert Carneiro, Derek Meer, Matthew Tabak, Eric Lujan
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#ifndef _QUATERNION_H
#define _QUATERNION_H

#include <cmath>
#include <limits>

namespace glades {

// 16-byte contiguous quaternion q = r + i*I + j*J + k*K in H.
// C++98-compatible header-only primitive for Quaternion Neural Networks (TYPE_QNN).
struct Quaternion
{
	float r;
	float i;
	float j;
	float k;

	Quaternion() : r(0.0f), i(0.0f), j(0.0f), k(0.0f) {}
	Quaternion(float r_, float i_, float j_, float k_) : r(r_), i(i_), j(j_), k(k_) {}

	static Quaternion zero()
	{
		return Quaternion(0.0f, 0.0f, 0.0f, 0.0f);
	}

	static Quaternion one()
	{
		return Quaternion(1.0f, 0.0f, 0.0f, 0.0f);
	}

	Quaternion conj() const
	{
		return Quaternion(r, -i, -j, -k);
	}

	float normSq() const
	{
		return (r * r) + (i * i) + (j * j) + (k * k);
	}

	float norm() const
	{
		return sqrtf(normSq());
	}

	Quaternion normalized(float eps = 1e-12f) const
	{
		const float n = norm();
		if (n <= eps)
			return zero();
		const float inv = 1.0f / n;
		return Quaternion(r * inv, i * inv, j * inv, k * inv);
	}

	float component(unsigned int lane) const
	{
		switch (lane)
		{
		case 0u: return r;
		case 1u: return i;
		case 2u: return j;
		case 3u: return k;
		default: return 0.0f;
		}
	}

	void setComponent(unsigned int lane, float v)
	{
		switch (lane)
		{
		case 0u: r = v; break;
		case 1u: i = v; break;
		case 2u: j = v; break;
		case 3u: k = v; break;
		default: break;
		}
	}

	static bool isFiniteScalar(float v)
	{
#if defined(__cplusplus) && __cplusplus >= 201103L
		return std::isfinite(v);
#else
		const float inf = std::numeric_limits<float>::infinity();
		return (v == v) && (v != inf) && (v != -inf);
#endif
	}

	bool isFinite() const
	{
		return isFiniteScalar(r) && isFiniteScalar(i) && isFiniteScalar(j) && isFiniteScalar(k);
	}

	static float dot(const Quaternion& a, const Quaternion& b)
	{
		return (a.r * b.r) + (a.i * b.i) + (a.j * b.j) + (a.k * b.k);
	}

	// Non-commutative Hamilton product: a (x) b.
	static Quaternion mul(const Quaternion& a, const Quaternion& b)
	{
		return Quaternion(
		    (a.r * b.r) - (a.i * b.i) - (a.j * b.j) - (a.k * b.k),
		    (a.r * b.i) + (a.i * b.r) + (a.j * b.k) - (a.k * b.j),
		    (a.r * b.j) - (a.i * b.k) + (a.j * b.r) + (a.k * b.i),
		    (a.r * b.k) + (a.i * b.j) - (a.j * b.i) + (a.k * b.r));
	}

	// Right-conjugated Hamilton product: a (x) b*.
	// Used for weight gradients: dL/dW = delta (x) a*.
	static Quaternion mulConjRight(const Quaternion& a, const Quaternion& b)
	{
		return Quaternion(
		    (a.r * b.r) + (a.i * b.i) + (a.j * b.j) + (a.k * b.k),
		    -(a.r * b.i) + (a.i * b.r) - (a.j * b.k) + (a.k * b.j),
		    -(a.r * b.j) + (a.i * b.k) + (a.j * b.r) - (a.k * b.i),
		    -(a.r * b.k) - (a.i * b.j) + (a.j * b.i) + (a.k * b.r));
	}

	// Left-conjugated Hamilton product: a* (x) b.
	// Used for backpropagating deltas: dL/da = sum_m W_m* (x) delta_m.
	static Quaternion mulConjLeft(const Quaternion& a, const Quaternion& b)
	{
		return Quaternion(
		    (a.r * b.r) + (a.i * b.i) + (a.j * b.j) + (a.k * b.k),
		    (a.r * b.i) - (a.i * b.r) - (a.j * b.k) + (a.k * b.j),
		    (a.r * b.j) + (a.i * b.k) - (a.j * b.r) - (a.k * b.i),
		    (a.r * b.k) - (a.i * b.j) + (a.j * b.i) - (a.k * b.r));
	}

	// SO(3) conjugation action by unit quaternion u: u (x) q (x) u*.
	// Leaves scalar part q.r invariant and rotates vector part (q.i, q.j, q.k) in R^3.
	static Quaternion conjugateAction(const Quaternion& uUnit, const Quaternion& q)
	{
		return mulConjRight(mul(uUnit, q), uUnit);
	}

	// Rotate a 3D vector encoded as a pure quaternion v = (0, vx, vy, vz) by unit quaternion qUnit.
	static Quaternion rotateVec(const Quaternion& qUnit, const Quaternion& vPure)
	{
		const Quaternion rotated = conjugateAction(qUnit, vPure);
		return Quaternion(0.0f, rotated.i, rotated.j, rotated.k);
	}

	// Singularity-free SO(3)-equivariant polar tanh activation:
	//   Phi(z) = (tanh(||z||) / ||z||) * z
	// Uses 4th-order Taylor expansion near ||z|| = 0 for C^inf smoothness.
	static Quaternion polarTanh(const Quaternion& z)
	{
		const float r2 = z.normSq();
		float scale = 1.0f;
		if (r2 < 1e-6f)
		{
			scale = 1.0f - (r2 / 3.0f) + ((2.0f / 15.0f) * r2 * r2);
		}
		else
		{
			const float r = sqrtf(r2);
			scale = tanhf(r) / r;
		}
		return Quaternion(z.r * scale, z.i * scale, z.j * scale, z.k * scale);
	}

	// Exact analytical vector-Jacobian product for polarTanh:
	//   dL/dz = s(r) * g + (s'(r) / r) * dot(g, z) * z
	// where s(r) = tanh(r)/r and s'(r)/r = (r * sech^2(r) - tanh(r)) / r^3.
	static Quaternion polarTanhBackward(const Quaternion& z, const Quaternion& gradA)
	{
		const float r2 = z.normSq();
		float s = 1.0f;
		float spOverR = -2.0f / 3.0f;
		if (r2 < 1e-6f)
		{
			s = 1.0f - (r2 / 3.0f) + ((2.0f / 15.0f) * r2 * r2);
			spOverR = -(2.0f / 3.0f) + ((8.0f / 15.0f) * r2);
		}
		else
		{
			const float r = sqrtf(r2);
			const float t = tanhf(r);
			const float sech2 = 1.0f - (t * t);
			s = t / r;
			spOverR = ((r * sech2) - t) / (r2 * r);
		}
		const float gz = dot(gradA, z);
		const float coeffZ = spOverR * gz;
		return Quaternion(
		    (s * gradA.r) + (coeffZ * z.r),
		    (s * gradA.i) + (coeffZ * z.i),
		    (s * gradA.j) + (coeffZ * z.j),
		    (s * gradA.k) + (coeffZ * z.k));
	}

	Quaternion operator-() const
	{
		return Quaternion(-r, -i, -j, -k);
	}

	Quaternion operator+(const Quaternion& rhs) const
	{
		return Quaternion(r + rhs.r, i + rhs.i, j + rhs.j, k + rhs.k);
	}

	Quaternion operator-(const Quaternion& rhs) const
	{
		return Quaternion(r - rhs.r, i - rhs.i, j - rhs.j, k - rhs.k);
	}

	Quaternion operator*(const Quaternion& rhs) const
	{
		return mul(*this, rhs);
	}

	Quaternion operator*(float s) const
	{
		return Quaternion(r * s, i * s, j * s, k * s);
	}

	Quaternion operator/(float s) const
	{
		const float inv = 1.0f / s;
		return Quaternion(r * inv, i * inv, j * inv, k * inv);
	}

	Quaternion& operator+=(const Quaternion& rhs)
	{
		r += rhs.r;
		i += rhs.i;
		j += rhs.j;
		k += rhs.k;
		return *this;
	}

	Quaternion& operator-=(const Quaternion& rhs)
	{
		r -= rhs.r;
		i -= rhs.i;
		j -= rhs.j;
		k -= rhs.k;
		return *this;
	}

	Quaternion& operator*=(float s)
	{
		r *= s;
		i *= s;
		j *= s;
		k *= s;
		return *this;
	}

	Quaternion& operator/=(float s)
	{
		const float inv = 1.0f / s;
		r *= inv;
		i *= inv;
		j *= inv;
		k *= inv;
		return *this;
	}
};

inline Quaternion operator*(float s, const Quaternion& q)
{
	return Quaternion(s * q.r, s * q.i, s * q.j, s * q.k);
}

// Shared boundary layout modes for mapping real-valued features/outputs <-> H.
enum QuaternionInputPackingMode
{
	// Pack up to 4 real input features per quaternion's (r, i, j, k) lanes
	// with zero-padding for trailing lanes: Q_in = ceil(D_real / 4).
	QUAT_PACK_GROUPS_OF_4 = 0,
	// Embed each real input feature into the real lane of its own quaternion:
	// x_f -> (x_f, 0, 0, 0), Q_in = D_real.
	QUAT_ONE_PER_FEATURE = 1
};

enum QuaternionOutputReadoutMode
{
	// One output quaternion per scalar output (Q_out = D_out); read/write .r.
	// Paired layer modes use one node per scalar output (Q_out = 2 * D_out) and
	// read the invariant scalar of the node's first quaternion.
	QUAT_READOUT_REAL_PART = 0,
	// Pack up to 4 scalar outputs into each output quaternion's (r, i, j, k) lanes:
	// Q_out = ceil(D_out / 4).
	QUAT_READOUT_SPLIT_COMPONENTS = 1,
	// Pack up to 3 scalar outputs into each output quaternion's imaginary (i, j, k)
	// lanes: Q_out = ceil(D_out / 3). The real lane is never read, so every output
	// triple is a pure 3D vector that rotates with the input under the
	// equivariant layer modes.
	QUAT_READOUT_VECTOR_PART = 2
};

enum QuaternionLayerMode
{
	// Standard dense left-Hamilton transition: z_m = b_m + sum_n W_{m,n} (x) a_n.
	QUAT_LAYER_STANDARD = 0,
	// Exact SO(3) conjugation-equivariant bilinear Hamilton transition:
	//   L_m = (b_m.r + sum_n W.r * a_n.r, sum_n W.i * a_n.vec)
	//   R_m = (b_m.i + sum_n W.j * a_n.r, sum_n W.k * a_n.vec)
	//   z_m = (b_m.j, 0, 0, 0) + L_m (x) R_m
	// Satisfies z_m(u a u*) = u z_m(a) u* identically for all unit quaternions u in S^3.
	QUAT_LAYER_SO3_EQUIVARIANT = 1,
	// Paired bilinear transitions: every node is two consecutive quaternions
	// (q1, q2) = q1 + iota q2 over a commutative ring (see qnn_ops.h).
	//
	// Dual quaternions (iota^2 = 0): q1 = (s_r, omega), q2 = (s_d, v). Features
	// transform under the adjoint action x -> sigma x sigma^-1 of a unit dual
	// quaternion sigma (twists, Plucker lines, poses under a frame change), and
	// the layer commutes with that action: SE(3)-equivariant.
	QUAT_LAYER_SE3_DUAL_EQUIVARIANT = 2,
	// Cl(3,0) multivectors (iota = central pseudoscalar, iota^2 = -1):
	// q1 = (scalar, bivector), q2 = (pseudoscalar, vector). Rotations conjugate
	// both parts and parity negates q2; the layer commutes with both:
	// O(3)-equivariant.
	QUAT_LAYER_CL3_EQUIVARIANT = 3
};

inline bool quaternionLayerModeIsPaired(unsigned int layerMode)
{
	return (layerMode == static_cast<unsigned int>(QUAT_LAYER_SE3_DUAL_EQUIVARIANT)) ||
	       (layerMode == static_cast<unsigned int>(QUAT_LAYER_CL3_EQUIVARIANT));
}

enum QuaternionActivationMode
{
	// Component-wise split scalar activation using NNInfo's activation type.
	QUAT_ACT_SPLIT = 0,
	// SO(3)-equivariant polar tanh on hidden layers: Phi(z) = (tanh(||z||)/||z||) * z.
	QUAT_ACT_POLAR_TANH = 1
};

// Hidden-layer normalization. Both rescale by a symmetry-invariant scalar, so
// they preserve the equivariance of the equivariant layer modes.
enum QuaternionNormMode
{
	QUAT_NORM_NONE = 0,
	// Rotor renormalization: project every hidden node onto the unit sphere.
	QUAT_NORM_ROTOR = 1,
	// Quaternion LayerNorm: divide a layer by the RMS of its node norms.
	QUAT_NORM_LAYER = 2
};

enum QuaternionTokenReadoutMode
{
	// Mean over valid tokens, then one output transition.
	QUAT_TOKEN_READOUT_POOLED_MEAN = 0,
	// One output transition per token; the real output row is the concatenation.
	QUAT_TOKEN_READOUT_PER_TOKEN = 1
};

// Test-time storage precision for the reduced-precision equivariance probe.
enum QuaternionEvalPrecision
{
	QUAT_EVAL_FP32 = 0,
	QUAT_EVAL_BF16 = 1,
	QUAT_EVAL_FP16 = 2
};

inline unsigned int quaternionInputCount(unsigned int realFeatureCount, QuaternionInputPackingMode packing)
{
	if (realFeatureCount == 0u)
		return 0u;
	return (packing == QUAT_PACK_GROUPS_OF_4) ? ((realFeatureCount + 3u) / 4u) : realFeatureCount;
}

inline unsigned int quaternionOutputCount(unsigned int realOutputCount, QuaternionOutputReadoutMode readout)
{
	if (realOutputCount == 0u)
		return 0u;
	if (readout == QUAT_READOUT_SPLIT_COMPONENTS)
		return (realOutputCount + 3u) / 4u;
	if (readout == QUAT_READOUT_VECTOR_PART)
		return (realOutputCount + 2u) / 3u;
	return realOutputCount;
}

// Location of real output k inside the output quaternions for a readout mode.
inline void quaternionReadoutSlot(unsigned int k,
                                  QuaternionOutputReadoutMode readout,
                                  unsigned int& qIdx,
                                  unsigned int& lane)
{
	if (readout == QUAT_READOUT_SPLIT_COMPONENTS)
	{
		qIdx = k / 4u;
		lane = k % 4u;
	}
	else if (readout == QUAT_READOUT_VECTOR_PART)
	{
		qIdx = k / 3u;
		lane = 1u + (k % 3u);
	}
	else
	{
		qIdx = k;
		lane = 0u;
	}
}

inline void encodeRealToQuaternions(const float* src,
                                    unsigned int srcSize,
                                    unsigned int realFeatureCount,
                                    QuaternionInputPackingMode packing,
                                    Quaternion* dst,
                                    unsigned int qIn)
{
	if (!dst)
		return;
	for (unsigned int q = 0u; q < qIn; ++q)
		dst[q] = Quaternion::zero();

	if (packing == QUAT_PACK_GROUPS_OF_4)
	{
		for (unsigned int f = 0u; f < realFeatureCount; ++f)
		{
			const unsigned int qIdx = f / 4u;
			if (qIdx >= qIn)
				break;
			const float x = (src && (f < srcSize)) ? src[f] : 0.0f;
			dst[qIdx].setComponent(f % 4u, x);
		}
	}
	else
	{
		for (unsigned int f = 0u; f < realFeatureCount && f < qIn; ++f)
		{
			const float x = (src && (f < srcSize)) ? src[f] : 0.0f;
			dst[f] = Quaternion(x, 0.0f, 0.0f, 0.0f);
		}
	}
}

inline void encodeTargetsToQuaternions(const float* src,
                                       unsigned int srcSize,
                                       unsigned int realOutCount,
                                       QuaternionOutputReadoutMode readout,
                                       Quaternion* dst,
                                       unsigned int qOut)
{
	if (!dst)
		return;
	for (unsigned int q = 0u; q < qOut; ++q)
		dst[q] = Quaternion::zero();

	if (readout == QUAT_READOUT_SPLIT_COMPONENTS)
	{
		for (unsigned int k = 0u; k < realOutCount; ++k)
		{
			const unsigned int qIdx = k / 4u;
			if (qIdx >= qOut)
				break;
			const float y = (src && (k < srcSize)) ? src[k] : 0.0f;
			dst[qIdx].setComponent(k % 4u, y);
		}
	}
	else if (readout == QUAT_READOUT_VECTOR_PART)
	{
		for (unsigned int k = 0u; k < realOutCount; ++k)
		{
			const unsigned int qIdx = k / 3u;
			if (qIdx >= qOut)
				break;
			const float y = (src && (k < srcSize)) ? src[k] : 0.0f;
			dst[qIdx].setComponent(1u + (k % 3u), y);
		}
	}
	else
	{
		for (unsigned int k = 0u; k < realOutCount && k < qOut; ++k)
		{
			const float y = (src && (k < srcSize)) ? src[k] : 0.0f;
			dst[k] = Quaternion(y, 0.0f, 0.0f, 0.0f);
		}
	}
}

inline void decodeQuaternionsToReal(const Quaternion* src,
                                    unsigned int qOut,
                                    QuaternionOutputReadoutMode readout,
                                    float* dst,
                                    unsigned int realOutCount)
{
	if (!dst)
		return;
	if (readout == QUAT_READOUT_SPLIT_COMPONENTS)
	{
		for (unsigned int k = 0u; k < realOutCount; ++k)
		{
			const unsigned int qIdx = k / 4u;
			dst[k] = (src && qIdx < qOut) ? src[qIdx].component(k % 4u) : 0.0f;
		}
	}
	else if (readout == QUAT_READOUT_VECTOR_PART)
	{
		for (unsigned int k = 0u; k < realOutCount; ++k)
		{
			const unsigned int qIdx = k / 3u;
			dst[k] = (src && qIdx < qOut) ? src[qIdx].component(1u + (k % 3u)) : 0.0f;
		}
	}
	else
	{
		for (unsigned int k = 0u; k < realOutCount; ++k)
			dst[k] = (src && k < qOut) ? src[k].r : 0.0f;
	}
}

} // namespace glades

#endif
