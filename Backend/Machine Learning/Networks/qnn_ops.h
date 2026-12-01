// Host reference kernels for Quaternion Neural Networks (TYPE_QNN).
//
// Every kernel is a pure function over raw quaternion arrays with an exact
// analytical backward. sgd_qnn.cpp composes them; unit tests and the benchmark
// harness use the algebra helpers directly. C++98-compatible, header-only.
//
// Conventions
//   - Gradients use the Euclidean inner product on the real components, so
//     d<g, L (x) R> = <g (x) R*, dL> + <L* (x) g, dR>.
//   - Weight-gradient and input-gradient arguments are accumulated (+=).
//   - "Paired" kernels treat two consecutive quaternions (q1, q2) as one node
//     q1 + iota q2 over a commutative ring with iota^2 = sigma.
#ifndef _GQNN_OPS_H
#define _GQNN_OPS_H

#include "../GMath/quaternion.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace glades {
namespace qnn_ops {

// ---------------------------------------------------------------------------
// Standard dense Hamilton transition: z_m = b_m + sum_n W_{m,n} (x) a_n
// ---------------------------------------------------------------------------

// `bias` may be NULL (bias-free projection).
inline Quaternion standardForwardNode(const Quaternion* Wrow,
                                      const Quaternion* bias,
                                      const Quaternion* aIn,
                                      unsigned int qIn)
{
	Quaternion zq = bias ? *bias : Quaternion::zero();
	for (unsigned int n = 0u; n < qIn; ++n)
		zq += Quaternion::mul(Wrow[n], aIn[n]);
	return zq;
}

// `gBias` may be NULL.
inline void standardBackward(const Quaternion* W,
                             Quaternion* gW,
                             Quaternion* gBias,
                             unsigned int qIn,
                             unsigned int qOut,
                             const Quaternion* aIn,
                             const Quaternion* delta,
                             Quaternion* gradA)
{
	for (unsigned int m = 0u; m < qOut; ++m)
	{
		const Quaternion& d = delta[m];
		if (gBias)
			gBias[m] += d;

		const size_t rowOff = static_cast<size_t>(m) * static_cast<size_t>(qIn);
		for (unsigned int n = 0u; n < qIn; ++n)
		{
			const Quaternion& w = W[rowOff + n];
			gW[rowOff + n] += Quaternion::mulConjRight(d, aIn[n]);
			gradA[n] += Quaternion::mulConjLeft(w, d);
		}
	}
}

// ---------------------------------------------------------------------------
// SO(3)-equivariant bilinear Hamilton transition
//   L_m = (b.r + sum_n W.r a_n.r, sum_n W.i a_n.vec)
//   R_m = (b.i + sum_n W.j a_n.r, sum_n W.k a_n.vec)
//   z_m = (b.j, 0, 0, 0) + L_m (x) R_m
// ---------------------------------------------------------------------------

inline Quaternion so3ForwardNode(const Quaternion* Wrow,
                                 const Quaternion& bm,
                                 const Quaternion* aIn,
                                 unsigned int qIn,
                                 Quaternion& outL,
                                 Quaternion& outR)
{
	Quaternion lm(bm.r, 0.0f, 0.0f, 0.0f);
	Quaternion rm(bm.i, 0.0f, 0.0f, 0.0f);
	for (unsigned int n = 0u; n < qIn; ++n)
	{
		const Quaternion& w = Wrow[n];
		const Quaternion& an = aIn[n];
		lm.r += w.r * an.r;
		lm.i += w.i * an.i;
		lm.j += w.i * an.j;
		lm.k += w.i * an.k;
		rm.r += w.j * an.r;
		rm.i += w.k * an.i;
		rm.j += w.k * an.j;
		rm.k += w.k * an.k;
	}
	outL = lm;
	outR = rm;
	Quaternion zq = Quaternion::mul(lm, rm);
	zq.r += bm.j;
	return zq;
}

inline void so3Backward(const Quaternion* W,
                        Quaternion* gW,
                        Quaternion* gBias,
                        unsigned int qIn,
                        unsigned int qOut,
                        const Quaternion* aIn,
                        const Quaternion* delta,
                        const Quaternion* eqL,
                        const Quaternion* eqR,
                        Quaternion* gradA)
{
	for (unsigned int m = 0u; m < qOut; ++m)
	{
		const Quaternion& d = delta[m];
		const Quaternion gL = Quaternion::mulConjRight(d, eqR[m]);
		const Quaternion gR = Quaternion::mulConjLeft(eqL[m], d);

		if (gBias)
		{
			gBias[m].r += gL.r;
			gBias[m].i += gR.r;
			gBias[m].j += d.r;
		}

		const size_t rowOff = static_cast<size_t>(m) * static_cast<size_t>(qIn);
		for (unsigned int n = 0u; n < qIn; ++n)
		{
			const Quaternion& w = W[rowOff + n];
			const Quaternion& an = aIn[n];

			gW[rowOff + n].r += gL.r * an.r;
			gW[rowOff + n].i += (gL.i * an.i) + (gL.j * an.j) + (gL.k * an.k);
			gW[rowOff + n].j += gR.r * an.r;
			gW[rowOff + n].k += (gR.i * an.i) + (gR.j * an.j) + (gR.k * an.k);

			gradA[n].r += (w.r * gL.r) + (w.j * gR.r);
			gradA[n].i += (w.i * gL.i) + (w.k * gR.i);
			gradA[n].j += (w.i * gL.j) + (w.k * gR.j);
			gradA[n].k += (w.i * gL.k) + (w.k * gR.k);
		}
	}
}

// ---------------------------------------------------------------------------
// SO(3)-equivariant linear map (attention projections in equivariant mode)
//   p_m = sum_n (W.r a_n.r, W.i a_n.vec)
// ---------------------------------------------------------------------------

inline Quaternion so3LinearForwardNode(const Quaternion* Wrow,
                                       const Quaternion* aIn,
                                       unsigned int qIn)
{
	Quaternion p;
	for (unsigned int n = 0u; n < qIn; ++n)
	{
		const Quaternion& w = Wrow[n];
		const Quaternion& an = aIn[n];
		p.r += w.r * an.r;
		p.i += w.i * an.i;
		p.j += w.i * an.j;
		p.k += w.i * an.k;
	}
	return p;
}

inline void so3LinearBackward(const Quaternion* W,
                              Quaternion* gW,
                              unsigned int qIn,
                              unsigned int qOut,
                              const Quaternion* aIn,
                              const Quaternion* delta,
                              Quaternion* gradA)
{
	for (unsigned int m = 0u; m < qOut; ++m)
	{
		const Quaternion& d = delta[m];
		const size_t rowOff = static_cast<size_t>(m) * static_cast<size_t>(qIn);
		for (unsigned int n = 0u; n < qIn; ++n)
		{
			const Quaternion& w = W[rowOff + n];
			const Quaternion& an = aIn[n];
			gW[rowOff + n].r += d.r * an.r;
			gW[rowOff + n].i += (d.i * an.i) + (d.j * an.j) + (d.k * an.k);
			gradA[n].r += w.r * d.r;
			gradA[n].i += w.i * d.i;
			gradA[n].j += w.i * d.j;
			gradA[n].k += w.i * d.k;
		}
	}
}

// ---------------------------------------------------------------------------
// Paired hypercomplex algebras: x = x1 + iota x2, iota^2 = sigma
// ---------------------------------------------------------------------------

struct PairRule
{
	// iota^2: 0 for dual quaternions, -1 for Cl(3,0).
	float sigma;
	// Equivariant linear coupling per grade g in {scalar, vector}:
	//   dual  (dualCoupling): out1.g = alpha_g in1.g,  out2.g = alpha_g in2.g + gamma_g in1.g
	//   Cl3  (!dualCoupling): out1.g = alpha_g in1.g,  out2.g = beta_g in2.g
	// with (alpha_s, alpha_v, gamma_s|beta_s, gamma_v|beta_v) = W.(r, i, j, k).
	bool dualCoupling;
	// Weight of |x2|^2 in the invariant norm |x1|^2 + kappa |x2|^2.
	float kappa;
};

inline PairRule pairRuleForLayerMode(unsigned int layerMode)
{
	PairRule rule;
	if (layerMode == static_cast<unsigned int>(QUAT_LAYER_SE3_DUAL_EQUIVARIANT))
	{
		// The dual part of an adjoint-transformed twist depends on the
		// translation, so only the real part enters the invariant norm.
		rule.sigma = 0.0f;
		rule.dualCoupling = true;
		rule.kappa = 0.0f;
	}
	else
	{
		rule.sigma = -1.0f;
		rule.dualCoupling = false;
		rule.kappa = 1.0f;
	}
	return rule;
}

// (a1 + iota a2) (b1 + iota b2) = (a1 b1 + sigma a2 b2) + iota (a1 b2 + a2 b1)
inline void pairMul(const Quaternion& a1, const Quaternion& a2,
                    const Quaternion& b1, const Quaternion& b2,
                    float sigma,
                    Quaternion& o1, Quaternion& o2)
{
	o1 = Quaternion::mul(a1, b1) + (Quaternion::mul(a2, b2) * sigma);
	o2 = Quaternion::mul(a1, b2) + Quaternion::mul(a2, b1);
}

// Adjoint action of the unit dual quaternion sigma = (u, 0.5 t u) on x:
// x -> sigma x sigma^-1 with sigma^-1 = (u*, (0.5 t u)*).
// Scalars are fixed; (omega, v) -> (R omega, R v + t x R omega).
inline void dualAdjoint(const Quaternion& uUnit, const Quaternion& tPure,
                        const Quaternion& x1, const Quaternion& x2,
                        Quaternion& o1, Quaternion& o2)
{
	const Quaternion s1 = uUnit;
	const Quaternion s2 = Quaternion::mul(tPure, uUnit) * 0.5f;
	Quaternion m1, m2;
	pairMul(s1, s2, x1, x2, 0.0f, m1, m2);
	pairMul(m1, m2, s1.conj(), s2.conj(), 0.0f, o1, o2);
}

// O(3) action on a Cl(3,0) multivector: rotor conjugation of both parts and,
// for improper elements, the grade involution (negate the odd part q2).
inline void cl3Action(const Quaternion& uUnit, bool improper,
                      const Quaternion& x1, const Quaternion& x2,
                      Quaternion& o1, Quaternion& o2)
{
	o1 = Quaternion::conjugateAction(uUnit, x1);
	o2 = Quaternion::conjugateAction(uUnit, x2);
	if (improper)
		o2 = -o2;
}

inline float dot3(const Quaternion& a, const Quaternion& b)
{
	return (a.i * b.i) + (a.j * b.j) + (a.k * b.k);
}

inline void pairApplyMap(const Quaternion& w, bool dualCoupling,
                         const Quaternion& a1, const Quaternion& a2,
                         Quaternion& o1, Quaternion& o2)
{
	o1.r += w.r * a1.r;
	o1.i += w.i * a1.i;
	o1.j += w.i * a1.j;
	o1.k += w.i * a1.k;
	if (dualCoupling)
	{
		o2.r += (w.r * a2.r) + (w.j * a1.r);
		o2.i += (w.i * a2.i) + (w.k * a1.i);
		o2.j += (w.i * a2.j) + (w.k * a1.j);
		o2.k += (w.i * a2.k) + (w.k * a1.k);
	}
	else
	{
		o2.r += w.j * a2.r;
		o2.i += w.k * a2.i;
		o2.j += w.k * a2.j;
		o2.k += w.k * a2.k;
	}
}

inline void pairApplyMapBackward(const Quaternion& w, Quaternion& gw, bool dualCoupling,
                                 const Quaternion& a1, const Quaternion& a2,
                                 const Quaternion& g1, const Quaternion& g2,
                                 Quaternion& ga1, Quaternion& ga2)
{
	if (dualCoupling)
	{
		gw.r += (g1.r * a1.r) + (g2.r * a2.r);
		gw.i += dot3(g1, a1) + dot3(g2, a2);
		gw.j += g2.r * a1.r;
		gw.k += dot3(g2, a1);

		ga1.r += (w.r * g1.r) + (w.j * g2.r);
		ga1.i += (w.i * g1.i) + (w.k * g2.i);
		ga1.j += (w.i * g1.j) + (w.k * g2.j);
		ga1.k += (w.i * g1.k) + (w.k * g2.k);
		ga2.r += w.r * g2.r;
		ga2.i += w.i * g2.i;
		ga2.j += w.i * g2.j;
		ga2.k += w.i * g2.k;
	}
	else
	{
		gw.r += g1.r * a1.r;
		gw.i += dot3(g1, a1);
		gw.j += g2.r * a2.r;
		gw.k += dot3(g2, a2);

		ga1.r += w.r * g1.r;
		ga1.i += w.i * g1.i;
		ga1.j += w.i * g1.j;
		ga1.k += w.i * g1.k;
		ga2.r += w.j * g2.r;
		ga2.i += w.k * g2.i;
		ga2.j += w.k * g2.j;
		ga2.k += w.k * g2.k;
	}
}

// Paired equivariant bilinear transition for one output node (two quaternions).
//   L = bL + sum_n mapL_n(a_n),  R = bR + sum_n mapR_n(a_n),  z = bz + L R
// Wnode holds (left map, right map) for every input node: 2 * (qIn / 2) quaternions.
// Biases are invariant scalars: bias1 = (L1.r, R1.r, z1.r, mu) and, for dual
// quaternions only, bias2 = (L2.r, R2.r, z2.r, -). The Cl(3,0) part-2 scalar is
// the parity-odd pseudoscalar and therefore has no bias.
//
// Dual quaternions only: z1.r += mu * z2.r. Both scalars are invariant under
// the adjoint action, but dual-number arithmetic never lets a dual part reach
// a real part; mu lets translation-dependent invariants (reciprocal products,
// pitches) enter the real scalar channel.
inline void pairForwardNode(const Quaternion* Wnode,
                            const Quaternion& bias1,
                            const Quaternion& bias2,
                            const PairRule& rule,
                            const Quaternion* aIn,
                            unsigned int qIn,
                            Quaternion* outL,
                            Quaternion* outR,
                            Quaternion* outZ)
{
	Quaternion l1(bias1.r, 0.0f, 0.0f, 0.0f);
	Quaternion r1(bias1.i, 0.0f, 0.0f, 0.0f);
	Quaternion l2(rule.dualCoupling ? bias2.r : 0.0f, 0.0f, 0.0f, 0.0f);
	Quaternion r2(rule.dualCoupling ? bias2.i : 0.0f, 0.0f, 0.0f, 0.0f);

	const unsigned int nodesIn = qIn / 2u;
	for (unsigned int n = 0u; n < nodesIn; ++n)
	{
		const Quaternion& a1 = aIn[2u * n];
		const Quaternion& a2 = aIn[2u * n + 1u];
		pairApplyMap(Wnode[2u * n], rule.dualCoupling, a1, a2, l1, l2);
		pairApplyMap(Wnode[2u * n + 1u], rule.dualCoupling, a1, a2, r1, r2);
	}

	outL[0] = l1;
	outL[1] = l2;
	outR[0] = r1;
	outR[1] = r2;
	pairMul(l1, l2, r1, r2, rule.sigma, outZ[0], outZ[1]);
	outZ[0].r += bias1.j;
	if (rule.dualCoupling)
	{
		outZ[1].r += bias2.j;
		outZ[0].r += bias1.k * outZ[1].r;
	}
}

// `bias` and `z` are the transition biases and the pre-activations produced by
// pairForwardNode for this row.
inline void pairBackward(const Quaternion* W,
                         Quaternion* gW,
                         const Quaternion* bias,
                         Quaternion* gBias,
                         const PairRule& rule,
                         unsigned int qIn,
                         unsigned int qOut,
                         const Quaternion* aIn,
                         const Quaternion* z,
                         const Quaternion* delta,
                         const Quaternion* eqL,
                         const Quaternion* eqR,
                         Quaternion* gradA)
{
	const unsigned int nodesIn = qIn / 2u;
	const unsigned int nodesOut = qOut / 2u;
	for (unsigned int m = 0u; m < nodesOut; ++m)
	{
		const Quaternion& d1 = delta[2u * m];
		Quaternion d2 = delta[2u * m + 1u];
		if (rule.dualCoupling)
		{
			// z1.r += mu * z2.r
			gBias[2u * m].k += d1.r * z[2u * m + 1u].r;
			d2.r += bias[2u * m].k * d1.r;
		}
		const Quaternion& l1 = eqL[2u * m];
		const Quaternion& l2 = eqL[2u * m + 1u];
		const Quaternion& r1 = eqR[2u * m];
		const Quaternion& r2 = eqR[2u * m + 1u];

		const Quaternion gL1 = Quaternion::mulConjRight(d1, r1) + Quaternion::mulConjRight(d2, r2);
		const Quaternion gL2 = (Quaternion::mulConjRight(d1, r2) * rule.sigma) + Quaternion::mulConjRight(d2, r1);
		const Quaternion gR1 = Quaternion::mulConjLeft(l1, d1) + Quaternion::mulConjLeft(l2, d2);
		const Quaternion gR2 = (Quaternion::mulConjLeft(l2, d1) * rule.sigma) + Quaternion::mulConjLeft(l1, d2);

		gBias[2u * m].r += gL1.r;
		gBias[2u * m].i += gR1.r;
		gBias[2u * m].j += d1.r;
		if (rule.dualCoupling)
		{
			gBias[2u * m + 1u].r += gL2.r;
			gBias[2u * m + 1u].i += gR2.r;
			gBias[2u * m + 1u].j += d2.r;
		}

		const size_t rowOff = static_cast<size_t>(m) * static_cast<size_t>(nodesIn) * 2u;
		for (unsigned int n = 0u; n < nodesIn; ++n)
		{
			const Quaternion& a1 = aIn[2u * n];
			const Quaternion& a2 = aIn[2u * n + 1u];
			pairApplyMapBackward(W[rowOff + 2u * n], gW[rowOff + 2u * n], rule.dualCoupling,
			                     a1, a2, gL1, gL2, gradA[2u * n], gradA[2u * n + 1u]);
			pairApplyMapBackward(W[rowOff + 2u * n + 1u], gW[rowOff + 2u * n + 1u], rule.dualCoupling,
			                     a1, a2, gR1, gR2, gradA[2u * n], gradA[2u * n + 1u]);
		}
	}
}

// Polar tanh scale s(n) = tanh(n)/n and s'(n)/n as functions of n^2, with a
// Taylor expansion near 0 (same expansion as Quaternion::polarTanh).
inline void polarTanhScale(float r2, float& s, float& spOverR)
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
		const float sech2 = 1.0f - (t * t);
		s = t / r;
		spOverR = ((r * sech2) - t) / (r2 * r);
	}
}

// Polar tanh on a paired node: both parts are scaled by tanh(n)/n with the
// invariant norm n^2 = |z1|^2 + kappa |z2|^2.
inline void pairPolarTanh(const Quaternion& z1, const Quaternion& z2, float kappa,
                          Quaternion& a1, Quaternion& a2)
{
	float s = 1.0f;
	float spOverR = 0.0f;
	polarTanhScale(z1.normSq() + (kappa * z2.normSq()), s, spOverR);
	a1 = z1 * s;
	a2 = z2 * s;
}

inline void pairPolarTanhBackward(const Quaternion& z1, const Quaternion& z2, float kappa,
                                  const Quaternion& g1, const Quaternion& g2,
                                  Quaternion& d1, Quaternion& d2)
{
	float s = 1.0f;
	float spOverR = 0.0f;
	polarTanhScale(z1.normSq() + (kappa * z2.normSq()), s, spOverR);
	const float coeff = spOverR * (Quaternion::dot(g1, z1) + Quaternion::dot(g2, z2));
	d1 = (g1 * s) + (z1 * coeff);
	d2 = (g2 * s) + (z2 * (coeff * kappa));
}

// ---------------------------------------------------------------------------
// Invariant-norm normalization
//   out_q = s h_q,  s = 1 / sqrt(c * sum_q kappa_q |h_q|^2 + eps)
// kappa_q is 1, except `kappa` on the second quaternion of each pair.
// Rotor renormalization: one group per node, c = 1.
// Quaternion LayerNorm: one group per layer, c = 1 / nodes.
// ---------------------------------------------------------------------------

inline float groupNormEps()
{
	return 1e-8f;
}

inline float weightedNormSq(const Quaternion* h, unsigned int count, bool paired, float kappa)
{
	float sum = 0.0f;
	for (unsigned int q = 0u; q < count; ++q)
	{
		const float n2 = h[q].normSq();
		sum += (paired && ((q & 1u) == 1u)) ? (kappa * n2) : n2;
	}
	return sum;
}

inline void groupNormForward(const Quaternion* h, Quaternion* out, unsigned int count,
                             float c, bool paired, float kappa)
{
	const float s = 1.0f / sqrtf((c * weightedNormSq(h, count, paired, kappa)) + groupNormEps());
	for (unsigned int q = 0u; q < count; ++q)
		out[q] = h[q] * s;
}

// gh may alias g.
inline void groupNormBackward(const Quaternion* h, const Quaternion* g, Quaternion* gh,
                              unsigned int count, float c, bool paired, float kappa)
{
	const float s = 1.0f / sqrtf((c * weightedNormSq(h, count, paired, kappa)) + groupNormEps());
	float gDotH = 0.0f;
	for (unsigned int q = 0u; q < count; ++q)
		gDotH += Quaternion::dot(g[q], h[q]);
	const float coeff = s * s * s * c * gDotH;
	for (unsigned int q = 0u; q < count; ++q)
	{
		const float kq = (paired && ((q & 1u) == 1u)) ? kappa : 1.0f;
		gh[q] = (g[q] * s) - (h[q] * (coeff * kq));
	}
}

// Applies the configured normalization to one token's `width` quaternions.
inline void normalizeToken(const Quaternion* h, Quaternion* out, unsigned int width,
                           unsigned int normMode, bool paired, float kappa)
{
	const unsigned int nodeQuats = paired ? 2u : 1u;
	if (normMode == static_cast<unsigned int>(QUAT_NORM_ROTOR))
	{
		for (unsigned int q = 0u; q + nodeQuats <= width; q += nodeQuats)
			groupNormForward(h + q, out + q, nodeQuats, 1.0f, paired, kappa);
	}
	else
	{
		const float c = 1.0f / static_cast<float>(width / nodeQuats);
		groupNormForward(h, out, width, c, paired, kappa);
	}
}

inline void normalizeTokenBackward(const Quaternion* h, const Quaternion* g, Quaternion* gh,
                                   unsigned int width, unsigned int normMode, bool paired, float kappa)
{
	const unsigned int nodeQuats = paired ? 2u : 1u;
	if (normMode == static_cast<unsigned int>(QUAT_NORM_ROTOR))
	{
		for (unsigned int q = 0u; q + nodeQuats <= width; q += nodeQuats)
			groupNormBackward(h + q, g + q, gh + q, nodeQuats, 1.0f, paired, kappa);
	}
	else
	{
		const float c = 1.0f / static_cast<float>(width / nodeQuats);
		groupNormBackward(h, g, gh, width, c, paired, kappa);
	}
}

// ---------------------------------------------------------------------------
// Quaternion self-attention over tokens
//   Q_n = P_q x_n, K_n = P_k x_n, V_n = P_v x_n       (bias-free projections)
//   s_nm = Re(sum_c Q_n^c (x) conj(K_m^c)) / sqrt(width)
//   out_n = x_n + sum_m softmax_m(s_nm) V_m
// Projections are Hamilton products (standard) or grade-scalar maps
// (equivariant). The score is the R^4 inner product, which the conjugation
// action preserves, so the equivariant variant is exactly SO(3)-equivariant.
// Invalid (padding) tokens neither attend nor are attended to.
// ---------------------------------------------------------------------------

inline void attentionProject(const Quaternion* W, bool equivariant,
                             const Quaternion* x, Quaternion* out, unsigned int width)
{
	for (unsigned int m = 0u; m < width; ++m)
	{
		const Quaternion* row = W + (static_cast<size_t>(m) * static_cast<size_t>(width));
		out[m] = equivariant ? so3LinearForwardNode(row, x, width)
		                     : standardForwardNode(row, NULL, x, width);
	}
}

inline void attentionProjectBackward(const Quaternion* W, Quaternion* gW, bool equivariant,
                                     const Quaternion* x, const Quaternion* gOut,
                                     Quaternion* gX, unsigned int width)
{
	if (equivariant)
		so3LinearBackward(W, gW, width, width, x, gOut, gX);
	else
		standardBackward(W, gW, NULL, width, width, x, gOut, gX);
}

inline void attentionForward(const Quaternion* Wq, const Quaternion* Wk, const Quaternion* Wv,
                             bool equivariant,
                             unsigned int tokens, unsigned int width,
                             const Quaternion* X, const unsigned char* valid,
                             Quaternion* Q, Quaternion* K, Quaternion* V, float* alpha,
                             Quaternion* out)
{
	const float invSqrtW = 1.0f / sqrtf(static_cast<float>(width));
	for (unsigned int n = 0u; n < tokens; ++n)
	{
		const size_t off = static_cast<size_t>(n) * static_cast<size_t>(width);
		if (!valid[n])
		{
			for (unsigned int c = 0u; c < width; ++c)
			{
				Q[off + c] = Quaternion::zero();
				K[off + c] = Quaternion::zero();
				V[off + c] = Quaternion::zero();
			}
			continue;
		}
		attentionProject(Wq, equivariant, X + off, Q + off, width);
		attentionProject(Wk, equivariant, X + off, K + off, width);
		attentionProject(Wv, equivariant, X + off, V + off, width);
	}

	for (unsigned int n = 0u; n < tokens; ++n)
	{
		const size_t offN = static_cast<size_t>(n) * static_cast<size_t>(width);
		float* row = alpha + (static_cast<size_t>(n) * static_cast<size_t>(tokens));
		if (!valid[n])
		{
			for (unsigned int m = 0u; m < tokens; ++m)
				row[m] = 0.0f;
			for (unsigned int c = 0u; c < width; ++c)
				out[offN + c] = Quaternion::zero();
			continue;
		}

		float maxScore = 0.0f;
		bool haveMax = false;
		for (unsigned int m = 0u; m < tokens; ++m)
		{
			if (!valid[m])
			{
				row[m] = 0.0f;
				continue;
			}
			const size_t offM = static_cast<size_t>(m) * static_cast<size_t>(width);
			float score = 0.0f;
			for (unsigned int c = 0u; c < width; ++c)
				score += Quaternion::dot(Q[offN + c], K[offM + c]);
			score *= invSqrtW;
			row[m] = score;
			if (!haveMax || score > maxScore)
			{
				maxScore = score;
				haveMax = true;
			}
		}

		float sum = 0.0f;
		for (unsigned int m = 0u; m < tokens; ++m)
		{
			if (!valid[m])
				continue;
			row[m] = expf(row[m] - maxScore);
			sum += row[m];
		}
		const float invSum = 1.0f / sum;
		for (unsigned int c = 0u; c < width; ++c)
			out[offN + c] = X[offN + c];
		for (unsigned int m = 0u; m < tokens; ++m)
		{
			if (!valid[m])
				continue;
			row[m] *= invSum;
			const size_t offM = static_cast<size_t>(m) * static_cast<size_t>(width);
			for (unsigned int c = 0u; c < width; ++c)
				out[offN + c] += V[offM + c] * row[m];
		}
	}
}

// gX is overwritten with dL/dX; projection weight gradients are accumulated.
inline void attentionBackward(const Quaternion* Wq, const Quaternion* Wk, const Quaternion* Wv,
                              Quaternion* gWq, Quaternion* gWk, Quaternion* gWv,
                              bool equivariant,
                              unsigned int tokens, unsigned int width,
                              const Quaternion* X, const unsigned char* valid,
                              const Quaternion* Q, const Quaternion* K, const Quaternion* V,
                              const float* alpha,
                              const Quaternion* gOut,
                              Quaternion* gX)
{
	const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(width);
	const float invSqrtW = 1.0f / sqrtf(static_cast<float>(width));
	std::vector<Quaternion> gQ(total, Quaternion::zero());
	std::vector<Quaternion> gK(total, Quaternion::zero());
	std::vector<Quaternion> gV(total, Quaternion::zero());
	std::vector<float> dAlpha(tokens, 0.0f);

	for (size_t i = 0u; i < total; ++i)
		gX[i] = Quaternion::zero();

	for (unsigned int n = 0u; n < tokens; ++n)
	{
		if (!valid[n])
			continue;
		const size_t offN = static_cast<size_t>(n) * static_cast<size_t>(width);
		const float* row = alpha + (static_cast<size_t>(n) * static_cast<size_t>(tokens));

		// Residual path.
		for (unsigned int c = 0u; c < width; ++c)
			gX[offN + c] = gOut[offN + c];

		float mean = 0.0f;
		for (unsigned int m = 0u; m < tokens; ++m)
		{
			dAlpha[m] = 0.0f;
			if (!valid[m])
				continue;
			const size_t offM = static_cast<size_t>(m) * static_cast<size_t>(width);
			float acc = 0.0f;
			for (unsigned int c = 0u; c < width; ++c)
			{
				acc += Quaternion::dot(gOut[offN + c], V[offM + c]);
				gV[offM + c] += gOut[offN + c] * row[m];
			}
			dAlpha[m] = acc;
			mean += row[m] * acc;
		}

		for (unsigned int m = 0u; m < tokens; ++m)
		{
			if (!valid[m])
				continue;
			const size_t offM = static_cast<size_t>(m) * static_cast<size_t>(width);
			const float dScore = row[m] * (dAlpha[m] - mean) * invSqrtW;
			for (unsigned int c = 0u; c < width; ++c)
			{
				gQ[offN + c] += K[offM + c] * dScore;
				gK[offM + c] += Q[offN + c] * dScore;
			}
		}
	}

	for (unsigned int n = 0u; n < tokens; ++n)
	{
		if (!valid[n])
			continue;
		const size_t off = static_cast<size_t>(n) * static_cast<size_t>(width);
		attentionProjectBackward(Wq, gWq, equivariant, X + off, &gQ[off], gX + off, width);
		attentionProjectBackward(Wk, gWk, equivariant, X + off, &gK[off], gX + off, width);
		attentionProjectBackward(Wv, gWv, equivariant, X + off, &gV[off], gX + off, width);
	}
}

} // namespace qnn_ops
} // namespace glades

#endif
