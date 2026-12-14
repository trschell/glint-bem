# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Resampling and moving radiation patterns between levels
(``planewave.interpolation``, ``planewave.shift``).

Gates
-----
1. ``shift``: the pattern of RWG functions about one centre, times the
   shift, is their pattern about another, to rounding.
2. Exact resampling. A vector field whose Cartesian components are
   polynomials of degree ``d`` on the sphere, in theta and phi
   components: resampled to rounding for every ``d`` up to ``L - 1``, and
   not at ``d = L`` (the limit is real, not a margin).
3. Exact resampling preserves the inner product the translation sum is
   made of: sum of ``w conj(g) . f`` on the coarse rule and on the fine
   one agree to rounding.
4. Local resampling carries a constant vector through the poles, where
   both of its components change sign: 1e-3 on 4 x 4 samples and 1e-5 on
   6 x 6 (a wrong sign there would give an error of order one; measured
   2026-12-10: 4.4e-5 and 4.5e-7). On a field at half the band limit the
   error at least halves with every two points added (measured 2.0e-2,
   1.8e-3, 4.2e-4, 1.4e-4 for 2, 4, 6, 8).
5. Real patterns. RWG functions in a half-wavelength box, sampled at the
   leaf order (13), resampled to the parent's order (20) and moved to
   the parent's centre, against direct integration there. Measured:
   exact 2.7e-12; local 6.0e-4, 6.4e-5, 1.1e-5 on 4, 6, 8 points a side.
6. The reason to resample exactly. An EFIE block between two such groups
   whose parent boxes are two apart, translated at the parent level,
   against the oracle: lifted exactly it is the block that patterns
   integrated at the parent level give; lifted on 6 x 6 samples its
   error is many times the error of the patterns, because what local
   resampling leaves behind is not band-limited and the translator's
   high orders are large. Measured 2026-12-10: 4.1e-12 against the
   oracle from integrated patterns, the exactly lifted block within
   7.4e-11 of it, and 1.1e-2 on 6 x 6 samples for a pattern error of
   6.4e-5.
"""
import sys

import numpy as np

import dense
import planewave as pw
import surfmesh as tm

fails = []
K = 2 * np.pi


def check(name, ok, detail=''):
    print('%-60s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def field(sphere, degree, seed=1, nterm=12):
    """Theta and phi components, ``(K, 2)``, of a vector field whose
    Cartesian components are polynomials of degree ``degree``."""
    r = np.random.default_rng(seed)
    a = r.normal(size=(nterm, 3))
    a /= np.linalg.norm(a, axis=1)[:, None]
    v = r.normal(size=(nterm, 3)) + 1j * r.normal(size=(nterm, 3))
    n = r.integers(0, degree + 1, size=nterm)
    n[0] = degree
    s = np.einsum('tK,tc->Kc', (sphere.khat @ a.T).T ** n[:, None], v)
    return np.stack([np.einsum('Kc,Kc->K', s, sphere.theta_hat),
                     np.einsum('Kc,Kc->K', s, sphere.phi_hat)], axis=1)


# ---- 1: shift ----------------------------------------------------------------
rwg = tm.RWG(tm.plate(0.4, 0.4, 4, 4, center=(0.1, -0.05, 0.02)))
idx = np.arange(rwg.n)
c1, c2 = np.array([0.1, 0.0, 0.0]), np.array([-0.15, 0.2, 0.25])
sph = pw.Sphere(12)
moved = pw.rwg_patterns(rwg, K, sph, idx, c1) \
    * pw.shift(K, sph, c1 - c2)[None, :, None]
err = rel(moved, pw.rwg_patterns(rwg, K, sph, idx, c2))
check('shift: a pattern about one centre becomes one about another',
      err < 1e-13, '%.1e' % err)

# ---- 2, 3: exact resampling --------------------------------------------------
worst, past = 0.0, 1.0
for ls, ld in ((8, 13), (13, 20), (20, 33), (13, 14), (7, 30)):
    src, dst = pw.Sphere(ls), pw.Sphere(ld)
    mat = pw.interpolation(src, dst)
    for deg in (0, 1, ls // 2, ls - 1):
        worst = max(worst, rel(mat @ field(src, deg), field(dst, deg)))
    past = min(past, rel(mat @ field(src, ls), field(dst, ls)))
check('exact: fields up to degree L - 1, five pairs of rules',
      worst < 1e-12, 'worst %.1e' % worst)
check('... and not at degree L', past > 1e-9, 'best %.1e' % past)
src, dst = pw.Sphere(13), pw.Sphere(20)
mat = pw.interpolation(src, dst)
f, g = field(src, 12, seed=2), field(src, 12, seed=3)
coarse = np.sum(src.w[:, None] * g.conj() * f)
fine = np.sum(dst.w[:, None] * (mat @ g).conj() * (mat @ f))
err = abs(fine - coarse) / abs(coarse)
check('exact: the weighted inner product is the same on both rules',
      err < 1e-12, '%.1e' % err)

# ---- 4: local resampling -----------------------------------------------------
const = [rel(pw.interpolation(src, dst, p) @ field(src, 0), field(dst, 0))
         for p in (4, 6)]
check('local: a constant vector through the poles',
      const[0] < 1e-3 and const[1] < 1e-5, '4 x 4 %.1e, 6 x 6 %.1e'
      % tuple(const))
half = [rel(pw.interpolation(src, dst, p) @ field(src, 6), field(dst, 6))
        for p in (2, 4, 6, 8)]
check('local: the error falls with every two points added',
      all(b < 0.5 * a for a, b in zip(half, half[1:])) and half[2] < 1e-3,
      ' '.join('%.1e' % e for e in half))
lag = pw.interpolation(src, dst, 6)
check('local: sparse, 36 entries a row on 6 x 6 samples',
      lag.nnz == 36 * len(dst) and lag.shape == (len(dst), len(src)))

# ---- 5: real patterns --------------------------------------------------------
a = 0.5
rwg = tm.RWG(tm.plate(0.44, 0.44, 5, 5, center=(0.02, -0.01, 0.1)))
idx = np.arange(rwg.n)
child, parent = np.zeros(3), np.array([0.25, 0.25, 0.25])
order = [pw.truncation(K * np.sqrt(3.0) * s, 3.0) for s in (a, 2 * a)]
src, dst = pw.Sphere(order[0]), pw.Sphere(order[1])
ref = pw.rwg_patterns(rwg, K, dst, idx, parent)
leaf = pw.rwg_patterns(rwg, K, src, idx, child)
errs = []
for points in (None, 4, 6, 8):
    mat = pw.interpolation(src, dst, points)
    up = (mat @ leaf.transpose(1, 0, 2).reshape(len(src), -1)) \
        .reshape(len(dst), rwg.n, 2).transpose(1, 0, 2)
    errs.append(rel(up * pw.shift(K, dst, child - parent)[None, :, None],
                    ref))
check('RWG patterns lifted one level (orders %d to %d), exact'
      % tuple(order), errs[0] < 1e-9, '%.1e' % errs[0])
check('... and local, 4 x 4, 6 x 6, 8 x 8',
      errs[1] < 2e-3 and errs[2] < 2e-4 and errs[3] < 4e-5,
      '%.1e %.1e %.1e' % tuple(errs[1:]))

# ---- 6: what the translator does with the resampling error -------------------
far = np.array([2.0, 0.0, 0.0])                     # parents two boxes apart
m1 = tm.plate(0.44, 0.44, 5, 5, center=(0.02, -0.01, 0.1))
m2 = tm.plate(0.44, 0.44, 5, 5, center=(1.98, 0.03, -0.08))
rwg = tm.RWG(tm.concatenate([m1, m2]))
ia, ib = np.flatnonzero(rwg.tri_p < m1.nt), np.flatnonzero(rwg.tri_p >= m1.nt)
z = dense.assemble(rwg, K, formulation='efie', rules=dense.Rules(far=8))
ref = z[np.ix_(ib, ia)]
trans = pw.translator(K, far, dst.khat, order[1])


def lifted(idx, c_child, c_parent, points):
    leaf = pw.rwg_patterns(rwg, K, src, idx, c_child, degree=8)
    mat = pw.interpolation(src, dst, points)
    up = (mat @ leaf.transpose(1, 0, 2).reshape(len(src), -1)) \
        .reshape(len(dst), len(idx), 2).transpose(1, 0, 2)
    return up * pw.shift(K, dst, c_child - c_parent)[None, :, None]


direct = pw.efie_block(
    K, dst, trans, pw.rwg_patterns(rwg, K, dst, ib, parent + far, degree=8),
    pw.rwg_patterns(rwg, K, dst, ia, parent, degree=8))
blocks = [pw.efie_block(K, dst, trans,
                        lifted(ib, child + far, parent + far, points),
                        lifted(ia, child, parent, points))
          for points in (None, 6)]
e_direct, e_exact, e_local = (rel(b, ref) for b in [direct] + blocks)
check('far block from patterns integrated at the parent level',
      e_direct < 1e-9, 'against the oracle %.1e' % e_direct)
check('... from exactly lifted patterns: the same block',
      rel(blocks[0], direct) < 1e-9 and e_exact < 1e-9,
      'differs by %.1e' % rel(blocks[0], direct))
check('... from 6 x 6 lifted patterns: the translator amplifies the error',
      e_local > 30 * errs[2] and e_local > 100 * e_exact,
      'block %.1e for a pattern error of %.1e' % (e_local, errs[2]))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
