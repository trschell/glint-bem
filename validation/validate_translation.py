# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Plane-wave translation at a single level (src/planewave.py).

Gates
-----
1. The sphere rule: weights sum to 4 pi, and the integral of a plane wave
   is 4 pi sinc(kd), to rounding once L exceeds kd.
2. The scalar kernel between two one-wavelength boxes three boxes apart
   along the diagonal, truncation for 6 digits: 1e-6 of the largest
   value. Between next-but-one neighbours (the closest pair an MLFMM
   translates) the same rule gives 1.5e-6 rms but only 3.7e-3 between
   facing corners, where d/X reaches 0.87: gated at 2e-5 and 1e-2.
3. Small boxes: for a tenth-wavelength box the error falls with L to an
   optimum and then RISES, the low-frequency breakdown of the plane-wave
   form. Past the optimum by a factor of three it is at least 100 times
   worse. This pins the behaviour that sets the smallest leaf box.
4. The EFIE block between two groups of RWG functions, from patterns and
   a translator, against the dense oracle: 1e-6 at 3 digits and 1e-8 at
   6 for one-wavelength boxes three apart; next-but-one neighbours at
   3 digits, 2e-5. Measured 2026-12-10: 9.5e-9, 4.0e-11, 2.3e-6.
5. Reciprocity: the block from A to B is the transpose of the block from
   B to A, to rounding (the receiving pattern is the conjugate of the
   radiating one).
6. Single precision: patterns, translator and sum in complex64 reproduce
   the double-precision block to 1e-5 (measured 1.5e-6).
7. The MFIE and the CFIE between two closed boxes three apart, from the
   SAME translator and radiation patterns and a combined receiving
   pattern (``cfie_receive``), against the oracle: 1e-6 at 3 digits and
   1e-8 at 6. Measured 2026-12-10: MFIE 2.5e-8 and 1.1e-10, CFIE 2.8e-8
   and 1.3e-10. With the weight at 1 the receiving pattern is the EFIE's.
"""
import sys

import numpy as np

import dense
import planewave as pw
import surfmesh as tm

fails = []
K = 2 * np.pi
rng = np.random.default_rng(7)


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# ---- 1: sphere rule ---------------------------------------------------------
s = pw.Sphere(25)
d = np.array([1.2, -0.8, 2.0])
kd = K * np.linalg.norm(d)
val = np.sum(s.w * np.exp(-1j * K * (s.khat @ d)))
e1 = abs(s.w.sum() / (4 * np.pi) - 1)
e2 = abs(val / (4 * np.pi) - np.sin(kd) / kd)
check('sphere rule: weights and a plane wave (kd = %.1f, L = 25)' % kd,
      e1 < 1e-13 and e2 < 1e-12, '%.1e, %.1e' % (e1, e2))


# ---- 2, 3: scalar kernel ----------------------------------------------------
def scalar(a, shift, order, corners=False, n=300):
    """Relative error (rms, max) of the translated kernel between two
    boxes of side ``a`` whose centres differ by ``shift`` boxes."""
    sph = pw.Sphere(order)
    co = np.asarray(shift, dtype=np.float64) * a
    if corners:
        src = np.array([[i, j, m] for i in (-.5, .5) for j in (-.5, .5)
                        for m in (-.5, .5)]) * a
        obs = co + src
    else:
        src = (rng.random((n, 3)) - 0.5) * a
        obs = co + (rng.random((n, 3)) - 0.5) * a
    t = pw.translator(K, co, sph.khat, order)
    g = (pw.point_patterns(K, sph.khat, obs, co, -1.0) * (sph.w * t)) \
        @ pw.point_patterns(K, sph.khat, src, 0.0, 1.0).T
    r = np.linalg.norm(obs[:, None, :] - src[None, :, :], axis=2)
    ref = np.exp(-1j * K * r) / (4 * np.pi * r)
    err = np.abs(g - ref) / np.abs(ref).max()
    return float(np.sqrt(np.mean(err ** 2))), float(err.max())


L6 = pw.truncation(K * np.sqrt(3.0), 6.0)
rms, mx = scalar(1.0, (3, 3, 3), L6)
check('kernel, 1-lambda boxes 3 apart on the diagonal, 6 digits',
      mx < 1e-6, 'L = %d, max %.1e' % (L6, mx))
rms, _ = scalar(1.0, (2, 0, 0), L6)
_, mx = scalar(1.0, (2, 0, 0), L6, corners=True)
check('kernel, next-but-one neighbours, same rule',
      rms < 2e-5 and mx < 1e-2, 'rms %.1e, corners %.1e' % (rms, mx))

errs = [scalar(0.1, (2, 0, 0), order)[0] for order in range(1, 40)]
best = int(np.argmin(errs)) + 1
late = errs[min(3 * best, 39) - 1]
check('0.1-lambda boxes: past the optimum, more terms make it worse',
      late > 100 * errs[best - 1] and errs[0] > errs[best - 1],
      'best %.1e at L = %d, %.1e at L = %d'
      % (errs[best - 1], best, late, min(3 * best, 39)))

# ---- 4, 5, 6: RWG blocks against the oracle ---------------------------------


def two_plates(shift):
    m1 = tm.plate(0.9, 0.9, 9, 9, center=(0.0, 0.0, 0.1))
    m2 = tm.plate(0.9, 0.9, 9, 9, center=(shift, 0.05, -0.1))
    v = m2.v.copy()
    v[:, 2] += 0.2 * (v[:, 0] - shift)               # tilt the second
    rwg = tm.RWG(tm.concatenate([m1, tm.TriMesh(v, m2.t)]))
    z = dense.assemble(rwg, K, formulation='efie', rules=dense.Rules(far=8))
    first = rwg.tri_p < m1.nt
    return rwg, z, np.flatnonzero(first), np.flatnonzero(~first)


def block(rwg, i_obs, c_obs, i_src, c_src, digits, dtype=np.complex128):
    order = pw.truncation(K * np.sqrt(3.0), digits)
    sph = pw.Sphere(order)
    t = pw.translator(K, np.subtract(c_obs, c_src), sph.khat, order)
    po = pw.rwg_patterns(rwg, K, sph, i_obs, c_obs, degree=8).astype(dtype)
    ps = pw.rwg_patterns(rwg, K, sph, i_src, c_src, degree=8).astype(dtype)
    wt = (sph.w * t).astype(dtype)
    return 1j * K * dense.ETA0 * np.einsum('mKt,K,nKt->mn', po.conj(), wt, ps)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


rwg, z, ia, ib = two_plates(3.0)
ca, cb = (0.0, 0.0, 0.0), (3.0, 0.0, 0.0)
ref = z[np.ix_(ib, ia)]
e3 = rel(block(rwg, ib, cb, ia, ca, 3.0), ref)
e6 = rel(block(rwg, ib, cb, ia, ca, 6.0), ref)
check('EFIE block, boxes 3 apart, against the oracle',
      e3 < 1e-6 and e6 < 1e-8, '3 digits %.1e, 6 digits %.1e' % (e3, e6))
fwd = block(rwg, ib, cb, ia, ca, 6.0)
back = block(rwg, ia, ca, ib, cb, 6.0)
e = rel(back.T, fwd)
check('EFIE block: B from A is the transpose of A from B', e < 1e-12,
      '%.1e' % e)
e32 = rel(block(rwg, ib, cb, ia, ca, 6.0, dtype=np.complex64), fwd)
check('EFIE block in single precision', e32 < 1e-5, '%.1e' % e32)

rwg, z, ia, ib = two_plates(2.0)
e = rel(block(rwg, ib, (2.0, 0.0, 0.0), ia, ca, 3.0), z[np.ix_(ib, ia)])
check('EFIE block, next-but-one neighbours, 3 digits', e < 2e-5, '%.1e' % e)

# ---- 7: MFIE and CFIE blocks -------------------------------------------------
b1 = tm.box(0.9, 0.8, 0.7, 6, 5, 5)
b2 = tm.box(0.8, 0.9, 0.6, 5, 6, 4)
rwg = tm.RWG(tm.concatenate(
    [b1, tm.TriMesh(b2.v + np.array([3.0, 0.05, -0.1]), b2.t)]))
ze, zm = dense.assemble(rwg, K, formulation='both', rules=dense.Rules(far=8))
ia, ib = np.flatnonzero(rwg.tri_p < b1.nt), np.flatnonzero(rwg.tri_p >= b1.nt)
ref_m = zm[np.ix_(ib, ia)]
ref_c = 0.3 * ze[np.ix_(ib, ia)] + 0.7 * dense.ETA0 * ref_m
em, ec = [], []
for digits in (3.0, 6.0):
    order = pw.truncation(K * np.sqrt(3.0), digits)
    sph = pw.Sphere(order)
    t = pw.translator(K, np.array([3.0, 0.0, 0.0]), sph.khat, order)
    src = pw.rwg_patterns(rwg, K, sph, ia, (0.0, 0.0, 0.0), degree=8)
    obs = pw.rwg_patterns(rwg, K, sph, ib, (3.0, 0.0, 0.0), degree=8)
    trn = pw.rwg_patterns(rwg, K, sph, ib, (3.0, 0.0, 0.0), degree=8,
                          turned=True)
    em.append(rel(pw.efie_block(K, sph, t, pw.cfie_receive(obs, trn, 0.0), src)
                  / dense.ETA0, ref_m))
    ec.append(rel(pw.efie_block(K, sph, t, pw.cfie_receive(obs, trn, 0.3), src),
                  ref_c))
check('MFIE block from a turned receiving pattern, against the oracle',
      em[0] < 1e-6 and em[1] < 1e-8, '3 digits %.1e, 6 digits %.1e' % tuple(em))
check('CFIE block from the combined receiving pattern',
      ec[0] < 1e-6 and ec[1] < 1e-8, '3 digits %.1e, 6 digits %.1e' % tuple(ec))
mixed = pw.cfie_receive(obs, trn, np.where(np.arange(len(ib)) % 2, 1.0, 0.3))
check('a weight per function; weight 1 is the EFIE pattern',
      np.array_equal(mixed[1::2], obs[1::2])
      and np.array_equal(mixed[0::2], pw.cfie_receive(obs, trn, 0.3)[0::2]))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
