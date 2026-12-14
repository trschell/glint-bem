# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Reciprocity of scattering, on a body with no symmetry to help.

A 0.8 x 0.5 x 0.3 wavelength conducting box and two unrelated plane
waves. Reciprocity says that wave 1, observed back along the arrival
direction of wave 2 in wave 2's polarisation, gives the same amplitude as
wave 2 observed back along wave 1 in wave 1's polarisation.

Gates
-----
1. EFIE: the two amplitudes agree to 1e-7. The Galerkin EFIE matrix is
   symmetric, the right-hand side and the far-field functional are the
   same integral, so the discrete problem is reciprocal exactly and the
   residue is the asymmetry of the near-pair quadrature (|Z - Z^T|/|Z|,
   also gated).
2. MFIE and CFIE are NOT reciprocal at the discrete level; their matrices
   are not symmetric. The defect is a discretisation error and is held to
   5 %. Measured 2026-12-10 at 474 unknowns: MFIE 1.3e-2, CFIE 1.0e-2.
3. The same EFIE test on an open surface (a bent plate).
"""
import sys

import numpy as np
import scipy.linalg as sla

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm

fails = []
K = 2 * np.pi


def check(name, ok, detail=''):
    print('%-54s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


D1 = unit([0.3, -0.5, 0.8])
P1 = unit(np.cross(D1, [1.0, 0.2, 0.0]))
D2 = unit([-0.7, 0.2, -0.4])
P2 = unit(np.cross(D2, [0.0, 0.3, 1.0]))


def defect(rwg, z, v1, v2):
    lu = sla.lu_factor(z)
    i1, i2 = sla.lu_solve(lu, v1), sla.lu_solve(lu, v2)
    a12 = ff.far_field(rwg, i1, K, -D2[None, :])[0] @ P2
    a21 = ff.far_field(rwg, i2, K, -D1[None, :])[0] @ P1
    return abs(a12 - a21) / abs(a12)


# ---- closed box ------------------------------------------------------------
rwg = tm.RWG(tm.box(0.8, 0.5, 0.3, 8, 5, 3))
ze, zm = dense.assemble(rwg, K, formulation='both')
v1e, v1m = exc.plane_wave(rwg, K, D1, P1)
v2e, v2m = exc.plane_wave(rwg, K, D2, P2)
sym = np.linalg.norm(ze - ze.T) / np.linalg.norm(ze)
check('box, %d unknowns: Z_E symmetric' % rwg.n, sym < 1e-6,
      '|Z - Z^T| / |Z| = %.1e' % sym)
d = defect(rwg, ze, v1e, v2e)
check('box: EFIE scattering is reciprocal', d < 1e-7, 'defect %.1e' % d)
d = defect(rwg, zm, v1m, v2m)
check('box: MFIE reciprocity defect below 5%', d < 5e-2, 'defect %.1e' % d)
d = defect(rwg, dense.combine(ze, zm, 0.5), dense.combine(v1e, v1m, 0.5),
           dense.combine(v2e, v2m, 0.5))
check('box: CFIE reciprocity defect below 5%', d < 5e-2, 'defect %.1e' % d)

# ---- open surface: a plate bent along its middle ---------------------------
mesh = tm.plate(0.8, 0.5, 8, 5)
v = mesh.v.copy()
right = v[:, 0] > 0
v[right, 2] = 0.6 * v[right, 0]                  # fold the +x half upward
rwg = tm.RWG(tm.TriMesh(v, mesh.t))
ze = dense.assemble(rwg, K)
v1e = exc.plane_wave(rwg, K, D1, P1)[0]
v2e = exc.plane_wave(rwg, K, D2, P2)[0]
d = defect(rwg, ze, v1e, v2e)
check('bent plate, %d unknowns: EFIE scattering is reciprocal' % rwg.n,
      d < 1e-7, 'defect %.1e' % d)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
