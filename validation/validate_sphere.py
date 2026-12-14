# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The oracle's gate: a conducting sphere against the Mie series.

A sphere of radius ``a = lambda/2`` (``ka = pi``, clear of the cavity
resonances at 2.744, 3.870 and 4.493) lit by a plane wave travelling
along +z with E along x. The mesh is the geodesic icosphere scaled to the
sphere's area.

Gates
-----
1. Bistatic RCS in the E- and H-planes, 0 to 180 degrees, for the EFIE,
   the MFIE and the CFIE (alpha = 0.5), as an rms error relative to Mie.
   The thresholds are about 1.7x the values measured on 2026-12-10:

       1080 unknowns (edges 0.08-0.11 lambda)      E-plane   H-plane
           EFIE                                    4.5e-03   4.7e-03
           MFIE                                    3.5e-02   3.8e-02
           CFIE                                    1.3e-02   1.2e-02

   The MFIE is eight times worse than the EFIE on the same mesh. That is
   the known accuracy deficit of the RWG-tested MFIE, not an integration
   error: validate_dense holds the MFIE blocks to 1e-12 of brute force.
2. Cross-polarisation in the two principal planes is zero (the mesh has
   the mirror symmetries of the problem).
3. Refinement: halving the edge length cuts the EFIE error by at least 3.
4. Power. For the EFIE the scattered power equals the extinction to the
   accuracy of the quadrature, at any mesh: the Galerkin EFIE conserves
   energy exactly. The extinction is taken two ways that must agree -- the
   optical theorem on the forward amplitude and the power the incident
   field delivers to the current, Re(V^H I)/2 -- and both land on Mie's
   Q_ext to the discretisation error.
5. Interior resonance. Near ka = 2.744 the EFIE and MFIE matrices become
   nearly singular; the CFIE matrix does not notice.
"""
import sys

import numpy as np
import scipy.linalg as sla
from numpy.polynomial.legendre import leggauss

import dense
import excitation as exc
import farfield as ff
import mie
import surfmesh as tm

fails = []
LAM = 1.0
K = 2 * np.pi / LAM
A = 0.5 * LAM
THETA = np.radians(np.arange(0.0, 180.5, 2.0))


def check(name, ok, detail=''):
    print('%-56s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def solve_all(nu):
    mesh = tm.icosphere(A, nu)
    rwg = tm.RWG(mesh)
    ze, zm = dense.assemble(rwg, K, formulation='both')
    ve, vm = exc.plane_wave(rwg, K, [0, 0, 1], [1, 0, 0])
    sol = {'EFIE': sla.solve(ze, ve),
           'MFIE': sla.solve(zm, vm),
           'CFIE': sla.solve(dense.combine(ze, zm, 0.5),
                             dense.combine(ve, vm, 0.5))}
    return rwg, sol, ve


def plane_errors(rwg, coef):
    """rms RCS error and cross-polar level in the E- and H-planes."""
    out = {}
    for plane, phi in (('E', 0.0), ('H', 0.5 * np.pi)):
        rh, th, ph = ff.directions(THETA, phi)
        f = ff.far_field(rwg, coef, K, rh)
        co, cross = (th, ph) if plane == 'E' else (ph, th)
        s_mom = ff.rcs(np.einsum('dk,dk->d', f, co))
        s_x = ff.rcs(np.einsum('dk,dk->d', f, cross))
        s_t, s_p = mie.rcs(K, A, THETA, phi)
        s_ref = s_t if plane == 'E' else s_p
        rms = np.sqrt(np.sum((s_mom - s_ref) ** 2) / np.sum(s_ref ** 2))
        out[plane] = (rms, s_x.max() / s_ref.max())
    return out


# ---- 1, 2: RCS against Mie at 1080 unknowns --------------------------------
rwg, sol, ve = solve_all(6)
edges = rwg.mesh.edge_lengths() / LAM
print('   %d unknowns, edges %.3f to %.3f lambda'
      % (rwg.n, edges.min(), edges.max()))
LIMIT = {'EFIE': 8e-3, 'MFIE': 6e-2, 'CFIE': 2e-2}
err6 = {}
xpol = 0.0
for name in ('EFIE', 'MFIE', 'CFIE'):
    e = plane_errors(rwg, sol[name])
    err6[name] = max(e['E'][0], e['H'][0])
    xpol = max(xpol, e['E'][1], e['H'][1])
    check('%s: bistatic RCS vs Mie, rms' % name, err6[name] < LIMIT[name],
          'E-plane %.2e, H-plane %.2e' % (e['E'][0], e['H'][0]))
check('cross-polarisation in the principal planes is zero', xpol < 1e-20,
      'max / peak %.1e' % xpol)
check('the MFIE is the least accurate, the EFIE the most',
      err6['EFIE'] < err6['CFIE'] < err6['MFIE'],
      'MFIE / EFIE = %.1f' % (err6['MFIE'] / err6['EFIE']))

# ---- 4: power --------------------------------------------------------------
mu, wmu = leggauss(48)
nphi = 96
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
T, P = np.meshgrid(np.arccos(mu), phi, indexing='ij')
rh_all = ff.directions(T.ravel(), P.ravel())[0]
w_all = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
i_e = sol['EFIE']
sig_sca = np.sum(ff.rcs(ff.far_field(rwg, i_e, K, rh_all)) * w_all) \
    / (4 * np.pi)
f_fwd = ff.far_field(rwg, i_e, K, np.array([[0.0, 0.0, 1.0]]))[0]
sig_ext = -(4 * np.pi / K) * f_fwd[0].imag          # exp(+jwt) convention
sig_del = np.real(np.vdot(ve, i_e)) * dense.ETA0    # 2 eta * Re(V^H I)/2
check('EFIE: scattered power = extinction',
      abs(sig_sca / sig_ext - 1) < 1e-6,
      'ratio - 1 = %.1e' % (sig_sca / sig_ext - 1))
check('EFIE: optical theorem = power delivered, Re(V^H I)/2',
      abs(sig_ext / sig_del - 1) < 1e-10,
      'ratio - 1 = %.1e' % (sig_ext / sig_del - 1))
q_mie = mie.efficiencies(K * A)[0]
q_mom = sig_ext / (np.pi * A * A)
check('EFIE: Q_ext within 0.5%% of Mie (%.4f)' % q_mie,
      abs(q_mom / q_mie - 1) < 5e-3, 'MoM %.4f' % q_mom)

# ---- 3: refinement ---------------------------------------------------------
err = {}
for nu in (4, 8):
    r, s, _ = solve_all(nu)
    e = plane_errors(r, s['EFIE'])
    err[nu] = max(e['E'][0], e['H'][0])
check('EFIE: halving the edge cuts the error by more than 3',
      err[4] / err[8] > 3.0,
      '%.2e -> %.2e (x%.1f)' % (err[4], err[8], err[4] / err[8]))

# ---- 5: interior resonance -------------------------------------------------
mesh = tm.icosphere(A, 3)
rwg3 = tm.RWG(mesh)


def conds(ka):
    ze, zm = dense.assemble(rwg3, ka / A, formulation='both')
    return (np.linalg.cond(ze), np.linalg.cond(zm),
            np.linalg.cond(dense.combine(ze, zm, 0.5)))


base = conds(np.pi)
scan = np.array([conds(ka) for ka in np.arange(2.70, 2.805, 0.01)])
peak = scan.max(axis=0)
print('   condition numbers at ka = pi: EFIE %.1f, MFIE %.1f, CFIE %.1f'
      % base)
print('   largest for ka in [2.70, 2.80]: EFIE %.0f, MFIE %.0f, CFIE %.1f'
      % tuple(peak))
check('EFIE and MFIE are nearly singular at the cavity resonance',
      peak[0] > 10 * base[0] and peak[1] > 10 * base[1],
      'x%.0f and x%.0f' % (peak[0] / base[0], peak[1] / base[1]))
check('the CFIE is not', peak[2] < 1.2 * base[2],
      'x%.2f' % (peak[2] / base[2]))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
