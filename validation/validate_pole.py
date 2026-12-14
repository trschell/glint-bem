# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Scattering by a short pole: a capped cylinder much longer than it is wide.

10 GHz, diameter 10 mm, length 5 wavelengths (150 mm), edges about a
tenth of a wavelength (1560 unknowns). The pole is the working geometry
for the fast solver (studies/pole.py); this is the small case that runs
in the baseline.

Gates
-----
1. The exact series for the infinite cylinder (src/cyl2d.py): each term
   conserves energy, |a_n|^2 = -Re a_n, and for ka = 60 the backscatter
   width is within 2 % of the optical limit pi a for both polarisations.
2. Backscatter read out by reciprocity (farfield.monostatic) is the far
   field of the solved current, to rounding.
3. EFIE: scattered power = extinction (1e-6), as on the sphere.
4. Broadside backscatter against a length of the infinite cylinder,
   (2 L^2 / lambda) sigma_2D. The ends are missing from that estimate, so
   it is a physical check: within 0.3 dB for E along the pole and 0.7 dB
   across it. Measured 2026-12-10: -0.11 and +0.45 dB.
5. EFIE and CFIE agree at broadside to 0.15 dB. Measured -0.03 and
   -0.08 dB. The radius is below the cut-off of the pole's interior
   (ka = 1.05 against 1.84), so the EFIE has no resonance to fear here.
6. Symmetry of the body: the cross-polarised broadside return is zero,
   and turning the pole by half a facet changes the return by less than
   0.05 dB.
"""
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

import cyl2d
import dense
import excitation as exc
import farfield as ff
import surfmesh as tm

fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def db(x):
    return 10.0 * np.log10(x)


# ---- 1: the series ----------------------------------------------------------
worst = 0.0
for ka in (0.3, 1.05, 7.0, 60.0):
    for pol in ('tm', 'te'):
        a_n = cyl2d.coefficients(ka, pol)
        worst = max(worst, np.abs(np.abs(a_n) ** 2 + a_n.real).max())
check('series: every term conserves energy (to rounding)', worst < 1e-12,
      '%.1e' % worst)
lim = [cyl2d.width(60.0, 1.0, np.pi, pol) / np.pi for pol in ('tm', 'te')]
check('series: backscatter width -> pi a at ka = 60',
      max(abs(v - 1) for v in lim) < 0.02,
      'TM %.4f, TE %.4f of pi a' % tuple(lim))

# ---- the pole ---------------------------------------------------------------
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
A, L = 0.005, 5 * LAM
N_AROUND = 10
mesh = tm.cylinder(A, L, N_AROUND, 50)
rwg = tm.RWG(mesh)
ze, zm = dense.assemble(rwg, K, formulation='both')
zc = dense.combine(ze, zm, 0.5)


def broadside(az):
    """Currents and returns for a wave arriving from azimuth ``az``."""
    rhat = np.array([np.cos(az), np.sin(az), 0.0])
    pols = {'tm': np.array([0.0, 0.0, 1.0]),
            'te': np.array([-np.sin(az), np.cos(az), 0.0])}
    out = {}
    for name, p in pols.items():
        ve, vm = exc.plane_wave(rwg, K, -rhat, p)
        out[name] = (ve, np.linalg.solve(ze, ve),
                     np.linalg.solve(zc, dense.combine(ve, vm, 0.5)), p, rhat)
    return out


run = broadside(0.0)

# ---- 2: reciprocity readout -------------------------------------------------
worst = 0.0
for name, (ve, ie, ic, p, rhat) in run.items():
    f_dir = ff.far_field(rwg, ie, K, rhat[None, :])[0] @ p
    f_rec = ff.monostatic(ve, ie, K)
    worst = max(worst, abs(f_dir - f_rec) / abs(f_dir))
check('backscatter by reciprocity = far field of the current',
      worst < 1e-12, '%.1e' % worst)

# ---- 3: power ---------------------------------------------------------------
mu, wmu = leggauss(64)
nphi = 96
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
T, P = np.meshgrid(np.arccos(mu), phi, indexing='ij')
rh_all = ff.directions(T.ravel(), P.ravel())[0]
w_all = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
worst = 0.0
for name, (ve, ie, ic, p, rhat) in run.items():
    sig_sca = np.sum(ff.rcs(ff.far_field(rwg, ie, K, rh_all)) * w_all) \
        / (4 * np.pi)
    sig_del = np.real(np.vdot(ve, ie)) * dense.ETA0
    worst = max(worst, abs(sig_sca / sig_del - 1))
check('EFIE: scattered power = extinction', worst < 1e-6,
      'ratio - 1 = %.1e' % worst)

# ---- 4, 5: broadside --------------------------------------------------------
rcs = {}
for name, (ve, ie, ic, p, rhat) in run.items():
    rcs[name] = (4 * np.pi * abs(ff.monostatic(ve, ie, K)) ** 2,
                 4 * np.pi * abs(ff.monostatic(ve, ic, K)) ** 2)
    ref = cyl2d.broadside_rcs(K, A, L, name)
    d_ref = db(rcs[name][0] / ref)
    check('broadside %s: EFIE against a length of infinite cylinder'
          % name.upper(), abs(d_ref) < (0.3 if name == 'tm' else 0.7),
          '%.1f dBsm, %+.2f dB' % (db(rcs[name][0]), d_ref))
    d_c = db(rcs[name][1] / rcs[name][0])
    check('broadside %s: CFIE against EFIE' % name.upper(), abs(d_c) < 0.15,
          '%+.3f dB' % d_c)

# ---- 6: symmetry ------------------------------------------------------------
ve_tm, ie_tm = run['tm'][0], run['tm'][1]
ve_te, ie_te = run['te'][0], run['te'][1]
x = abs(ff.monostatic(ve_te, ie_tm, K)) ** 2 / abs(
    ff.monostatic(ve_tm, ie_tm, K)) ** 2
check('broadside: cross-polarised return is zero', x < 1e-20, '%.1e' % x)
turned = broadside(np.pi / N_AROUND)
worst = 0.0
for name, (ve, ie, ic, p, rhat) in turned.items():
    s = 4 * np.pi * abs(ff.monostatic(ve, ie, K)) ** 2
    worst = max(worst, abs(db(s / rcs[name][0])))
check('broadside: half a facet of roll changes nothing', worst < 0.05,
      '%.4f dB' % worst)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
