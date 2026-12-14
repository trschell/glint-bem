# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Scattering by half a cylinder: an open, curved sheet.

10 GHz; a tube two wavelengths across cut in half from end to end, as
tall as it is wide, no caps; edges about a tenth of a wavelength (1809
unknowns). The half cylinder is the working geometry for the fast solver
(studies/half_cylinder.py); this is the small case that runs in the
baseline. The sheet bulges toward +x and its hollow opens toward -x.

Gates
-----
1. It is one open piece, so the EFIE is the only equation offered and
   asking for the CFIE is refused.
2. Backscatter read out by reciprocity is the far field of the solved
   current, to rounding.
3. EFIE: scattered power = extinction (1e-6), from the bulge side and
   from the hollow side.
4. The bulge, E along the axis: the specular flash of physical optics,
   k a h^2. The edges are missing from that estimate, so it is a
   physical check: within 0.4 dB. Measured 2026-12-10: -0.17 dB (+0.16 dB
   at four wavelengths across, studies/half_cylinder.py).
5. The hollow, E along the axis, does not return its one specular
   bounce, which physical optics also puts at k a h^2: the two, three
   and more bounces round the inside add to it or cancel it, and that is
   what makes this a full-wave problem. At this size they add. Gate:
   more than 3 dB above. Measured +5.77 dB (+6.22 dB at four wavelengths
   across and -3.96 dB at eight, studies/half_cylinder.py).
6. Symmetry of the body. Left to right the mesh's diagonals are not
   mirror images of each other, so the returns from azimuth +40 and -40
   degrees agree only to the mesh error: 0.05 dB (measured 0.019). Top to
   bottom the mesh is its own mirror image (an even number of cells along
   the axis), so the cross-polarised return in the plane z = 0 is zero
   to rounding (measured -312 dB; gated at -40).
"""
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm
from formulation import Formulation

fails = []


def check(name, ok, detail=''):
    print('%-60s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def db(x):
    return 10.0 * np.log10(x)


LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
A = LAM                                    # radius: two wavelengths across
H = 2 * A
mesh = tm.cylinder_arc(A, H, int(round(np.pi * A / (0.1 * LAM))), 20)
rwg = tm.RWG(mesh)

# ---- 1: the formulation ------------------------------------------------------
choice = Formulation(rwg, K)
refused = False
try:
    Formulation(rwg, K, cfie='all')
except ValueError as err:
    refused = 'open' in str(err)
check('one open piece: the EFIE, and the CFIE is refused',
      len(choice.pieces) == 1 and not choice.pieces[0].closed
      and choice.pieces[0].equation == 'EFIE' and refused,
      '%d unknowns' % rwg.n)

z = dense.assemble(rwg, K, formulation=choice)
lu = dense.factor(z)


def wave(psi_deg):
    """Currents for V and H waves arriving from azimuth ``psi_deg``."""
    p = np.radians(psi_deg)
    rhat = np.array([np.cos(p), np.sin(p), 0.0])
    out = {}
    for name, pol in (('v', np.array([0.0, 0.0, 1.0])),
                      ('h', np.array([-np.sin(p), np.cos(p), 0.0]))):
        ve = exc.plane_wave(rwg, K, -rhat, pol)[0]
        out[name] = (ve, dense.solve(lu, ve), pol, rhat)
    return out


bulge, hollow = wave(0.0), wave(180.0)

# ---- 2: reciprocity readout --------------------------------------------------
worst = 0.0
for run in (bulge, hollow):
    for ve, cur, pol, rhat in run.values():
        f_dir = ff.far_field(rwg, cur, K, rhat[None, :])[0] @ pol
        worst = max(worst, abs(f_dir - ff.monostatic(ve, cur, K))
                    / abs(f_dir))
check('backscatter by reciprocity = far field of the current',
      worst < 1e-12, '%.1e' % worst)

# ---- 3: power ----------------------------------------------------------------
mu, wmu = leggauss(48)
nphi = 96
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
T, P = np.meshgrid(np.arccos(mu), phi, indexing='ij')
rh_all = ff.directions(T.ravel(), P.ravel())[0]
w_all = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
worst = 0.0
for run in (bulge, hollow):
    ve, cur = run['v'][0], run['v'][1]
    sig_sca = np.sum(ff.rcs(ff.far_field(rwg, cur, K, rh_all)) * w_all) \
        / (4 * np.pi)
    sig_ext = np.real(np.vdot(ve, cur)) * dense.ETA0
    worst = max(worst, abs(sig_sca / sig_ext - 1))
check('EFIE: scattered power = extinction, bulge and hollow', worst < 1e-6,
      'ratio - 1 = %.1e' % worst)

# ---- 4, 5: against one specular bounce ---------------------------------------
po = K * A * H ** 2


def sigma(run, name):
    return 4 * np.pi * abs(ff.monostatic(run[name][0], run[name][1], K)) ** 2


d_b = db(sigma(bulge, 'v') / po)
check('bulge, E along the axis: the specular flash k a h^2',
      abs(d_b) < 0.4, '%.2f dBsm, %+.2f dB' % (db(sigma(bulge, 'v')), d_b))
d_h = db(sigma(hollow, 'v') / po)
check('hollow, E along the axis: not one bounce', d_h > 3.0,
      '%.2f dBsm, %+.2f dB' % (db(sigma(hollow, 'v')), d_h))

# ---- 6: symmetry -------------------------------------------------------------
left, right = wave(40.0), wave(-40.0)
worst = max(abs(db(sigma(left, n) / sigma(right, n))) for n in 'vh')
check('azimuth +40 and -40 degrees return the same', worst < 0.05,
      '%.4f dB' % worst)
cross = abs(ff.monostatic(bulge['h'][0], bulge['v'][1], K)) ** 2 \
    / abs(ff.monostatic(bulge['v'][0], bulge['v'][1], K)) ** 2
check('bulge: the cross-polarised return is 40 dB down', db(cross) < -40.0,
      '%.1f dB' % db(cross))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
