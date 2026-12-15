# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Flat metal in a layered medium (``board.py``), solved dense.

Lengths are in free-space wavelengths except for the microstrip line. A
difference between two matrices is its largest entry over the largest
entry of the reference.

Gates
-----
1. Air. In a stack that is air throughout, the matrix is the free-space
   one of ``dense.assemble``: to 1e-10, for a plate on the (invisible)
   interface and for one inside a half-space. Measured 2026-12-15:
   2.3e-12 and 2.5e-12.
2. A ground plane under air. The matrix is that of the plate less its
   coupling to its mirror image, both from ``dense.assemble`` on the
   plate and the mirror together in free space:
   * three cells above the plane, to 1e-8; half a cell, to 1e-6; and
     the same with the image left in the table (``reach=0``);
   * a seventeenth of a cell: here the free-space matrix is the one in
     doubt, its two plates being closer than its rule for pairs that do
     not touch is good for. With that rule raised from degree 8 to 20
     it comes to this module's matrix to 1e-6, and with degree 8 it is
     more than a hundred times farther off.
   * Two plates at two heights, half a cell apart, one partly over the
     other, against the same: to 1e-6 with both rules at degree 20.
     With this module's at its degree 8, to 1e-4: triangles of two
     sheets do not touch, however close the sheets, and get the rule
     for pairs apart, as in ``dense``.
   Measured: 3.0e-10, 1.2e-7, 1.1e-7 (2.7e-4 with degree 8), 5.6e-8
   (1.8e-5 with degree 8).
3. A slab on a ground plane, which has no exact answer.
   * The mean of ``K_Phi`` over pairs of triangles apart is the product
     rule on the Sommerfeld integrals themselves, to 1e-5 of the
     largest mean: the table and its spline in between are not in the
     way.
   * The same over near pairs that do not touch is a product rule of
     degree 20 on the kernel's table: to 1e-6 with this module's outer
     rule at degree 20 too, and to 1e-4 at its degree 8. The slab has
     loss, and this is the check that the terms integrated in closed
     form carry their complex wavenumbers: with the real parts alone it
     fails.
   * The matrix is symmetric to 1e-6.
   Measured: 8.5e-8, 6.8e-8 (9.8e-6 with degree 8) and 5.5e-8.
4. A microstrip line: 0.97 mm wide on 0.5 mm of permittivity 4.3, at
   2 GHz, 100 mm long and open at both ends, with a gap at its middle.
   The current through each cross-section of one arm and the potential
   on its triangles are a standing wave,
   ``I0 sin(b (l - x))`` and ``V0 cos(b (l - x))``, to 1e-3; the
   wave's impedance ``j V0 / I0`` is real to 1e-3; and against
   Hammerstad and Jensen's formulas (1980: 3.267 and 50.11 ohm)
   * the effective permittivity ``(b / k0)^2`` is within 1 % with two
     cells across the strip and within 0.5 % with four;
   * the impedance is within 6 % and within 3 %, high both times, as a
     mesh that cannot follow the charge's rise at the strip's edges
     must be, and extrapolated from the two as an error of first order
     it is within 0.5 %;
   * the gap sees a resistance that is not negative.
   Measured: 0.68 % and 0.08 %; 5.2 % and 2.6 %; 0.03 %. (Eight cells
   across, on a line of 120 mm: 0.09 % and 1.2 %.)
5. Refusals, each a ``ValueError``: a triangle that is not horizontal,
   metal on a ground plane, and a rule in which near pairs are only the
   touching ones.
"""
import sys
import time
import warnings

import numpy as np
from scipy.optimize import least_squares

import board
import dense
import excitation
import layered
import quadrature as quad
import surfmesh
from dense import C0, ETA0

K0 = 2.0 * np.pi
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def off(z, ref):
    return float(np.abs(z - ref).max() / np.abs(ref).max())


def refused(call, *args, **kw):
    try:
        call(*args, **kw)
    except ValueError:
        return True
    return False


warnings.simplefilter('error', RuntimeWarning)
started = time.time()

# ---- 1. air -------------------------------------------------------------------
air = layered.Kernel(layered.Stack(), K0)
miss = []
for lx, ly, nx, ny, zc in [(0.4, 0.3, 6, 5, 0.0), (0.4, 0.05, 16, 2, 0.13)]:
    rwg = surfmesh.RWG(surfmesh.plate(lx, ly, nx, ny, center=(0.0, 0.0, zc)))
    miss.append(off(board.assemble(rwg, air, tol=1e-9),
                    dense.assemble(rwg, K0)))
check('air throughout: the free-space matrix', max(miss) < 1e-10,
      '%.1e on the interface, %.1e off it' % tuple(miss))

# ---- 2. a ground plane under air ----------------------------------------------
ground = layered.Kernel(layered.Stack(below='pec'), K0)


def mirrored(mesh, rules=None):
    """The mesh over a ground plane at ``z = 0`` by free space: its own
    matrix less its coupling to its mirror image."""
    image = surfmesh.TriMesh(mesh.v * [1.0, 1.0, -1.0], mesh.t)
    one, two = surfmesh.RWG(mesh), surfmesh.RWG(surfmesh.concatenate(
        [mesh, image]))
    z = dense.assemble(two, K0, rules=rules)
    key = {tuple(sorted(e)): i for i, e in enumerate(two.edge)}
    own = np.array([key[tuple(sorted(e))] for e in one.edge])
    img = np.array([key[tuple(sorted(e + mesh.nv))] for e in one.edge])
    s_own = np.where(two.tri_p[own] == one.tri_p, 1.0, -1.0)
    s_img = np.where(two.tri_p[img] == one.tri_p + mesh.nt, 1.0, -1.0)
    return one, (z[np.ix_(own, own)] * np.outer(s_own, s_own)
                 - z[np.ix_(own, img)] * np.outer(s_own, s_img))


for h, gate in ((0.2, 1e-8), (0.03, 1e-6)):
    rwg, ref = mirrored(surfmesh.plate(0.4, 0.3, 6, 5, center=(0, 0, h)))
    miss = [off(board.assemble(rwg, ground, tol=1e-9, reach=reach), ref)
            for reach in (None, 0.0)]
    check('a ground plane %.2g cells under a plate: its image'
          % (h / (0.4 / 6)), max(miss) < gate,
          '%.1e, and %.1e with the image in the table' % tuple(miss))
mesh = surfmesh.plate(0.4, 0.3, 6, 5, center=(0, 0, 0.004))
rwg, ref = mirrored(mesh, dense.Rules(near=20))
z = board.assemble(rwg, ground, tol=1e-9)
miss, coarse = off(z, ref), off(z, mirrored(mesh)[1])
check('  a seventeenth of a cell: free space with a finer rule',
      miss < 1e-6 and coarse > 100 * miss,
      '%.1e (%.1e with its own rule)' % (miss, coarse))
two = surfmesh.concatenate([
    surfmesh.plate(0.4, 0.3, 6, 5, center=(0.0, 0.0, 0.05)),
    surfmesh.plate(0.3, 0.2, 5, 3, center=(0.12, 0.03, 0.08))])
rwg, ref = mirrored(two, dense.Rules(near=20))
miss = off(board.assemble(rwg, ground, tol=1e-9,
                          rules=dense.Rules(near=20)), ref)
coarse = off(board.assemble(rwg, ground, tol=1e-9), ref)
check('  two plates at two heights, one partly over the other',
      miss < 1e-6 and coarse < 1e-4,
      '%.1e (%.1e with the rule of degree 8)' % (miss, coarse))

# ---- 3. a slab on a ground plane ----------------------------------------------
H = 0.02
slab = layered.Kernel(layered.Stack([(4.3, H, 0.02)], below='pec'), K0)
mesh = surfmesh.plate(0.5, 0.3, 8, 5, center=(0, 0, H))
rwg = surfmesh.RWG(mesh)
z, m0 = board.assemble(rwg, slab, scalar=True)
bo, wo = quad.symmetric(dense.Rules().far)
pts = np.einsum('ab,qbk->qak', bo, mesh.tv)[..., :2]
picked = [(0, mesh.nt - 1), (3, 40), (10, 71), (25, 60), (5, 33), (70, 12)]
ref = np.array([wo @ slab(np.linalg.norm(
    pts[p][:, None, :] - pts[q][None, :, :], axis=2), H, H)[1] @ wo
    for p, q in picked])
got = np.array([m0[p, q] for p, q in picked])
miss = np.abs(got - ref).max() / np.abs(ref).max()
check('a slab: K_Phi over pairs apart, from the integrals', miss < 1e-5,
      '%.1e' % miss)
p, q, kind, loc = dense.near_pairs(mesh, dense.Rules().near_factor)
close = np.flatnonzero(kind == 0)[::29]
table = slab.table(H, H, 0.7)
b20, w20 = quad.symmetric(20)
pts = np.einsum('ab,qbk->qak', b20, mesh.tv)[..., :2]
ref = np.array([w20 @ table(np.linalg.norm(
    pts[i][:, None, :] - pts[j][None, :, :], axis=2))[1] @ w20
    for i, j in zip(p[close], q[close])])
coarse = np.abs(m0[p[close], q[close]] - ref).max() / np.abs(ref).max()
m20 = board.assemble(rwg, slab, scalar=True, rules=dense.Rules(near=20))[1]
miss = np.abs(m20[p[close], q[close]] - ref).max() / np.abs(ref).max()
check('  and over near pairs that do not touch, by a finer rule',
      miss < 1e-6 and coarse < 1e-4,
      '%.1e over %d pairs (%.1e with the rule of degree 8)'
      % (miss, len(close), coarse))
miss = np.abs(z - z.T).max() / np.abs(z).max()
check('  the matrix is symmetric', miss < 1e-6, '%.1e' % miss)

# ---- 4. a microstrip line -----------------------------------------------------
H, ER, W, LENGTH, FREQ = 0.5e-3, 4.3, 0.97e-3, 100e-3, 2e9
U = W / H
a = (1.0 + np.log((U ** 4 + (U / 52.0) ** 2) / (U ** 4 + 0.432)) / 49.0
     + np.log(1.0 + (U / 18.1) ** 3) / 18.7)
b = 0.564 * ((ER - 0.9) / (ER + 3.0)) ** 0.053
EE = 0.5 * (ER + 1.0) + 0.5 * (ER - 1.0) * (1.0 + 10.0 / U) ** (-a * b)
Z0 = (ETA0 / (2.0 * np.pi) * np.log(
    (6.0 + (2.0 * np.pi - 6.0) * np.exp(-(30.666 / U) ** 0.7528)) / U
    + np.sqrt(1.0 + (2.0 / U) ** 2)) / np.sqrt(EE))
k0 = 2.0 * np.pi * FREQ / C0
line = layered.Kernel(layered.Stack([(ER, H)], below='pec'), k0)


def wave(nx, ny):
    """``(eps_eff, Z0, misfit, Zin)`` of the line's wave."""
    rwg = surfmesh.RWG(surfmesh.plate(LENGTH, W, nx, ny, center=(0, 0, H)))
    z, m0 = board.assemble(rwg, line, scalar=True)
    port = excitation.DeltaGap(rwg, excitation.edges_on_plane(rwg, 0, 0.0),
                               direction=[1, 0, 0])
    coef = np.linalg.solve(z, port.rhs(1.0))
    xs = LENGTH / nx * np.arange(1, nx // 2)
    cur = np.array([excitation.DeltaGap(
        rwg, excitation.edges_on_plane(rwg, 0, x), direction=[1, 0, 0]
    ).current(coef) for x in xs])
    volt = board.potential(rwg, line, m0, coef)
    xt = rwg.mesh.centroid[:, 0]
    ki = (xs > 4 * W) & (xs < 0.5 * LENGTH - 4 * W)
    kv = (xt > 4 * W) & (xt < 0.5 * LENGTH - 4 * W)

    def amplitudes(par):
        bb, ell = par[0] + 1j * par[1], par[2]
        si, cv = np.sin(bb * (ell - xs[ki])), np.cos(bb * (ell - xt[kv]))
        return (np.vdot(si, cur[ki]) / np.vdot(si, si),
                np.vdot(cv, volt[kv]) / np.vdot(cv, cv), si, cv)

    def residual(par):
        i0, v0, si, cv = amplitudes(par)
        ri = (cur[ki] - i0 * si) / np.abs(cur[ki]).max()
        rv = (volt[kv] - v0 * cv) / np.abs(volt[kv]).max()
        return np.concatenate([ri.real, ri.imag, rv.real, rv.imag])

    fit = least_squares(residual, [k0 * np.sqrt(0.5 * (ER + 1.0)), 0.0,
                                   0.5 * LENGTH], x_scale=[k0, k0, LENGTH])
    i0, v0 = amplitudes(fit.x)[:2]
    return ((fit.x[0] / k0) ** 2, 1j * v0 / i0,
            float(np.sqrt(np.mean(fit.fun ** 2))), 1.0 / port.current(coef))


coarse, fine = wave(100, 2), wave(100, 4)
check('a microstrip line: the current and the potential are a wave',
      max(coarse[2], fine[2]) < 1e-3,
      'misfit %.1e and %.1e' % (coarse[2], fine[2]))
check('  whose impedance is real',
      max(abs(w[1].imag) / w[1].real for w in (coarse, fine)) < 1e-3,
      '%.3f %+.3fj ohm' % (fine[1].real, fine[1].imag))
miss = [100 * (w[0] / EE - 1.0) for w in (coarse, fine)]
check('  effective permittivity: Hammerstad and Jensen\'s',
      abs(miss[0]) < 1.0 and abs(miss[1]) < 0.5,
      '%.4f and %.4f against %.4f: %+.2f %% and %+.2f %%'
      % (coarse[0], fine[0], EE, *miss))
miss = [100 * (w[1].real / Z0 - 1.0) for w in (coarse, fine)]
check('  impedance: theirs, from above',
      0 < miss[1] < 3.0 and miss[1] < miss[0] < 6.0,
      '%.2f and %.2f against %.2f ohm: %+.2f %% and %+.2f %%'
      % (coarse[1].real, fine[1].real, Z0, *miss))
limit = 2.0 * fine[1].real - coarse[1].real
check('  and extrapolated from the two meshes',
      abs(limit / Z0 - 1.0) < 5e-3,
      '%.2f ohm: %+.2f %%' % (limit, 100 * (limit / Z0 - 1.0)))
check('  the gap sees no negative resistance',
      coarse[3].real >= 0.0 and fine[3].real >= 0.0,
      '%.3f %+.2fj ohm' % (fine[3].real, fine[3].imag))

# ---- 5. refusals --------------------------------------------------------------
tilted = surfmesh.RWG(surfmesh.box(0.2, 0.2, 0.1, 2))
flat = surfmesh.RWG(surfmesh.plate(0.2, 0.2, 2, 2))
check('refusals',
      refused(board.assemble, tilted, air)
      and refused(board.assemble, flat, ground)
      and refused(board.assemble, flat, air,
                  rules=dense.Rules(near_factor=1.0)))

print('%.0f s' % (time.time() - started))
if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
