# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The pair integrals on a CUDA device, streamed (src/backend.py,
``dense.Streamer``, ``mlfmm.near_matrix(device=True)``), against the host.

Needs CuPy and a device; SKIPs without. The host's code is the
reference: the device runs the same functions on its own arrays, so
every gate here is the device against the host, and the host is NumPy
(the compiled kernels, if built, are kept out; ``validate_kernels.py``
has the device together with them).

Gates
-----
1. Selection. A caller's argument comes before the environment;
   ``GLINT_GPU=0`` is the host and ``GLINT_GPU=1`` a device when nothing
   is said; host arrays get NumPy and device arrays CuPy. The budget
   honours ``megabytes`` and ``GLINT_GPU_MEM``. ``backend.limit`` makes
   an allocation beyond it fail as out of memory, and puts the pool's
   own limit back.
2. The closed-form potential integrals (``potint.integrals``) for points
   around, in the plane of and on the edge lines of random triangles:
   every member to 1e-12 of the host's.
3. The blocks of singular and nearly singular pairs
   (``dense._near_group``), for each way two triangles can touch and for
   close ones that do not, with the default rules and the oracle's: the
   EFIE's to 1e-12 and the MFIE's to 1e-10. Measured 2026-12-11: 9e-16
   and 6e-15 on these pairs (4e-15 and 2e-12 over every near pair of a
   sphere 4 wavelengths across).
4. The blocks of ordinary pairs (``dense._far_pairs``), EFIE and MFIE,
   to 1e-13.
5. Streaming. With a budget of 2 MB the same pairs go through in tens of
   batches, under a pool held to that budget, the geometry sent batch by
   batch, and the blocks are those of a single batch to 1e-13.
6. A batch too large for the device is halved and tried again: with the
   batch size forced far over a 2 MB pool the answer is the same and
   ``retries`` says it happened.
7. The near matrix through the device is the host's to 1e-11, for the
   EFIE on a half cylinder and for a cube on the CFIE with a plate on
   the EFIE; held to 8 MB it is the same again; ``stats`` names the
   device and counts the batches. With ``GLINT_GPU=0`` and nothing said
   it is made on the host.
8. An operator made on the device solves as the host's does: the same
   iteration count and the same current to 1e-8.
9. Meshes with junctions (``validate_junction.py``): the near matrix
   through the device is the host's to 1e-11 for the EFIE on a plate
   with a fin, and for the CFIE on a box with a fin, where twelve
   triangles have rows of both kinds and their blocks are kept apart
   until they are shared out; held to 64 MB it is the same. Measured
   2026-12-14: 8e-16 for all four.
"""
import os
import sys
import warnings

import numpy as np

import backend
import dense
import excitation as exc
import farfield as ff
import mlfmm
import potint
import quadrature as quad
import surfmesh as tm
from formulation import Formulation
from junction_shapes import box_fin, tee

xp = backend.device(False if os.environ.get('GLINT_GPU') == '0' else None)
if xp is None:
    print('SKIP: no CUDA device (CuPy does not import, reports none, or '
          'GLINT_GPU=0)')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
rng = np.random.default_rng(23)
print('   device: %s, %.1f GB free' % (backend.name(xp),
                                       backend.free(xp) / 1e9))


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ---- 1: selection and memory ---------------------------------------------------
saved = {key: os.environ.pop(key, None) for key in ('GLINT_GPU',
                                                    'GLINT_GPU_MEM')}
ok = backend.device(False) is None and backend.device(True) is xp
os.environ['GLINT_GPU'] = '0'
ok = ok and backend.device() is None and backend.device(True) is xp
os.environ['GLINT_GPU'] = '1'
ok = ok and backend.device() is xp and backend.device(False) is None
del os.environ['GLINT_GPU']
ok = ok and backend.device() is xp
check('selection: the argument, then GLINT_GPU, then what is there', ok)
check('array module: NumPy for host arrays, CuPy for device arrays',
      backend.array_module(np.zeros(2)) is np
      and backend.array_module(np.zeros(2), xp.zeros(2)) is xp
      and isinstance(backend.to_host(xp.arange(3)), np.ndarray))
os.environ['GLINT_GPU_MEM'] = '48'
ok = backend.budget(xp) == 48_000_000 and backend.budget(xp, 5) == 5_000_000
del os.environ['GLINT_GPU_MEM']
check('budget: megabytes, GLINT_GPU_MEM, or six tenths of what is free',
      ok and 0 < backend.budget(xp) <= 0.6 * backend.free(xp) + 1)
pool = xp.get_default_memory_pool()
before = pool.get_limit()
with backend.limit(xp, 8e6):
    held = xp.zeros(500_000)                       # 4 MB: fits
    try:
        xp.zeros(1_000_000)                        # 8 MB more: does not
        oom = False
    except Exception as err:
        oom = backend.is_oom(err)
    del held
check('limit: over the budget is out of memory; the pool is put back',
      oom and pool.get_limit() == before)
for key, val in saved.items():
    if val is not None:
        os.environ[key] = val

# ---- 2: the potential integrals -------------------------------------------------
tri = rng.standard_normal((400, 3, 3))
pts = tri.mean(axis=1) + 0.7 * rng.standard_normal((400, 3))
nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
pts[100:200] -= (np.einsum('nk,nk->n', pts[100:200] - tri[100:200, 0],
                           nrm[100:200])
                 / np.einsum('nk,nk->n', nrm[100:200], nrm[100:200])
                 )[:, None] * nrm[100:200]          # in the plane
pts[200:300] = tri[200:300, 1] + 1.7 * (tri[200:300, 2] - tri[200:300, 1])
#                                                   on an edge line, outside
host = potint.integrals(pts, tri)
dev = potint.integrals(xp.asarray(pts), xp.asarray(tri))
worst = max([rel(backend.to_host(getattr(dev, f)), getattr(host, f))
             for f in ('n', 'w0', 'rho', 'gs')]
            + [rel(backend.to_host(dev.S[i]), host.S[i]) for i in (-1, 1, 3)]
            + [rel(backend.to_host(dev.V[i]), host.V[i]) for i in (-1, 1, 3)])
# omega is the solid angle signed by the side the point is on. For a
# point put in the plane its height is rounding (0 or a few 1e-17 either
# way, and not the same on the two machines), so over the triangle
# itself omega is 0 or + or - 2 pi as that falls: it is compared off the
# plane only. (The solver never asks: only a triangle against itself has
# such points, and its MFIE block is not computed.)
om_d, om_h = backend.to_host(dev.omega), host.omega
flat = np.zeros(len(pts), dtype=bool)
flat[100:200] = True
off = np.abs(om_d[~flat] - om_h[~flat]).max()
check("potential integrals: the host's, in and out of the plane",
      worst < 1e-12 and off < 1e-12, '%.1e; omega %.1e' % (worst, off))

# ---- the mesh the pairs come from -----------------------------------------------
A = LAM
half = tm.RWG(tm.cylinder_arc(A, 2 * A, int(round(np.pi * A / (0.1 * LAM))),
                              20))
mixed = tm.RWG(tm.concatenate([
    tm.box(LAM, LAM, LAM, 10),
    tm.plate(LAM, LAM, 10, 10, center=(0.2 * LAM, 0.1 * LAM, 0.83 * LAM))]))
g = dense._Geom(mixed)
whole = dense.Streamer(g, xp, backend.budget(xp))._geometry(
    np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))[0]


def classes(rules):
    """The classes of near pair on the cube and the plate, with their
    outer rules, a few hundred of each at most."""
    p, q, kind, loc = dense.near_pairs(mixed.mesh, rules.near_factor)
    n = rules.touch
    out = [('the same triangle', kind == 3,
            quad.self_rule(n, n, rules.touch_q, rules.touch_q), True),
           ('a shared edge', (kind == 2) & (loc == 1),
            quad.edge_rule(1, n, n, rules.touch_q, rules.touch_q), False),
           ('a shared vertex', (kind == 1) & (loc == 2),
            quad.vertex_rule(2, n, n, rules.touch_q), False),
           ('close, apart', kind == 0, quad.symmetric(rules.near), False)]
    return [(name, p[m][:300], q[m][:300], rule, is_self)
            for name, m, rule, is_self in out]


# ---- 3: singular and nearly singular pairs ---------------------------------------
worst_e = worst_m = 0.0
for rules in (mlfmm.NEAR_RULES, dense.Rules()):
    for name, pp, qq, (bary, w), is_self in classes(rules):
        e0, m0 = dense._near_group(g, pp, qq, bary, w, K, dense.ETA0, rules,
                                   True, True, is_self)
        e1, m1 = dense._near_group(whole, xp.asarray(pp), xp.asarray(qq),
                                   bary, w, K, dense.ETA0, rules, True, True,
                                   is_self)
        worst_e = max(worst_e, rel(backend.to_host(e1), e0))
        if not is_self:                     # the MFIE's self block is zero
            worst_m = max(worst_m, rel(backend.to_host(m1), m0))
        else:
            worst_m = max(worst_m, float(np.abs(backend.to_host(m1)).max()))
check("near pairs, every class, both rule sets: the host's blocks",
      worst_e < 1e-12 and worst_m < 1e-10,
      'EFIE %.1e, MFIE %.1e' % (worst_e, worst_m))

# ---- 4: ordinary pairs -----------------------------------------------------------
nt = mixed.mesh.nt
pp = rng.integers(0, nt, 4000)
qq = (pp + rng.integers(40, nt - 40, 4000)) % nt
far = np.linalg.norm(mixed.mesh.centroid[pp] - mixed.mesh.centroid[qq],
                     axis=1) > 0.3 * LAM
pp, qq = pp[far], qq[far]
bo, wo = quad.symmetric(5)
ww = np.outer(wo, wo)
e0, m0 = dense._far_pairs(g, pp, qq, K, dense.ETA0, bo, ww, want_m=True)
e1, m1 = dense._far_pairs(whole, xp.asarray(pp), xp.asarray(qq), K,
                          dense.ETA0, bo, ww, want_m=True)
err = (rel(backend.to_host(e1), e0), rel(backend.to_host(m1), m0))
check("ordinary pairs: the host's blocks", max(err) < 1e-13,
      'EFIE %.1e, MFIE %.1e' % err)

# ---- 5: streaming ----------------------------------------------------------------
rules = mlfmm.NEAR_RULES
name, sp, sq, (bary, w), is_self = classes(rules)[1]
one = dense.Streamer(g, xp, backend.budget(xp))
e_one, m_one = one.near_group(sp, sq, bary, w, K, dense.ETA0, rules, True,
                              True, is_self)
f_one = one.far_pairs(pp, qq, K, dense.ETA0, bo, ww, want_m=True)
small = dense.Streamer(g, xp, 2e6)
with backend.limit(xp, small.budget):
    e_s, m_s = small.near_group(sp, sq, bary, w, K, dense.ETA0, rules, True,
                                True, is_self)
    f_s = small.far_pairs(pp, qq, K, dense.ETA0, bo, ww, want_m=True)
err = max(rel(e_s, e_one), rel(m_s, m_one), rel(f_s[0], f_one[0]),
          rel(f_s[1], f_one[1]))
check('streamed through 2 MB: many batches, the same blocks',
      one.batches == 2 and small.batches > 20 and err < 1e-13
      and not small._keep and one._keep,
      '%d batches for %d, %.1e apart' % (small.batches, one.batches, err))

# ---- 6: a batch too large for the device -------------------------------------------
greedy = dense.Streamer(g, xp, 2e6)
greedy._room = 4_000_000_000               # sized as if there were 4 GB
with backend.limit(xp, 2e6):
    e_g, m_g = greedy.near_group(sp, sq, bary, w, K, dense.ETA0, rules, True,
                                 True, is_self)
check('out of memory: the batch is halved and tried again',
      greedy.retries > 0 and rel(e_g, e_one) < 1e-13
      and rel(m_g, m_one) < 1e-13,
      '%d retries, %d batches' % (greedy.retries, greedy.batches))

# ---- 7: the near matrix ------------------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_mixed = Formulation(mixed, K, cfie='closed')
worst, stats = 0.0, {}
for rwg, choice in ((half, None), (mixed, on_mixed)):
    tree = mlfmm.Tree(rwg.mesh.v[rwg.edge].mean(axis=1), 0.25 * LAM)
    kw = dict(formulation=choice, compiled=False)     # NumPy, not the kernels
    n_host = mlfmm.near_matrix(rwg, K, tree, device=False, **kw)
    n_dev = mlfmm.near_matrix(rwg, K, tree, device=True, stats=stats, **kw)
    n_8 = mlfmm.near_matrix(rwg, K, tree, device=True, megabytes=8, **kw)
    worst = max(worst, rel(n_dev.data, n_host.data), rel(n_8.data, n_host.data))
check("near matrix through the device, whole and held to 8 MB: the host's",
      worst < 1e-11, '%.1e' % worst)
check('... and its record names the device and counts the batches',
      stats.get('device') == backend.name(xp) and stats['batches'] > 0
      and abs(stats['near'] + stats['ordinary'] + stats['rest']
              - stats['total']) < 1e-9, '%s, %d batches'
      % (stats.get('device'), stats.get('batches', 0)))
old = os.environ.get('GLINT_GPU')
os.environ['GLINT_GPU'] = '0'
quiet = {}
mlfmm.near_matrix(half, K, mlfmm.Tree(half.mesh.v[half.edge].mean(axis=1),
                                      0.25 * LAM), stats=quiet,
                  compiled=False)
if old is None:
    del os.environ['GLINT_GPU']
else:
    os.environ['GLINT_GPU'] = old
check('GLINT_GPU=0 and nothing said: made on the host',
      quiet['device'] == 'host' and 'batches' not in quiet)

# ---- 8: an operator made on the device ----------------------------------------------
rhat, that, phat = ff.directions(np.radians(60.0), np.radians(20.0))
ve, vm = exc.plane_wave(mixed, K, -rhat, that)
v = dense.combine(ve, vm, on_mixed.weight)
op_h = mlfmm.Operator(mixed, K, formulation=on_mixed, device=False,
                      compiled=False)
op_d = mlfmm.Operator(mixed, K, formulation=on_mixed, device=True,
                      compiled=False)
xh, it_h, _ = op_h.solve(v)
xd, it_d, _ = op_d.solve(v)
err = float(np.linalg.norm(xd - xh) / np.linalg.norm(xh))
check("an operator made on the device: the host's solve",
      op_d.near_stats['device'] == backend.name(xp)
      and op_h.near_stats['device'] == 'host' and it_d == it_h and err < 1e-8,
      '%d iterations, current %.1e apart' % (it_d, err))

# ---- 9: meshes with junctions ---------------------------------------------------------
worst, both = 0.0, 0
for mesh, cfie in ((tee(2.4 * LAM, 24, h=0.25), False),
                   (box_fin(1.2 * LAM, 12, h=0.25), True)):
    rwg = tm.RWG(mesh)
    choice = None
    if cfie:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            choice = Formulation(rwg, K, cfie='closed')
        both = int((dense.row_weights(rwg, choice.weight) < 0).sum())
    tree = mlfmm.Tree(mesh.v[rwg.edge].mean(axis=1), 0.25 * LAM)
    ref = mlfmm.near_matrix(rwg, K, tree, formulation=choice, device=False,
                            compiled=False)
    for megabytes in (None, 64):
        got = mlfmm.near_matrix(rwg, K, tree, formulation=choice, device=True,
                                compiled=False, megabytes=megabytes)
        worst = max(worst, float(np.linalg.norm(got.data - ref.data)
                                 / np.linalg.norm(ref.data)))
check("junctions: the near matrix through the device is the host's",
      worst < 1e-11 and both == 12,
      '%.1e; %d triangles with rows of both kinds' % (worst, both))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
