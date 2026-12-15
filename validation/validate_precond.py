# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Preconditioned GMRES and the preconditioners built from the near
matrix (src/krylov.py, src/precond.py, src/threads.py).

The body is the half cylinder two wavelengths across at 10 GHz, lambda/10
(1809 unknowns), on quarter-wavelength leaves, with a wave arriving from
20 degrees above the plane z = 0 at azimuth 150 degrees.

Gates
-----
1. ``threads.blas`` sets the BLAS thread count for a block and puts back
   what was there, in EVERY OpenBLAS the process has loaded and under
   whichever name its functions go by: NumPy and SciPy from ``pip``
   bring one each, named ``scipy_openblas_...``, and one that is missed
   leaves the kernels' preconditioner thirty times slower. The loaded
   libraries are found here by the validator's own reading of the
   process's map. Where no OpenBLAS is loaded at all, thread control is
   reported as not checked, not failed.
2. Right-preconditioned GMRES on a small dense system: with the exact
   inverse it converges in one iteration to the solution; with a rough
   one it returns the solution of the ORIGINAL system and its recurrence
   residual is that system's; ``flexible=True`` with a fixed
   preconditioner gives the same count and the same answer.
3. ``block_diagonal`` is the inverse of each leaf box's own block of the
   oracle's matrix.
4. ``near_inverse``: for every box, the near matrix restricted to the
   box's group times the box's columns of the preconditioner is columns
   of the identity: a right inverse on the group. (The EFIE's matrix is
   symmetric, so its rows do the same from the left;
   ``validate_mlfmm_cfie.py`` has the matrix for which they do not.) It
   lies on the near matrix's pattern, and its memory is counted as its
   values, with index arrays of its own unless it uses the near
   matrix's, which it does when the compiled kernel builds it
   (``validate_setup.py``).
5. What they do to the iteration count, to 1e-4. Measured 2026-12-10:
   173 without, 21 with the near inverse, 224 with the block diagonal,
   which is worse than nothing. The gate is on the near inverse (under a
   quarter of the count without) and on the answer: the preconditioned
   currents are the unpreconditioned one to 1e-3, and all three are the
   oracle's direct solution to the accuracy of quarter-wavelength leaves
   (5e-3; measured 3.2e-3, 3.1e-3 and 3.2e-3).
6. Inner-outer: flexible GMRES with ten inner iterations returns the same
   answer, and counts its matvecs.
7. ``Operator.solve`` is that GMRES with the near inverse unless told
   otherwise (the default, ruled 2026-12-11): the same count and answer
   as gate 5's; ``preconditioner=None`` is gate 5's unpreconditioned
   solve; the preconditioner is built once and its cost recorded; an
   operator built without its near matrix refuses.
"""
import sys

import numpy as np

import dense
import excitation as exc
import farfield as ff
import kernels
import krylov
import mlfmm
import precond
import surfmesh as tm
import threads

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
ORACLE = dense.Rules()      # the oracle's rules in the near matrix: what the
#                             numbers recorded above were measured with
rng = np.random.default_rng(4)


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---- 1: thread control -------------------------------------------------------
def loaded_openblas():
    """A getter of the thread count for every OpenBLAS in this process,
    found without ``threads``: ``[(file name, getter)]``."""
    import ctypes
    import scipy.linalg                 # noqa: F401  (loads SciPy's)
    paths = sorted({tok for line in open('/proc/self/maps')
                    for tok in line.split()
                    if '.so' in tok and 'openblas' in tok.lower()})
    out = []
    for path in paths:
        lib = ctypes.CDLL(path)
        for name in ('openblas_get_num_threads',
                     'openblas_get_num_threads64_',
                     'scipy_openblas_get_num_threads',
                     'scipy_openblas_get_num_threads64_'):
            if hasattr(lib, name):
                out.append((path.rsplit('/', 1)[-1], getattr(lib, name)))
                break
    return out


theirs = loaded_openblas()
before = threads.get()
if not theirs:
    print('   (no OpenBLAS is loaded: thread control is not checked)')
else:
    check('threads finds the OpenBLAS that is loaded',
          before is not None, ', '.join(name for name, _ in theirs))
    was = [int(g()) for _, g in theirs]
    with threads.blas(1) as inside:
        during = threads.get()
        each = [int(g()) for _, g in theirs]
    check('threads.blas(1): one thread inside, restored after',
          inside == 1 and during == 1 and threads.get() == before,
          '%s before and after' % before)
    check('in every OpenBLAS that is loaded',
          each == [1] * len(theirs) and [int(g()) for _, g in theirs] == was,
          '%d of them: %s inside, %s after' % (len(theirs), each, was))

# ---- 2: preconditioned GMRES on a dense system -------------------------------
n = 120
a = np.eye(n) * 3 + 0.4 * (rng.standard_normal((n, n))
                           + 1j * rng.standard_normal((n, n)))
b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
x_ref = np.linalg.solve(a, b)
x, its, resid = krylov.gmres(a, b, tol=1e-10, m=np.linalg.inv(a))
check('exact inverse on the right: one iteration, the solution',
      its == 1 and rel(x, x_ref) < 1e-10, '%d, %.1e' % (its, rel(x, x_ref)))
rough = np.linalg.inv(a + 0.3 * rng.standard_normal((n, n)))
x0, its0, _ = krylov.gmres(a, b, tol=1e-10)
x1, its1, resid1 = krylov.gmres(a, b, tol=1e-10, m=rough)
true = np.linalg.norm(b - a @ x1) / np.linalg.norm(b)
check('a rough inverse: the original system is what is solved',
      rel(x1, x_ref) < 1e-8 and its1 < its0
      and abs(true - resid1[-1]) < 1e-12,
      '%d iterations for %d; residual %.1e' % (its1, its0, true))
x2, its2, resid2 = krylov.gmres(a, b, tol=1e-10, m=rough, flexible=True)
check('flexible with a fixed preconditioner: the same count and answer',
      its2 == its1 and rel(x2, x1) < 1e-10)

# ---- the half cylinder -------------------------------------------------------
A = LAM
rwg = tm.RWG(tm.cylinder_arc(A, 2 * A, int(round(np.pi * A / (0.1 * LAM))),
                             20))
z = dense.assemble(rwg, K)
op = mlfmm.Operator(rwg, K, rules=ORACLE)      # quarter-wavelength leaves
o, start = op.order, op.tree.start
zs = z[np.ix_(o, o)]
rhat, that, phat = ff.directions(np.radians(70.0), np.radians(150.0))
v = exc.plane_wave(rwg, K, -rhat, that)[0]
i_ref = np.linalg.solve(z, v)

# ---- 3: block diagonal -------------------------------------------------------
m_block = precond.block_diagonal(op)
u = rng.standard_normal(rwg.n) + 1j * rng.standard_normal(rwg.n)
y = (m_block @ u)[o]
worst = 0.0
for bx in range(len(start) - 1):
    sl = slice(start[bx], start[bx + 1])
    worst = max(worst, rel(zs[sl, sl] @ y[sl], u[o][sl]))
check("block diagonal: the inverse of each box's own block", worst < 1e-10,
      '%.1e over %d boxes' % (worst, len(start) - 1))

# ---- 4: near inverse ---------------------------------------------------------
m_near = precond.near_inverse(op)
near = op.near
right = m_near.mat.tocsc()                     # what is applied, by columns
worst = 0.0
for bx in range(len(start) - 1):
    lo = near.indptr[start[bx]]
    cols = near.indices[lo:near.indptr[start[bx] + 1]]
    group = near[cols][:, cols].toarray()
    mine = right[:, start[bx]:start[bx + 1]][cols].toarray()
    eye = np.zeros_like(mine)
    own = np.searchsorted(cols, np.arange(start[bx], start[bx + 1]))
    eye[own, np.arange(len(own))] = 1.0
    worst = max(worst, np.abs(group @ mine - eye).max())
check("near inverse: a box's columns invert the near matrix on its group",
      worst < 1e-8, '%.1e' % worst)
shared = np.shares_memory(m_near.mat.indices, near.indices)
by_kernel = (kernels.setup(op.lib) is not None
             and kernels.lapack_gesv() is not None)
check("... on the near matrix's pattern; its memory counted as it is held",
      m_near.mat.nnz == near.nnz
      and np.array_equal(m_near.mat.indices, near.indices)
      and np.array_equal(m_near.mat.indptr, near.indptr)
      and shared == by_kernel
      and m_near.bytes == near.data.nbytes + (
          0 if shared else near.indices.nbytes + near.indptr.nbytes),
      "the near matrix's index arrays" if shared else 'index arrays of its '
      'own')

# ---- 5: iteration counts -----------------------------------------------------
res, cur = {}, {}
for name, m in (('none', None), ('near', m_near), ('block', m_block)):
    cur[name], its, resid = krylov.gmres(op, v, tol=1e-4, maxit=600, m=m)
    res[name] = (its, rel(cur[name], i_ref),
                 np.linalg.norm(op @ cur[name] - v) / np.linalg.norm(v))
    print('   %-6s %4d iterations; current against the oracle %.1e; '
          'true residual %.1e' % ((name,) + res[name]))
check('near inverse: under a quarter of the iterations without',
      4 * res['near'][0] < res['none'][0],
      '%d for %d' % (res['near'][0], res['none'][0]))
same = max(rel(cur['near'], cur['none']), rel(cur['block'], cur['none']))
check('... and the same answer as without',
      same < 1e-3 and max(r[2] for r in res.values()) < 1.5e-4,
      '%.1e apart' % same)
check("... which is the oracle's, to the accuracy of these leaves",
      max(r[1] for r in res.values()) < 5e-3,
      '%.1e' % max(r[1] for r in res.values()))

# ---- 6: inner-outer ----------------------------------------------------------
inner = precond.Inner(op, 10, m=m_near)
x, its, resid = krylov.gmres(op, v, tol=1e-4, maxit=50, m=inner,
                             flexible=True)
check('inner-outer: the same answer, matvecs counted',
      rel(x, cur['none']) < 1e-3 and inner.matvecs == 10 * its,
      '%d outer, %d inner matvecs, %.1e apart'
      % (its, inner.matvecs, rel(x, cur['none'])))

# ---- 7: the operator's own solve ----------------------------------------------
x, its, resid = op.solve(v)
check('Operator.solve: the near inverse by default',
      its == res['near'][0] and rel(x, cur['near']) < 1e-12,
      '%d iterations' % its)
first = op.preconditioner()
check('... built once, its time and memory recorded',
      op.preconditioner() is first and 'preconditioner' in op.times
      and op.bytes['preconditioner'] == m_near.bytes)
x, its, resid = op.solve(v, preconditioner=None, restart=None)
check('... preconditioner=None: the unpreconditioned solve',
      its == res['none'][0] and rel(x, cur['none']) < 1e-12,
      '%d iterations' % its)
x, its, resid = op.solve(v, preconditioner=m_block, restart=None)
check('... or any right preconditioner handed to it',
      its == res['block'][0], '%d iterations' % its)
bare = mlfmm.Operator(rwg, K, near=False)
try:
    bare.solve(v)
    refused = False
except ValueError:
    refused = True
check('... refused by an operator built without its near matrix', refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
