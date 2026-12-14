# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""GMRES, full and restarted (src/krylov.py).

A dense complex system of 400 unknowns that full GMRES takes some tens
of iterations over, in double precision, so that the residual the
recurrence reports can be held to the true one closely; then the half
cylinder two wavelengths across through ``Operator.solve``.

Gates
-----
1. ``restart=None`` is full GMRES, and a cycle longer than the solve
   changes nothing: the same iterations and the same answer, bit for
   bit.
2. Restarted, with cycles of 10 and 20: it converges, takes no fewer
   iterations than full GMRES, returns the solution, and the residual
   it reports at the end is the true one.
3. The reported residual never rises, across a restart or within a
   cycle.
4. A restart begins from the true residual: stopped at the end of its
   first cycle and of its second, the residual reported is the true
   residual of the iterate returned (the residual is formed from the
   cycle's basis, with no product).
5. ``maxit`` counts the iterations of all cycles together, and the
   callback is handed 1, 2, 3, ... across them.
6. With a right preconditioner the restarted iteration solves the
   ORIGINAL system and reports its residual; ``flexible=True`` with the
   same preconditioner gives the same count and the same answer.
7. Memory: a cycle of ``k`` holds ``k + 1`` vectors of basis and a
   handful more, whatever ``maxit`` is.
8. ``Operator.solve(restart=10)`` on the half cylinder reaches 1e-4 (the
   true residual, through the single-precision operator) with a current
   within 2e-3 of full GMRES's.
"""
import os
import sys
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'src'))
import excitation as exc        # noqa: E402
import farfield as ff           # noqa: E402
import krylov                   # noqa: E402
import mlfmm                    # noqa: E402
import surfmesh as tm           # noqa: E402

fails = []


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


rng = np.random.default_rng(7)
N = 400
A = (np.diag(1.0 + 2.0 * rng.random(N) + 1.0j * rng.random(N))
     + 0.9 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
     / np.sqrt(N))
B = rng.standard_normal(N) + 1j * rng.standard_normal(N)
EXACT = np.linalg.solve(A, B)
TOL = 1e-9


def true(x, a=A, b=B):
    return float(np.linalg.norm(b - a @ x) / np.linalg.norm(b))


# 1
x_full, its_full, res_full = krylov.gmres(A, B, tol=TOL, maxit=300)
x_long, its_long, _ = krylov.gmres(A, B, tol=TOL, maxit=300,
                                   restart=its_full + 3)
x_cap, its_cap, _ = krylov.gmres(A, B, tol=TOL, maxit=300, restart=300)
check('1 full GMRES converges', its_full < 300 and true(x_full) < 1.01 * TOL,
      '%d iterations, true residual %.1e' % (its_full, true(x_full)))
check('1 a cycle longer than the solve changes nothing',
      its_long == its_full and np.array_equal(x_long, x_full)
      and its_cap == its_full and np.array_equal(x_cap, x_full))

# 2, 3
for k in (20, 10):
    x, its, res = krylov.gmres(A, B, tol=TOL, maxit=2000, restart=k)
    check('2 restart %d converges to the solution' % k,
          its < 2000 and its >= its_full and rel(x, EXACT) < 1e-7
          and abs(true(x) - res[-1]) < 1e-12,
          '%d iterations (full %d), %.1e from the solution, reported '
          '%.3e, true %.3e' % (its, its_full, rel(x, EXACT), res[-1],
                               true(x)))
    rise = float(np.max(np.diff(res) / res[:-1]))
    check('3 restart %d: the residual never rises' % k, rise < 1e-10,
          'largest step %+.1e of itself' % rise)

# 4
for cycles in (1, 2):
    x, its, res = krylov.gmres(A, B, tol=TOL, maxit=10 * cycles, restart=10)
    check('4 the residual after %d cycle(s) of 10 is the true one' % cycles,
          its == 10 * cycles and abs(true(x) - res[-1]) < 1e-12 * res[-1]
          + 1e-13,
          'reported %.6e, true %.6e' % (res[-1], true(x)))

# 5
seen = []
x, its, res = krylov.gmres(A, B, tol=1e-30, maxit=25, restart=10,
                           callback=lambda j, r: seen.append(j))
check('5 maxit counts every cycle; the callback counts on',
      its == 25 and len(res) == 25 and seen == list(range(1, 26)))

# 6
M = np.diag(1.0 / np.diag(A))
x_m, its_m, res_m = krylov.gmres(A, B, tol=TOL, maxit=2000, m=M, restart=10)
x_f, its_f, res_f = krylov.gmres(A, B, tol=TOL, maxit=2000, m=M, restart=10,
                                 flexible=True)
check('6 preconditioned, restart 10: the original system',
      its_m < 2000 and rel(x_m, EXACT) < 1e-7
      and abs(true(x_m) - res_m[-1]) < 1e-12,
      '%d iterations, %.1e from the solution' % (its_m, rel(x_m, EXACT)))
check('6 flexible gives the same', its_f == its_m and rel(x_f, x_m) < 1e-10,
      '%d iterations, %.1e apart' % (its_f, rel(x_f, x_m)))


# 7
class Diagonal(object):
    def __init__(self, d):
        self.d = d

    def __matmul__(self, v):
        return self.d * v


BIG = 100000
d = 1.0 + 4.0 * rng.random(BIG) + 0.5j * rng.random(BIG)
rhs = rng.standard_normal(BIG) + 0j
peak = {}
for k in (10, 30):
    tracemalloc.start()
    x, its, res = krylov.gmres(Diagonal(d), rhs, tol=1e-12, maxit=400,
                               restart=k)
    peak[k] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    check('7 restart %d holds %d vectors and a handful' % (k, k + 1),
          peak[k] < (k + 9) * 16 * BIG and its > k,
          '%.1f vectors at the highest, %d iterations'
          % (peak[k] / (16.0 * BIG), its))

# 8
LAM = 299792458.0 / 10e9
K0 = 2.0 * np.pi / LAM
a = LAM
rwg = tm.RWG(tm.cylinder_arc(a, 2.0 * a, int(round(np.pi * a / (LAM / 10))),
                             int(round(2.0 * a / (LAM / 10)))))
op = mlfmm.Operator(rwg, K0, single=True, store=6)
rhat, that, _ = ff.directions(np.radians(70.0), np.radians(150.0))
b = exc.plane_wave(rwg, K0, -rhat, that)[0]
x0, its0, _ = op.solve(b)
x1, its1, _ = op.solve(b, restart=10)
t1 = float(np.linalg.norm(op @ x1 - b) / np.linalg.norm(b))
check('8 Operator.solve(restart=10) on the half cylinder',
      its0 <= its1 < 3 * its0 and t1 < 1.5e-4 and rel(x1, x0) < 2e-3,
      '%d iterations (full %d), true residual %.1e, current %.1e from '
      'full GMRES\'s' % (its1, its0, t1, rel(x1, x0)))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
