# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Triangle quadrature rules: polynomial exactness and the graded rules.

Gates
-----
1. Every symmetric rule integrates every monomial of its degree exactly.
   The Dunavant rules are tabulated to 15 digits, so "exactly" is 2e-14;
   the closed-form and conical rules are held to 1e-14.
2. Every rule has positive weights summing to one and points inside the
   triangle.
3. The conical rule is exact to degree 2n-1 and NOT to 2n (so the degree
   claim is tight, not merely satisfied).
4. The corner rule integrates the three behaviours it exists for --
   d*log(d) and log(d) in the distance d to its graded edge, rho*log(rho)
   in the distance to its vertex -- far better than a symmetric rule of
   the same size. Grading costs polynomial exactness, so the sizes the
   solver uses are also held to degree 5 here.
5. ``self_rule``, ``edge_rule`` and ``vertex_rule`` are rules on the
   whole triangle (weights sum to one, degree 5 exact) and are graded
   toward the right features, for every choice of edge or vertex.

Measured 2026-12-10, corner(n, n, q, q), error in (1/A) Int:
     q   n   d*log(d)   log(d)    rho*log(rho)  degree 5
     2   8   9.8e-08    2.0e-04   2.2e-09       8.9e-16
     2  12   4.2e-09    4.1e-05   1.8e-11       2.2e-16
     3   8   1.6e-09    8.3e-06   6.3e-11       6.6e-07
     3  10   1.2e-10    2.3e-06   9.4e-13       8.4e-12
     3  12   1.4e-11    8.0e-07   3.3e-14       2.2e-16
     3  16   4.6e-13    1.5e-07   2.8e-16       8.9e-16
     4  12   1.6e-13    2.5e-08   7.8e-16       1.7e-11
     4  16   1.2e-15    2.7e-09   2.2e-16       1.4e-15
"""
import sys
from math import factorial

import numpy as np

import quadrature as quad

fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def monomial_exact(a, b, c):
    """(1/A) Int l0^a l1^b l2^c dS on any triangle."""
    return 2.0 * factorial(a) * factorial(b) * factorial(c) \
        / factorial(a + b + c + 2)


def max_error(bary, w, degree):
    worst = 0.0
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            for c in range(degree + 1 - a - b):
                num = np.sum(w * bary[:, 0]**a * bary[:, 1]**b
                             * bary[:, 2]**c)
                worst = max(worst, abs(num - monomial_exact(a, b, c)))
    return worst


def degree_only_error(bary, w, degree):
    """Largest error over monomials of EXACTLY this total degree."""
    worst = 0.0
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            c = degree - a - b
            num = np.sum(w * bary[:, 0]**a * bary[:, 1]**b * bary[:, 2]**c)
            worst = max(worst, abs(num - monomial_exact(a, b, c)))
    return worst


# 1, 2: symmetric rules
for deg in range(1, 13):
    bary, w = quad.symmetric(deg)
    tol = 2e-14 if deg in (3, 4, 6, 7, 8) else 1e-14
    err = max_error(bary, w, deg)
    check('symmetric(%2d): %3d points, exact to degree' % (deg, len(w)),
          err < tol, 'max err %.1e' % err)
    sane = (w.min() > 0 and abs(w.sum() - 1) < 1e-14
            and bary.min() > 0 and np.abs(bary.sum(1) - 1).max() < 1e-14)
    check('symmetric(%2d): positive weights, interior points' % deg, sane)

# 3: the conical rule's degree is tight
for n in (2, 3, 5, 8):
    bary, w = quad.conical(n)
    e_in = max_error(bary, w, 2 * n - 1)
    e_out = degree_only_error(bary, w, 2 * n)
    check('conical(%d): exact to degree %d' % (n, 2 * n - 1),
          e_in < 1e-14, 'max err %.1e' % e_in)
    check('conical(%d): not exact at degree %d' % (n, 2 * n),
          e_out > 1e4 * max(e_in, 1e-16), 'err %.1e' % e_out)
    check('conical(%d): positive weights, interior points' % n,
          w.min() > 0 and abs(w.sum() - 1) < 1e-14 and bary.min() > 0)

# 4: the corner rule on the singular behaviours it is for.
# Reference triangle, barycentrics (l0, l1, l2); rho = 1 - l0 is the
# normalised distance to vertex 0 along a ray and d = l2 the normalised
# distance to the edge 0-1. Exact values of (1/A) Int over the triangle:
#     d log d : -5/18      log d : -3/2      rho log rho : -2/9
EX_DLOGD, EX_LOGD, EX_RLOGR = -5.0 / 18.0, -1.5, -2.0 / 9.0
bary, w = quad.corner(10, 10, 3, 3)
d, rho = bary[:, 2], 1.0 - bary[:, 0]
e1 = abs(np.sum(w * d * np.log(d)) - EX_DLOGD)
e2 = abs(np.sum(w * np.log(d)) - EX_LOGD)
e3 = abs(np.sum(w * rho * np.log(rho)) - EX_RLOGR)
check('corner(10,10,3,3): d*log(d)', e1 < 1e-9, 'err %.1e' % e1)
check('corner(10,10,3,3): log(d)', e2 < 1e-5, 'err %.1e' % e2)
check('corner(10,10,3,3): rho*log(rho)', e3 < 1e-11, 'err %.1e' % e3)
check('corner(10,10,3,3): polynomial degree 5',
      max_error(bary, w, 5) < 1e-10,
      'max err %.1e' % max_error(bary, w, 5))
check('corner(10,10,3,3): positive weights, interior points',
      w.min() > 0 and abs(w.sum() - 1) < 1e-14 and bary.min() > 0)
sb, sw = quad.symmetric(18)          # 100 points, the same size
d, rho = sb[:, 2], 1.0 - sb[:, 0]
s1 = abs(np.sum(sw * d * np.log(d)) - EX_DLOGD)
s2 = abs(np.sum(sw * np.log(d)) - EX_LOGD)
s3 = abs(np.sum(sw * rho * np.log(rho)) - EX_RLOGR)
check('  (a 100-point ungraded rule is far worse on all three)',
      s1 > 100 * e1 and s2 > 100 * e2 and s3 > 100 * e3,
      '%.1e, %.1e, %.1e' % (s1, s2, s3))

# 5: the assembled rules
bary, w = quad.self_rule(10, 10)
check('self_rule(10,10): %d points, sums to one, interior' % len(w),
      abs(w.sum() - 1) < 1e-14 and w.min() > 0 and bary.min() > 0)
check('self_rule(10,10): polynomial degree 5',
      max_error(bary, w, 5) < 1e-10,
      'max err %.1e' % max_error(bary, w, 5))
# sum over the three edges of log(distance to that edge): every edge is
# graded, so each term is integrated as well as the single-edge case.
e = abs(np.sum(w * np.log(bary).sum(axis=1)) - 3 * EX_LOGD)
check('self_rule(10,10): log(d) to all three edges', e < 3e-5,
      'err %.1e' % e)
e = abs(np.sum(w * ((1 - bary) * np.log(1 - bary)).sum(axis=1))
        - 3 * EX_RLOGR)
check('self_rule(10,10): rho*log(rho) at all three vertices', e < 1e-9,
      'err %.1e' % e)
for opp in range(3):
    bary, w = quad.edge_rule(opp, 10, 10)
    ok = abs(w.sum() - 1) < 1e-14 and w.min() > 0 and bary.min() > 0
    ok &= max_error(bary, w, 5) < 1e-10
    d = bary[:, opp]
    e = abs(np.sum(w * np.log(d)) - EX_LOGD)
    j, k = (opp + 1) % 3, (opp + 2) % 3
    ev = abs(np.sum(w * ((1 - bary[:, j]) * np.log(1 - bary[:, j])
                         + (1 - bary[:, k]) * np.log(1 - bary[:, k])))
             - 2 * EX_RLOGR)
    check('edge_rule(%d,10,10): a rule; log(d); both end vertices' % opp,
          ok and e < 1e-5 and ev < 1e-9,
          'log %.1e, vertices %.1e' % (e, ev))
for sh in range(3):
    bary, w = quad.vertex_rule(sh, 10, 10)
    ok = abs(w.sum() - 1) < 1e-14 and w.min() > 0 and bary.min() > 0
    ok &= max_error(bary, w, 5) < 1e-10
    rho = 1 - bary[:, sh]
    e = abs(np.sum(w * rho * np.log(rho)) - EX_RLOGR)
    check('vertex_rule(%d,10,10): a rule; rho*log(rho)' % sh,
          ok and e < 1e-11, 'err %.1e' % e)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
