# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The kernels of a layered medium (``layered.py``) against exact answers.

Lengths are in free-space wavelengths (``k0 = 2 pi``) except where a
board is named. A difference between two kernels is given in units of
the free-space kernel's size at the same distance, ``1 / (4 pi R)``:
against the kernel itself it would mean nothing where a stack makes the
kernel vanish, as between two ground planes far from the source.

Gates
-----
1. The transforms, before any integral. For a slab on a ground plane
   they are the textbook ``1 / D_TE`` and
   ``(u0 + u tanh(u h)) / (D_TE D_TM)``, to 1e-12 at complex ``krho``.
   For 300 stacks drawn at random (up to four layers, with loss and
   without, ground planes or half-spaces at the ends, the two heights
   anywhere, on interfaces too) the voltage on each line is the one
   found by writing the two waves of every region as unknowns and
   solving for all of them at once, to 1e-8. Measured 2026-12-15:
   9.8e-15 and 9.9e-11.
2. Stacks with an exact answer.
   * Air, cut into slices: ``exp(-jkR) / (4 pi R)``, to 1e-12 with the
     source taken out and, the heights differing, to 1e-8 with nothing
     taken out, which is the integration alone.
   * A ground plane under air: the source less its image, to 1e-8, with
     the image taken out, left in, and with nothing taken out.
   * Two ground planes with one dielectric between (air; one with a
     mode that travels, without loss; one with loss): the sum over the
     modes of the plates, to 1e-10; and ``K_Phi`` is ``G_A / eps_r``.
   * Two half-spaces, both points on the interface: ``G_A`` in closed
     form, to 1e-8.
   * A slab on a ground plane at a frequency so low that it is static:
     the electrostatic image series, to 1e-8.
   Measured: 3.3e-14 and 3.0e-10; 1.3e-10; 5.3e-13; 4.1e-10; 2.6e-12.
3. A stack of four layers with loss, between a ground plane and air and
   between two half-spaces: the integral done a second way, along the
   real axis in 4 400 panels with nothing taken out (loss everywhere
   keeps the poles and the branch points off the axis), to 1e-7.
   Measured: 6.4e-9.
4. The same stack with itself. The answer with 1, 3 and 25 terms taken
   out is the answer with 9, to 1e-6; the heights exchanged, to 1e-7;
   a nanometre below an interface, on it and a nanometre above, to
   1e-5; and on a ground plane both kernels are zero. Measured: 8.4e-9,
   4.2e-9, 2.5e-7.
5. What is left after the terms are taken out is finite at
   ``rho = 0``, and on an interface its transform falls as
   ``krho^-5``: 2^-5 = 0.031 for each doubling of ``krho``, within
   0.029 to 0.034. (With the plain wavenumber in the term at ``R = rho``
   it falls as ``krho^-3``, 0.125.) Measured: 0.0309 to 0.0314.
6. Far out on a slab without loss the scalar kernel is the surface
   wave: the pole of the transform, found here by iteration, and its
   residue, found by a circle round it. The pole is a zero of
   ``D_TM``; the kernel less the wave falls as ``rho^-2`` (it times
   ``rho^2`` is the same at 40 and at 80 wavelengths to 5 %), and at 80
   wavelengths the kernel is the wave to 0.3 %. Measured: 2.2 % and
   0.19 %.
7. A table, for three boards at 10 GHz out to 100 mm (a microstrip
   board; four layers, between two of them; a stripline): the spline is
   the integral to its tolerance of 1e-6 of the largest value at 60
   distances drawn at random, the refinement ended, and a table that
   keeps only the terms within 2.5 mm apart gives the same kernels.
   Measured: 1.1e-7 at the worst, 431 to 539 points, 1.4 to 2.8 s a
   table. No integral in any gate failed to converge.
8. Refusals, each a ``ValueError``: a layer without thickness, a
   permittivity that gains, ``'pec'`` for a layer, two ground planes
   with nothing between, a height behind a ground plane, a frequency of
   zero.
"""
import sys
import time
import warnings

import numpy as np
from scipy.special import hankel2, j0

import layered

K0 = 2.0 * np.pi
rng = np.random.default_rng(15)
fails = []
kernels = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def kernel(stack, k0=K0, **options):
    kernels.append(layered.Kernel(stack, k0, **options))
    return kernels[-1]


def free(k, r):
    return np.exp(-1j * k * r) / (4.0 * np.pi * r)


def off(got, ref, rho, dz=0.0):
    """The largest difference, in units of the free-space kernel's size
    at the same distance, ``1 / (4 pi R)``."""
    r = np.sqrt(np.asarray(rho) ** 2 + dz ** 2)
    return float((np.abs(np.asarray(got) - np.asarray(ref))
                  * (4.0 * np.pi * r)).max())


def refused(call, *args, **kw):
    try:
        call(*args, **kw)
    except ValueError:
        return True
    return False


warnings.simplefilter('ignore', RuntimeWarning)
started = time.time()

# ---- 1. the transforms -------------------------------------------------------
h, er = 0.05, 4.3 * (1.0 - 0.02j)
ker = kernel(layered.Stack([(4.3, h, 0.02)], below='pec'))
kr = np.concatenate([rng.uniform(0.01, 40.0, 30) + 1j * rng.uniform(0, 3, 30),
                     rng.uniform(15.0, 400.0, 10) + 0j])
u0, u = np.sqrt(kr ** 2 - K0 ** 2), np.sqrt(kr ** 2 - er * K0 ** 2)
d_te, d_tm = u0 + u / np.tanh(u * h), er * u0 + u * np.tanh(u * h)
ga, kphi = ker.spectral(kr, h, h)
miss = max(np.abs(ga * d_te - 1.0).max(),
           np.abs(kphi * d_te * d_tm / (u0 + u * np.tanh(u * h)) - 1.0).max())
check('a slab on a ground plane: the textbook transforms', miss < 1e-12,
      '%.1e' % miss)


def line(stack, k, kr, pol, z, zp):
    """``2 V(z | zp) / Z_n`` with the up and the down wave of every
    section as unknowns: ``V`` and ``I`` the same on both sides of every
    interface, ``I`` stepping by one ampere at the source, ``V = 0`` on
    a ground plane and nothing coming in from a half-space."""
    n, m = stack.pair(z, zp)
    sec = []
    for r in range(len(stack)):
        if r == n:
            sec += [(r, stack.zb[r], zp), (r, zp, stack.zt[r])]
        else:
            sec.append((r, stack.zb[r], stack.zt[r]))
    kz = [layered._kz(k[r], np.array([kr]))[0] for r in range(len(stack))]
    zc = [kz[r] / stack.eps[r] if pol == 0 else 1.0 / kz[r]
          for r in range(len(stack))]
    count = len(sec)
    a, rhs = np.zeros((2 * count, 2 * count), complex), np.zeros(2 * count,
                                                                 complex)

    def wave(s, zz):
        r, lo, hi = sec[s]
        lo, hi = (lo if np.isfinite(lo) else hi), (hi if np.isfinite(hi)
                                                   else lo)
        up, down = np.exp(-1j * kz[r] * (zz - lo)), np.exp(-1j * kz[r]
                                                           * (hi - zz))
        return np.array([up, down]), np.array([up, -down]) / zc[r]

    if np.isfinite(sec[0][1]):
        a[0, 0:2] = wave(0, sec[0][1])[0]
    else:
        a[0, 0] = 1.0
    if np.isfinite(sec[-1][2]):
        a[1, -2:] = wave(count - 1, sec[-1][2])[0]
    else:
        a[1, -1] = 1.0
    for s in range(count - 1):
        zz = sec[s][2]
        (v1, i1), (v2, i2) = wave(s, zz), wave(s + 1, zz)
        a[2 + 2 * s, 2 * s:2 * s + 4] = np.concatenate([v1, -v2])
        a[3 + 2 * s, 2 * s:2 * s + 4] = np.concatenate([i1, -i2])
        if sec[s][0] == n and sec[s + 1][0] == n:
            rhs[3 + 2 * s] = -1.0
    x = np.linalg.solve(a, rhs)
    for s in range(count):
        r, lo, hi = sec[s]
        if r == m and lo - 1e-12 <= z <= hi + 1e-12:
            return wave(s, z)[0] @ x[2 * s:2 * s + 2] / (0.5 * zc[n])


miss, tried = 0.0, 0
while tried < 300:
    count = rng.integers(0, 5)
    layers = [(rng.uniform(1, 12), rng.uniform(0.01, 0.3),
               rng.choice([0, 0.02, 0.1])) for i in range(count)]
    below = 'pec' if rng.random() < 0.4 else (rng.uniform(1, 5),
                                              rng.choice([0, 0.05]))
    above = 'pec' if rng.random() < 0.3 else (rng.uniform(1, 5), 0.0)
    if count == 0 and below == 'pec' and above == 'pec':
        continue
    stack = layered.Stack(layers, below, above)
    ker = kernel(stack)
    lo = 0.0 if stack.pec_below else -0.3
    hi = stack.top if stack.pec_above else stack.top + 0.3
    faces = np.concatenate([stack.zb[stack.lo], stack.zt[stack.hi]])

    def height():
        return (rng.uniform(lo, hi) if rng.random() < 0.6
                else rng.choice(faces))

    z, zp = height(), height()
    kr = rng.uniform(0.05, 30.0) + 1j * rng.uniform(0.05, 4.0)
    n, m = stack.pair(z, zp)
    lines = layered._Lines(stack, ker.k, np.array([kr]))
    for pol in (0, 1):
        mine = layered._transfer(stack, lines, pol, n, m, z, zp)[0]
        ref = line(stack, ker.k, kr, pol, z, zp)
        miss = max(miss, abs(mine - ref) / max(abs(ref), 1e-3))
    tried += 1
check('300 stacks at random: the lines solved all at once', miss < 1e-8,
      '%.1e' % miss)

# ---- 2. stacks with an exact answer ------------------------------------------
rho = np.array([0.0, 1e-3, 0.03, 0.1, 0.5, 2.0, 7.3])
stack = layered.Stack([(1.0, 0.3), (1.0, 0.2)])
pairs = [(0.1, 0.25), (0.4, 0.05), (-0.2, 0.7), (0.0, 0.5), (0.31, 0.3),
         (0.3, 0.302), (0.9, -0.4)]
miss = 0.0
for z, zp in pairs + [(0.1, 0.1), (0.3, 0.3)]:
    r = rho[1:] if z == zp else rho
    ref = free(K0, np.sqrt(r ** 2 + (z - zp) ** 2))
    miss = max(miss, off(kernel(stack)(r, z, zp), ref, r, z - zp))
check('air in slices, the source taken out: free space', miss < 1e-12,
      '%.1e' % miss)
miss = 0.0
for z, zp in pairs:
    ref = free(K0, np.sqrt(rho ** 2 + (z - zp) ** 2))
    miss = max(miss, off(kernel(stack, terms=0)(rho, z, zp), ref, rho,
                         z - zp))
check('  nothing taken out (the integration alone)', miss < 1e-8,
      '%.1e' % miss)

stack = layered.Stack(below='pec')
miss = 0.0
for terms in (9, 1, 0):
    for z, zp in [(0.1, 0.25), (0.02, 0.02), (0.5, 0.01)]:
        if terms == 0 and z == zp:
            continue
        r = rho[1:] if z == zp else rho
        ref = (free(K0, np.sqrt(r ** 2 + (z - zp) ** 2))
               - free(K0, np.sqrt(r ** 2 + (z + zp) ** 2)))
        miss = max(miss, off(kernel(stack, terms=terms)(r, z, zp), ref, r,
                             z - zp))
check('a ground plane under air: the source less its image', miss < 1e-8,
      '%.1e' % miss)


def plates(k, d, z, zp, r, modes=400):
    """Between two ground planes ``d`` apart: the sum over their modes."""
    n = np.arange(1, modes + 1)[:, None]
    kr = np.sqrt(k * k - (n * np.pi / d) ** 2 + 0j)
    kr = np.where((kr.imag > 0) | ((kr.imag == 0) & (kr.real < 0)), -kr, kr)
    with np.errstate(all='ignore'):
        each = hankel2(0, kr * r[None, :]) / 4j
    each = np.where(np.isfinite(each), each, 0.0)
    return (2.0 / d) * np.sum(np.sin(n * np.pi * z / d)
                              * np.sin(n * np.pi * zp / d) * each, axis=0)


miss, d = 0.0, 0.37
for eps, tan in [(1.0, 0.0), (4.3, 0.02), (2.2, 0.0)]:
    stack = layered.Stack([(eps, d, tan)], below='pec', above='pec')
    ker = kernel(stack)
    for z, zp in [(0.1, 0.25), (0.2, 0.2), (0.05, 0.3)]:
        ga, kphi = ker(rho[2:], z, zp)
        ref = plates(ker.k[0], d, z, zp, rho[2:])
        miss = max(miss, off([ga, kphi * stack.eps[0]], ref, rho[2:], z - zp))
check('two ground planes: the modes of the plates', miss < 1e-10,
      '%.1e' % miss)

miss = 0.0
for eps, tan in [(4.3, 0.0), (4.3, 0.02), (10.2, 0.0), (2.2, 0.001)]:
    ker = kernel(layered.Stack(below=(eps, tan)))
    kb, ka = ker.k
    r = rho[1:]
    ref = (((1 + 1j * ka * r) * np.exp(-1j * ka * r)
            - (1 + 1j * kb * r) * np.exp(-1j * kb * r))
           / (2.0 * np.pi * r ** 3 * (ka ** 2 - kb ** 2)))
    miss = max(miss, off(ker(r, 0.0, 0.0)[0], ref, r))
check('two half-spaces, on the interface: G_A in closed form', miss < 1e-8,
      '%.1e' % miss)

h, er = 1.5e-3, 4.3
ker = kernel(layered.Stack([(er, h)], below='pec'), k0=1e-3)
r = h * np.array([0.01, 0.3, 1.0, 3.0, 10.0, 40.0])
ga, kphi = ker(r, h, h)
kk, n = (1.0 - er) / (1.0 + er), np.arange(1, 4000)[:, None]
ref_phi = ((1.0 + kk) / r + np.sum(kk ** (n - 1) * (kk * kk - 1.0)
                                   / np.sqrt(r ** 2 + (2 * n * h) ** 2),
                                   axis=0)) / (4.0 * np.pi)
ref_a = (1.0 / r - 1.0 / np.sqrt(r ** 2 + 4.0 * h * h)) / (4.0 * np.pi)
miss = max(off(ga, ref_a, r), off(kphi, ref_phi, r))
check('a slab at k0 h = 1.5e-6: the static image series', miss < 1e-8,
      '%.1e' % miss)

# ---- 3. four layers with loss: the integral a second way ---------------------
LAYERS = [(4.3, 0.02, 0.05), (3.2, 0.004, 0.05), (4.3, 0.03, 0.05),
          (2.2, 0.01, 0.03)]
FACES = [0.02, 0.024, 0.054, 0.064]
xg, wg = np.polynomial.legendre.leggauss(20)
rho = np.array([0.0, 3e-3, 0.02, 0.2, 1.3])
miss = 0.0
for below in ('pec', (1.0, 0.02)):
    ker = kernel(layered.Stack(LAYERS, below, (1.0, 0.02)))
    for z, zp in [(0.02, 0.054), (0.024, 0.02), (0.064, 0.054), (0.03, 0.01),
                  (0.064, 0.02)]:
        edges = np.concatenate([np.linspace(0.0, 40.0, 4001), np.geomspace(
            40.0, 40.0 / abs(z - zp), 400)[1:]])
        half = 0.5 * np.diff(edges)
        x = (0.5 * (edges[:-1] + edges[1:])[:, None]
             + half[:, None] * xg[None, :]).ravel()
        w = (half[:, None] * wg[None, :]).ravel()
        f = np.array(ker.spectral(x, z, zp))
        ref = np.array([[np.sum(f[i] * j0(x * r) * x * w) / (2.0 * np.pi)
                         for r in rho] for i in (0, 1)])
        miss = max(miss, off(ker(rho, z, zp), ref, rho, z - zp))
check('four layers with loss: the integral along the real axis',
      miss < 1e-7, '%.1e' % miss)

# ---- 4. the same stack with itself -------------------------------------------
LAYERS = [(4.3, 0.02, 0.02), (3.2, 0.004, 0.005), (4.3, 0.03, 0.02),
          (2.2, 0.01)]
rho = np.array([1e-4, 3e-3, 0.02, 0.2, 1.3, 5.0])
miss = 0.0
for below, above in (('pec', 1.0), (1.0, 1.0), ('pec', 'pec')):
    stack = layered.Stack(LAYERS, below, above)
    base = kernel(stack)
    for z, zp in [(0.02, 0.02), (0.02, 0.024), (0.024, 0.054), (0.054, 0.054),
                  (0.054, 0.01), (0.03, 0.02), (0.01, 0.03), (0.024, 0.024)]:
        ref = base(rho, z, zp)
        for terms in (1, 3, 25):
            miss = max(miss, off(kernel(stack, terms=terms)(rho, z, zp),
                                 ref, rho, z - zp))
check('1, 3 or 25 terms taken out: the answer with 9', miss < 1e-6,
      '%.1e' % miss)

stack = layered.Stack(LAYERS, 'pec', 1.0)
ker = kernel(stack)
miss = 0.0
for z, zp in [(0.02, 0.054), (0.005, 0.07), (0.024, 0.064), (0.03, 0.064),
              (0.064, 0.2)]:
    miss = max(miss, off(ker(rho, z, zp), ker(rho, zp, z), rho, z - zp))
check('the heights exchanged', miss < 1e-7, '%.1e' % miss)
miss = 0.0
for face in FACES:
    for zp in (0.01, 0.024, 0.2):
        on = ker(rho, face, zp)
        miss = max(miss, off(ker(rho, face - 1e-9, zp), on, rho, face - zp),
                   off(ker(rho, face + 1e-9, zp), on, rho, face - zp))
check('just below an interface, on it, just above', miss < 1e-5,
      '%.1e' % miss)
both = layered.Stack(LAYERS, 'pec', 'pec')
ker = kernel(both)
size = max(np.abs(ker(rho, 0.0, 0.03)).max(),
           np.abs(ker(rho, 0.03, 0.064)).max(),
           np.abs(ker.spectral(np.array([3.0 + 1j]), 0.064, 0.03)).max())
check('on a ground plane both kernels are zero', size < 1e-12,
      '%.1e' % size)

# ---- 5. what is left ----------------------------------------------------------
ratios, finite = [], True
for stack in (layered.Stack(below=4.3),
              layered.Stack([(4.3, 0.05)], below='pec'),
              layered.Stack(LAYERS, 'pec', 1.0)):
    ker = kernel(stack)
    left = np.abs(ker._pair(stack.top, stack.top).rest(
        np.array([2e3, 4e3, 8e3]) + 0j))
    ratios += list((left[:, 1:] / left[:, :-1]).ravel())
    at0 = np.array(ker.smooth(np.array([0.0, 1e-7]), stack.top, stack.top))
    finite = finite and bool(np.isfinite(at0).all() and np.abs(
        at0[:, 0] / at0[:, 1] - 1.0).max() < 1e-5)
check('what is left is finite at rho = 0', finite)
check('  and on an interface its transform falls as krho^-5',
      0.029 < min(ratios) and max(ratios) < 0.034,
      '%.4f to %.4f a doubling' % (min(ratios), max(ratios)))

# ---- 6. the surface wave ------------------------------------------------------
h, er = 0.05, 4.3
ker = kernel(layered.Stack([(er, h)], below='pec'))


def inverse(kr):
    return 1.0 / ker.spectral(np.array([kr]), h, h)[1][0]


x0, x1 = 1.02 * K0 + 0j, 1.05 * K0 + 0j
for step in range(60):
    f0, f1 = inverse(x0), inverse(x1)
    x0, x1 = x1, x1 - f1 * (x1 - x0) / (f1 - f0)
    if abs(x1 - x0) < 1e-14 * abs(x1):
        break
pole = x1
u0, u = np.sqrt(pole ** 2 - K0 ** 2), np.sqrt(pole ** 2 - er * K0 ** 2)
d_tm = abs(er * u0 + u * np.tanh(u * h)) / K0
check('a slab without loss: the pole is a zero of D_TM',
      d_tm < 1e-10 and K0 < pole.real < K0 * np.sqrt(er),
      'krho = %.6f k0, D_TM / k0 = %.1e' % (pole.real / K0, d_tm))
turn, radius = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False), 1e-3 * K0
residue = np.mean([ker.spectral(np.array([pole + radius * np.exp(1j * a)]),
                                h, h)[1][0] * radius * np.exp(1j * a)
                   for a in turn])
r = np.array([40.0, 80.0])
wave = -0.5j * residue * pole * hankel2(0, pole * r)
rest = np.abs(ker(r, h, h)[1] - wave)
law = abs(rest[1] * r[1] ** 2 / (rest[0] * r[0] ** 2) - 1.0)
check('  the kernel less the wave falls as rho^-2', law < 0.05,
      '%.1f %% between 40 and 80 wavelengths' % (100 * law))
check('  at 80 wavelengths the kernel is the wave',
      rest[1] / abs(wave[1]) < 3e-3, 'to %.2f %%' % (100 * rest[1]
                                                     / abs(wave[1])))

# ---- 7. a table ---------------------------------------------------------------
K10 = 2.0 * np.pi * 10e9 / 299792458.0
BOARDS = [('microstrip, 1.5 mm',
           layered.Stack([(4.3, 1.5e-3, 0.02)], below='pec'), 1.5e-3, 1.5e-3),
          ('four layers, between two',
           layered.Stack([(4.3, 0.2e-3, 0.02), (4.5, 1.0e-3, 0.02),
                          (4.3, 0.2e-3, 0.02)]), 1.4e-3, 0.2e-3),
          ('stripline',
           layered.Stack([(4.3, 0.3e-3, 0.02), (4.1, 0.25e-3, 0.02)],
                         below='pec', above='pec'), 0.3e-3, 0.3e-3)]
for name, stack, z, zp in BOARDS:
    ker = kernel(stack, K10)
    clock = time.time()
    table = ker.table(z, zp, 0.1, most=1500)
    clock = time.time() - clock
    r = np.concatenate([rng.uniform(0.0, 0.1, 40), rng.uniform(0.0, 3e-3, 20)])
    ref, got = np.array(ker.smooth(r, z, zp)), np.array(table.smooth(r))
    big = np.abs(np.array(table.smooth(table.rho))).max(axis=1)
    miss = (np.abs(got - ref).max(axis=1) / big).max()
    check('a table at 10 GHz: %s' % name, miss < 1e-6 and table.refined,
          '%.1e of the largest, %d points, %.1f s' % (miss, len(table.rho),
                                                     clock))
    short = ker.table(z, zp, 0.1, reach=2.5e-3, most=1500)
    r = r[r > 1e-5]
    whole, cut = np.array(table(r)), np.array(short(r))
    miss = (np.abs(cut - whole).max(axis=1) / big).max()
    kept = [len(short.near[i][0]) for i in (0, 1)]
    check('  the terms beyond 2.5 mm put back into the table',
          miss < 2e-6 and short.refined
          and sum(kept) < sum(len(table.near[i][0]) for i in (0, 1)),
          '%.1e of the largest, %d and %d terms apart' % (miss, *kept))
unconverged = sum(k.unconverged for k in kernels)
check('no integral failed to converge', unconverged == 0,
      '%d of %d kernels' % (sum(k.unconverged > 0 for k in kernels),
                            len(kernels)))

# ---- 8. refusals --------------------------------------------------------------
check('refusals',
      refused(layered.Stack, [(4.3, 0.0)])
      and refused(layered.Stack, [(4.3, -1e-3)])
      and refused(layered.Stack, [(4.3 + 0.1j, 1e-3)])
      and refused(layered.Stack, [(4.3, 1e-3, -0.02)])
      and refused(layered.Stack, [('pec', 1e-3)])
      and refused(layered.Stack, [(4.3,)])
      and refused(layered.Stack, [], 'pec', 'pec')
      and refused(layered.Stack([(4.3, 1e-3)], below='pec').regions, -1e-4)
      and refused(layered.Kernel(layered.Stack([(4.3, 1e-3)], 'pec', 'pec'),
                                 K0), 0.1, 2e-3, 5e-4)
      and refused(layered.Kernel, layered.Stack(), 0.0)
      and refused(layered.Kernel, layered.Stack(), K0, terms=-1))

print('%.0f s' % (time.time() - started))
if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
