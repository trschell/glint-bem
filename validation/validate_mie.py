# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The Mie reference, checked against limits it does not contain.

The series is the yardstick for the sphere gate, so it is pinned here to
closed forms and identities that share nothing with its implementation.

Gates
-----
1. Rayleigh limit. A small conducting sphere is an electric dipole along
   E plus a magnetic dipole half as strong along -H, so
       sigma_back = 9 x^4 pi a^2,   sigma_forward = x^4 pi a^2
       E-plane pattern  ~ (cos(theta) - 1/2)^2
       H-plane pattern  ~ (1 - cos(theta)/2)^2
   which fixes the pairing of a_n and b_n with pi_n and tau_n, and of S1
   and S2 with the two planes.
2. Optical theorem: a lossless sphere scatters all it removes,
   Q_ext == Q_sca, for every size.
3. Power: the bistatic cross-section integrated over all directions is
   the scattering cross-section, sigma_sca = (1/4pi) Int sigma dOmega.
4. Large spheres: Q_ext -> 2 and Q_back -> 1.
5. The first backscatter maximum is 3.65 near x = 1.03 (the number on
   every textbook's normalised RCS curve).
"""
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

import mie

fails = []


def check(name, ok, detail=''):
    print('%-56s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# 1: Rayleigh limit
x = 0.01
q_ext, q_sca, q_back = mie.efficiencies(x)
check('Rayleigh: Q_back = 9 x^4', abs(q_back / (9 * x**4) - 1) < 1e-4,
      'ratio %.6f' % (q_back / (9 * x**4)))
theta = np.linspace(0.0, np.pi, 91)
s1, s2 = mie.amplitudes(x, theta)
e_ref = (np.cos(theta) - 0.5) ** 2 * x**6
h_ref = (1.0 - 0.5 * np.cos(theta)) ** 2 * x**6
e_err = np.max(np.abs(np.abs(s2) ** 2 - e_ref)) / e_ref.max()
h_err = np.max(np.abs(np.abs(s1) ** 2 - h_ref)) / h_ref.max()
check('Rayleigh: E-plane |S2|^2 = x^6 (cos t - 1/2)^2', e_err < 1e-3,
      'max err %.1e' % e_err)
check('Rayleigh: H-plane |S1|^2 = x^6 (1 - cos t / 2)^2', h_err < 1e-3,
      'max err %.1e' % h_err)
k, a = x, 1.0
st, sp = mie.rcs(k, a, np.array([0.0, np.pi]), 0.0)
check('Rayleigh: forward / back = 1/9',
      abs(st[0] / st[1] - 1.0 / 9.0) < 1e-3, 'ratio %.5f' % (st[0] / st[1]))

# 2: optical theorem
worst = 0.0
for x in (0.05, 0.5, 1.0, np.pi, 7.3, 20.0, 61.7, 150.0):
    q_ext, q_sca, _ = mie.efficiencies(x)
    worst = max(worst, abs(q_ext / q_sca - 1))
check('optical theorem: Q_ext = Q_sca, x = 0.05 .. 150', worst < 1e-12,
      'worst %.1e' % worst)

# 3: integrated bistatic cross-section
worst = 0.0
for x in (0.5, np.pi, 9.0):
    k, a = x, 1.0
    mu, wmu = leggauss(64)
    th = np.arccos(mu)
    nphi = 32
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    T, P = np.meshgrid(th, phi, indexing='ij')
    s_t, s_p = mie.rcs(k, a, T, P)
    total = np.sum((s_t + s_p) * wmu[:, None]) * (2 * np.pi / nphi)
    sigma_sca = mie.efficiencies(x)[1] * np.pi * a**2
    worst = max(worst, abs(total / (4 * np.pi) / sigma_sca - 1))
check('power: (1/4pi) Int sigma dOmega = sigma_sca', worst < 1e-12,
      'worst %.1e' % worst)

# 4: large spheres
q_ext, _, q_back = mie.efficiencies(400.0)
check('large sphere: Q_ext -> 2', abs(q_ext - 2.0) < 0.05,
      'Q_ext(400) = %.4f' % q_ext)
qb = np.mean([mie.efficiencies(xx)[2] for xx in np.linspace(60, 61, 41)])
check('large sphere: Q_back -> 1', abs(qb - 1.0) < 0.02,
      'mean Q_back(60..61) = %.4f' % qb)

# 5: the first backscatter maximum
xs = np.linspace(0.8, 1.3, 501)
qb = np.array([mie.efficiencies(xx)[2] for xx in xs])
check('first backscatter maximum: 3.65 near x = 1.03',
      abs(qb.max() - 3.65) < 0.02 and abs(xs[qb.argmax()] - 1.03) < 0.02,
      'max %.4f at x = %.3f' % (qb.max(), xs[qb.argmax()]))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
