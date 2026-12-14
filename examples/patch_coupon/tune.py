# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""How the coupon's match at one frequency depends on the size of its
plate and on where it is fed (``coupon.py``).

    python3 examples/patch_coupon/tune.py --plate 87.5 88 88.5 89 89.5
    python3 examples/patch_coupon/tune.py --plate 88.6 --feed 15.5 16.5 17.5

For each plate size and feed offset: one solve at the frequency
(1420.4 MHz unless told otherwise), the impedance at the H feed, S11 and
S21 in 50 ohms. Everything else is the coupon as built.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coupon                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--plate', nargs='+', type=float, default=[84.6])
    ap.add_argument('--feed', nargs='+', type=float, default=[16.5])
    ap.add_argument('--mhz', type=float, default=1420.4)
    ap.add_argument('--mesh', default='coarse', choices=sorted(coupon.MESHES))
    ap.add_argument('--tw', type=float, default=0.0,
                    help='wall thickness, mm; 0 (the default): sheets')
    a = ap.parse_args()
    print('%.1f MHz, %s mesh' % (a.mhz, a.mesh))
    print('  plate   feed  unknowns      Z at the H feed     S11 dB  S21 dB')
    for plate in a.plate:
        for feed in a.feed:
            kw = dict(coupon.CASES['coupon'], **coupon.MESHES[a.mesh])
            kw.update(plate=plate, feed=feed, tw=a.tw)
            mesh, rwg = coupon.build(**kw)
            prt = coupon.ports(rwg, **kw)
            y, _ = coupon.two_port(rwg, prt, a.mhz * 1e6)
            s = coupon.s_params(y)
            z = 1.0 / y[0, 0]
            print('  %5.2f  %5.2f  %8d   %7.2f %+7.2fj ohm  %6.2f  %6.2f'
                  % (plate, feed, rwg.n, z.real, z.imag,
                     20 * np.log10(abs(s[0, 0])),
                     20 * np.log10(abs(s[1, 0]))), flush=True)


if __name__ == '__main__':
    main()
