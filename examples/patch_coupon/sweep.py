# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Sweep the two-port of the patch coupon (``coupon.py``) over frequency.

    python3 examples/patch_coupon/sweep.py                 the coupon, 1410 to 1530 MHz
    python3 examples/patch_coupon/sweep.py --mesh fine     on the finer mesh
    python3 examples/patch_coupon/sweep.py --tw 0.5        with solid walls 0.5 mm thick
    python3 examples/patch_coupon/sweep.py --lift 1 --h-foot 3    walls joined at their feet only
    python3 examples/patch_coupon/sweep.py --h-foot 2      a finer mesh along the foot of the walls
    python3 examples/patch_coupon/sweep.py --discs --gap ground    the ground kept under the screws
    python3 examples/patch_coupon/sweep.py nowall --band 1500 1650 11
    python3 examples/patch_coupon/sweep.py isolated --h-plate 6 --band 1380 1660 15
    python3 examples/patch_coupon/sweep.py --check         the mesh only
    python3 examples/patch_coupon/sweep.py --joint 1500    current into the walls
    python3 examples/patch_coupon/sweep.py --paraview 1500    the currents, to look at

For each frequency: the input impedance at the H feed with the V feed
shorted at its foot (``1 / Y11``), ``S11`` and ``S21`` in 50 ohms, how far
the two feeds are apart (they are mirror images) and how far the
admittance matrix is from symmetric. The admittances are kept in
``results/<case>_<mesh>.npz`` beside this file.

Needs the ``gmsh`` program; the compiled kernels (``make``) make it
several times faster. Results and what they mean: ``README.md``.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coupon                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('case', nargs='?', default='coupon',
                    choices=sorted(coupon.CASES))
    ap.add_argument('--mesh', default='coarse', choices=sorted(coupon.MESHES))
    ap.add_argument('--band', nargs=3, type=float, default=[1410, 1530, 9],
                    metavar=('MHZ0', 'MHZ1', 'POINTS'))
    ap.add_argument('--tw', type=float, default=0.0,
                    help='wall thickness, mm; 0 (the default): sheets '
                    'standing on the ground, which is a junction along '
                    'their foot; more: solid walls and no junction')
    ap.add_argument('--discs', action='store_true',
                    help='keep the ground under the post and the screws, '
                    'which makes their feet junctions')
    ap.add_argument('--gap', default='screw', choices=('screw', 'ground'),
                    help='with --discs, where the gap of a port is: in the '
                    'screw just above the ground, or in the ground round '
                    'its foot')
    ap.add_argument('--plate', type=float, default=None,
                    help='side of the plate, mm (default: the case\'s)')
    ap.add_argument('--feed', type=float, default=None,
                    help='distance of the feeds from the centre, mm '
                    '(default: the case\'s)')
    ap.add_argument('--h-plate', type=float, default=None,
                    help='mesh size on and under the plate, mm')
    ap.add_argument('--lift', type=float, default=0.0,
                    help='the walls stand this far (mm) clear of the ground '
                    'and touch it only at their soldered feet; 0: joined '
                    'along their whole length')
    ap.add_argument('--h-foot', type=float, default=None,
                    help='mesh size along the foot of the walls, mm '
                    '(default: the lift, and with none the mesh of the '
                    'ground there)')
    ap.add_argument('--power', action='store_true',
                    help='also the power radiated, from the far field, with '
                    'the H feed driven from 50 ohms and the V feed closed '
                    'on 50 ohms')
    ap.add_argument('--check', action='store_true',
                    help='report on the mesh and stop')
    ap.add_argument('--joint', type=float, default=None, metavar='MHZ',
                    help='at this frequency, the current that crosses '
                    'from the ground into the walls, and stop')
    ap.add_argument('--paraview', type=float, default=None, metavar='MHZ',
                    help='at this frequency, write the currents as files '
                    'for ParaView (results/*.vtp and *.pvd), and stop')
    a = ap.parse_args()
    kw = dict(coupon.CASES[a.case], **coupon.MESHES[a.mesh])
    kw['tw'] = a.tw
    kw['discs'] = a.discs
    kw['gap'] = a.gap
    if a.plate is not None:
        kw['plate'] = a.plate
    if a.feed is not None:
        kw['feed'] = a.feed
    kw['lift'] = a.lift
    if a.h_foot is not None:
        kw['h_foot'] = a.h_foot
    if a.h_plate is not None:
        kw['h_plate'] = a.h_plate
    mesh, rwg = coupon.build(**kw)
    prt = coupon.ports(rwg, **kw)
    print('%s, %s mesh: %s' % (a.case, a.mesh, kw))
    for line in coupon.report(rwg, **kw):
        print('  ' + line)
    print('  ports: %d and %d functions across a gap round the foot of '
          'each screw' % (len(prt[0].edges), len(prt[1].edges)), flush=True)
    if a.check:
        return
    if a.joint is not None:
        y, sols = coupon.two_port(rwg, prt, a.joint * 1e6)
        inner, outer, up = coupon.joint_current(rwg, sols[0], **kw)
        print('  %.1f MHz, one volt at the H feed: %.1f mA through the '
              'feed; %.1f mA reach the foot of the walls over the ground '
              'inside them, %.1f mA over the ground outside, and %.1f mA '
              'go up the walls (magnitudes added round the foot)'
              % (a.joint, 1e3 * abs(prt[0].current(sols[0])), 1e3 * inner,
                 1e3 * outer, 1e3 * up))
        return
    tag = ('%s_%s' % (a.case, a.mesh)
           + ('_tw%g' % a.tw if a.tw and kw['walls'] else '')
           + ('' if a.lift == 0.0 else '_lift%g' % a.lift)
           + ('_hfoot%g' % a.h_foot if a.h_foot and not a.lift else '')
           + ('_discs_%s' % a.gap if a.discs else '')
           + ('' if a.plate is None else '_plate%g' % a.plate)
           + ('' if a.feed is None else '_feed%g' % a.feed))
    if a.paraview is not None:
        import export
        f = a.paraview * 1e6
        k = 2 * np.pi * f / coupon.dense.C0
        y, sols = coupon.two_port(rwg, prt, f)
        coef = coupon.fed(y, sols)[0]
        out = os.path.join(HERE, 'results')
        os.makedirs(out, exist_ok=True)
        stem = os.path.join(out, '%s_%gMHz' % (tag, a.paraview))
        # one volt at each feed with the other shorted at its foot, and
        # the H feed driven from 50 ohms with the V feed closed on 50
        print('  ' + export.write_current(
            stem, rwg, {'H': sols[0], 'V': sols[1], 'fed': coef}, k))
        print('  ' + export.write_cycle(stem + '_cycle', rwg, coef, k))
        return
    fs = np.linspace(a.band[0], a.band[1], int(a.band[2])) * 1e6
    print('     MHz       Z at the H feed     S11 dB  S21 dB   H against V   '
          'symmetry      s')
    ys, s11, res, power = [], [], [], []
    for f in fs:
        t0 = time.time()
        y, sols = coupon.two_port(rwg, prt, f)
        s = coupon.s_params(y)
        z = 1.0 / y[0, 0]
        ys.append(y)
        s11.append(20 * np.log10(abs(s[0, 0])))
        res.append(z.real)
        line = ('  %8.2f   %7.2f %+7.2fj ohm  %6.2f  %6.2f     %.1e      '
                '%.1e' % (f / 1e6, z.real, z.imag, s11[-1],
                          20 * np.log10(abs(s[1, 0])),
                          abs(y[0, 0] - y[1, 1]) / abs(y[0, 0]),
                          abs(y[0, 1] - y[1, 0]) / abs(y[0, 1])))
        if a.power:
            # available from the source, into the H feed, into the V
            # feed's load, and radiated (peak amplitudes, 1 V source)
            coef, v, cur = coupon.fed(y, sols)
            p_av = 1.0 / (8 * 50.0)
            p_in = 0.5 * np.real(v[0] * np.conj(cur[0]))
            p_v = 0.5 * abs(v[1]) ** 2 / 50.0
            p_rad = coupon.radiated_power(rwg, coef, 2 * np.pi * f
                                          / coupon.dense.C0)
            power.append((p_av, p_in, p_v, p_rad))
            line += ('   radiated %.4f of available, %.4f of accepted; '
                     'balance %.1e' % (p_rad / p_av, p_rad / p_in,
                                       (p_in - p_v - p_rad) / p_in))
        print(line + '   %5.1f' % (time.time() - t0), flush=True)
    i, j = int(np.argmin(s11)), int(np.argmax(res))
    print('  best match of these points %.1f dB at %.1f MHz; largest '
          'resistance %.1f ohm at %.1f MHz'
          % (s11[i], fs[i] / 1e6, res[j], fs[j] / 1e6))
    out = os.path.join(HERE, 'results')
    os.makedirs(out, exist_ok=True)
    extra = {}
    if a.power:
        pw = np.array(power)
        extra = dict(p_available=pw[:, 0], p_accepted=pw[:, 1],
                     p_other_feed=pw[:, 2], p_radiated=pw[:, 3])
    np.savez(os.path.join(out, tag + '.npz'), f=fs, y=np.array(ys), **extra)


if __name__ == '__main__':
    main()
