# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Two plots of a sweep made with ``sweep.py --power``: the reflection at
the H feed, and the power radiated over the power available from the
feed, both in decibels against frequency.

    python3 examples/patch_coupon/plot.py results/coupon_coarse_plate89.npz
    python3 examples/patch_coupon/plot.py results/coupon_coarse_plate89.npz \\
        --other FILE.npz --other-name openEMS

The H feed is driven from 50 ohms and the V feed is closed on 50 ohms.
The radiated power is the far field integrated over the sphere; what is
available from the feed is what a matched load would take from the same
source. The model has no loss, so what is not radiated was reflected or
went into the other feed.

``--other`` adds a second solver's curve from a file with arrays ``f``
(hertz), ``S`` (rows: ports, the driven one named by ``exc_label`` in
``labels``): its radiated power is taken as what its S-parameters leave,
``1 - |S11|^2 - |S21|^2``, which is the radiated power if its model has
no loss either.

Writes ``<sweep>_s11.png`` and ``<sweep>_radiated.png`` beside the sweep.
Needs matplotlib.
"""
import argparse
import os

import numpy as np

# colours and sizes: one px of a 400 px wide figure is 0.72 pt here
SURFACE, TEXT, QUIET, GRID = '#ffffff', '#191919', '#666666', '#e4e4e4'
SERIES = ('#257de0', '#f47230')
PX = 0.72


def decibels(power_ratio):
    return 10.0 * np.log10(np.maximum(power_ratio, 1e-12))


def figure(title, subtitle, ylabel, note):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans',
                         'text.color': TEXT, 'axes.labelcolor': QUIET,
                         'xtick.color': QUIET, 'ytick.color': QUIET})
    fig = plt.figure(figsize=(4.0, 3.0), dpi=300, facecolor=SURFACE)
    ax = fig.add_axes([0.125, 0.215, 0.845, 0.565], facecolor=SURFACE)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.spines['bottom'].set_linewidth(1 * PX)
    ax.grid(axis='y', color=GRID, linewidth=1 * PX)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)
    ax.set_xlabel('Frequency (MHz)')
    ax.set_ylabel(ylabel)
    fig.text(0.02, 0.955, title, fontsize=9.5, fontweight='bold', va='top')
    fig.text(0.02, 0.885, subtitle, fontsize=7.5, color=QUIET, va='top')
    fig.text(0.02, 0.02, note, fontsize=6.5, color=QUIET, va='bottom')
    return fig, ax


def draw(ax, curves, mark, label_at='top'):
    for (name, f, val, dots), colour in zip(curves, SERIES):
        ax.plot(f / 1e6, val, color=colour, linewidth=2 * PX,
                solid_capstyle='round', solid_joinstyle='round', label=name,
                marker='o' if dots else None, markersize=5 * PX,
                markerfacecolor=colour, markeredgecolor=SURFACE,
                markeredgewidth=1 * PX)
    if mark is not None:
        ax.axvline(mark, color=QUIET, linewidth=1 * PX)
        top = label_at == 'top'            # where the curves are not
        ax.annotate('%.1f MHz' % mark, (mark, 1.0 if top else 0.0),
                    xycoords=('data', 'axes fraction'),
                    xytext=(3, -1 if top else 2), textcoords='offset points',
                    va='top' if top else 'bottom', fontsize=6.5, color=QUIET)
    if len(curves) > 1:
        ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncols=2,
                  frameon=False, fontsize=7, handlelength=1.6,
                  borderaxespad=0.0, borderpad=0.2, labelcolor=TEXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('sweep', help='an .npz written by sweep.py --power')
    ap.add_argument('--name', default='glint (surface mesh)')
    ap.add_argument('--other', default=None, help="another solver's sweep")
    ap.add_argument('--other-name', default='other')
    ap.add_argument('--mark', type=float, default=1420.4,
                    help='a frequency to mark, MHz')
    ap.add_argument('--what', default='patch coupon')
    a = ap.parse_args()
    r = np.load(a.sweep)
    f, y = r['f'], r['y']
    if 'p_radiated' not in r:
        raise SystemExit('%s has no radiated power: run sweep.py --power'
                         % a.sweep)
    s11 = []
    for yy in y:                               # S in 50 ohms from Y
        s = (np.eye(2) - 50.0 * yy) @ np.linalg.inv(np.eye(2) + 50.0 * yy)
        s11.append(abs(s[0, 0]) ** 2)
    refl = [(a.name, f, decibels(np.array(s11)), True)]
    rad = [(a.name, f, decibels(r['p_radiated'] / r['p_available']), True)]
    lossless = float(np.min(r['p_radiated'] / r['p_accepted']))
    if a.other:
        o = np.load(a.other, allow_pickle=True)
        fo, so = o['f'], o['S']
        lab = [str(x) for x in o['labels']]
        e = lab.index(str(o['exc_label']))
        keep = (fo >= f[0]) & (fo <= f[-1])
        p11 = np.abs(so[e][keep]) ** 2
        gone = np.sum(np.abs(so[:, keep]) ** 2, axis=0)
        refl.append((a.other_name, fo[keep], decibels(p11), False))
        rad.append((a.other_name, fo[keep], decibels(1.0 - gone), False))
    stem = os.path.splitext(a.sweep)[0]
    short = a.other_name.split(' (')[0]

    fig, ax = figure('Reflection at the H feed (S11)',
                     'The %s, in 50 ohms' % a.what, 'S11 (dB)',
                     'V feed closed on 50 ohms. No loss in the model%s.'
                     % ('s' if a.other else ''))
    draw(ax, refl, a.mark, 'top')
    ax.set_ylim(top=0.0)
    fig.savefig(stem + '_s11.png')

    note = ('No loss in the model: %.2f %% of what enters the feed is '
            'radiated.' % (100.0 * lossless))
    if a.other:
        note = ('No loss in the models. glint: far field, integrated. %s: '
                '1 - |S11|\u00b2 - |S21|\u00b2.' % short)
    fig, ax = figure('Radiated power over power available from the feed',
                     'The %s, H feed driven from 50 ohms' % a.what,
                     'Radiated / available (dB)', note)
    draw(ax, rad, a.mark, 'bottom')
    ax.set_ylim(top=0.0)
    fig.savefig(stem + '_radiated.png')
    print('wrote %s_s11.png and %s_radiated.png' % (stem, stem))


if __name__ == '__main__':
    main()
