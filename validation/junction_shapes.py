# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Bodies with junctions, for ``validate_junction.py``,
``validate_junction_kernels.py`` and ``studies/junction.py``. Not a
validator: it runs nothing.

Each is welded from plates and boxes whose vertices coincide along the
lines where they meet (``surfmesh.weld``), and oriented. ``a`` is the
side of the plate or the box and ``n`` the mesh cells along it; the
first mesh's triangles come first, so the triangles of a fin, a wall or
a tube are those from ``plate(a, a, n, n).nt`` or ``box(a, a, a, n).nt``
on.
"""
import surfmesh as tm

_UP = dict(x=(1.0, 0.0, 0.0), y=(0.0, 0.0, 1.0))     # a plate stood upright


def tee(a, n, h=0.5):
    """A plate in z = 0 with a fin ``h a`` high standing on its line
    y = 0: edges of three triangles along the foot."""
    fin = tm.placed(tm.plate(a, h * a, n, int(round(h * n))),
                    (0.0, 0.0, 0.5 * h * a), **_UP)
    return tm.weld([tm.plate(a, a, n, n), fin]).orient()


def cross(a, n):
    """Two plates through each other along the line y = z = 0: edges of
    four triangles."""
    other = tm.placed(tm.plate(a, a, n, n), (0.0, 0.0, 0.0), **_UP)
    return tm.weld([tm.plate(a, a, n, n), other]).orient()


def box_fin(a, n, h=0.5):
    """A closed box with a fin ``h a`` high on the middle of its lid."""
    fin = tm.placed(tm.plate(a, h * a, n, int(round(h * n))),
                    (0.0, 0.0, 0.5 * a + 0.5 * h * a), **_UP)
    return tm.weld([tm.box(a, a, a, n), fin]).orient()


def box_wall(a, n):
    """A closed box with a wall across its inside, three quarters of the
    way up."""
    z = -0.5 * a + a * int(round(0.75 * n)) / n
    return tm.weld([tm.box(a, a, a, n),
                    tm.plate(a, a, n, n, center=(0.0, 0.0, z))]).orient()


def box_baffle(a, n):
    """A closed box with a fin half its height standing on its floor,
    inside."""
    fin = tm.placed(tm.plate(a, 0.5 * a, n, n // 2),
                    (0.0, 0.0, -0.25 * a), **_UP)
    return tm.weld([tm.box(a, a, a, n), fin]).orient()


def box_tube(a, n):
    """A closed box with an open square tube, half as wide and half as
    high as the box, standing on its lid: the foot is a closed loop."""
    h, m = 0.5 * a, n // 2
    side = tm.plate(h, h, m, m)
    z = 0.5 * a + 0.5 * h
    walls = [tm.placed(side, (0.0, s * 0.5 * h, z), **_UP)
             for s in (-1.0, 1.0)]
    walls += [tm.placed(side, (s * 0.5 * h, 0.0, z), (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0)) for s in (-1.0, 1.0)]
    return tm.weld([tm.box(a, a, a, n)] + walls).orient()


def two_boxes(a, n):
    """Two closed boxes with a face in common, the plane x = a / 2."""
    one = tm.box(a, a, a, n)
    return tm.weld([one, tm.TriMesh(one.v + [a, 0.0, 0.0], one.t)]).orient()
