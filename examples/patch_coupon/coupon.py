# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""A cavity-backed air patch antenna as PEC surfaces, and its two-port.

The antenna is one cell of a 1420 MHz dual-polarised array, built as a
test coupon: a metal plate on a centre post above a ground plane, fed by
two screws on its centre lines (H on +x, V on +y), inside a closed
square of sheet-metal walls. Dimensions in millimetres:

    ground    130 x 130, the copper of the board's sky side
    plate     84.6 square as first designed, 89.0 since it was retuned
              for 1420.4 MHz with this model (the case ``retuned``);
              2 thick, its underside 6 above the ground
    post      a centre standoff, 5 across, ground to plate
    feeds     M2.5 screws, ground to plate, 16.5 from the centre
    walls     25 high, a square 105.6 on a side, of brass 0.5 thick:
              sheets without thickness in the model

Everything is a perfect conductor in free space. The board behind the
ground plane, the feed lines on its back and the connectors are not in
the model: a port is at the foot of its screw.

Sheets, and a junction where they stand
---------------------------------------
The walls are sheets standing on the ground, and the ground runs on
under them. Along the foot of a wall three surfaces meet, the wall and
the ground on either side of it: every mesh edge there has three
triangles and carries two basis functions (``surfmesh.RWG``; prototype
16 in docs/prototype_plan.md). The tops of the walls are free edges, as
the outline of the board is. ``report`` counts all of these.

As built the walls are soldered at their feet only. ``lift`` models
that: the walls stand that far clear of the ground, and under each foot
a tab of sheet goes down to it, so the junction is the 39 feet and no
more. It moves the match by a megahertz at most.

The example was first drawn when the basis wanted every mesh edge
shared by at most two triangles, and a wall was then a solid: its two
faces rose from the two edges of a slot in the ground and met across
its top. That model is kept (``tw``, the thickness of the solid wall)
because it is the check on this one. Measured 2026-12-14, the
impedance at the H feed at 1500 MHz: 50.8 - 0.4j ohm with walls 1 mm
thick, 52.5 + 0.4j at 0.5 mm, 53.4 + 0.9j at 0.25 mm, and 54.3 + 1.7j
with sheets, a third of an ohm from where a straight line through the
last two solid ones arrives at no thickness (54.2 + 1.3j). A finer
mesh moves the answer by 1.6 ohm.

The plate is a solid and the post and the screws are tubes joined to
it, with a hole in the ground at the foot of each (and in the plate,
where the plate is a sheet). The holes are 2.5 and 5 mm across, a
hundredth of a wavelength. ``discs`` keeps the ground under them: the
foot of each is then a junction too, and the plate and the tubes close
off a space of their own.

Ports
-----
A voltage gap round the foot of each screw: the functions that cross
from the ground into the screw on the ring of mesh edges where the two
meet (``excitation.DeltaGap``). The two-port admittance is the current
through each gap for a volt across each. With ``discs`` the ring is a
junction and the gap can be on either side of it (``ports``, ``gap``);
the three ways of drawing the foot differ by a capacitance across the
port of 32 or 66 fF and by nothing else that can be measured.

The matrix
----------
The body is 0.6 wavelengths across, so the dense matrix is the tool. It
is made by the near-matrix code with a single leaf box holding the whole
body, with the oracle's rules: that is the oracle's matrix
(``validation/validate_mlfmm.py``), and the compiled kernels make it in
a fraction of the time of ``dense.assemble`` where they are built.

Needs the ``gmsh`` program.
"""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'src'))
import dense                    # noqa: E402
import excitation as exc        # noqa: E402
import farfield as ff           # noqa: E402
import mlfmm                    # noqa: E402
import surfmesh as tm           # noqa: E402

MM = 1e-3
CELL, WALL_H, GAP = 105.6, 25.0, 6.0

# the bodies: what is built, and what the mesh sizes default to (the
# walls are sheets unless ``tw`` is given)
CASES = {
    # the coupon as first designed
    'coupon': dict(walls=1, plate_t=2.0, ground=130.0, plate=84.6,
                   feed=16.5),
    # the coupon with the plate retuned for 1420.4 MHz (README.md)
    'retuned': dict(walls=1, plate_t=2.0, ground=130.0, plate=89.0,
                    feed=16.5),
    # the same without its walls
    'nowall': dict(walls=0, plate_t=2.0, ground=130.0, plate=84.6,
                   feed=16.5),
    # an isolated sheet patch, as in an earlier FDTD run of the design
    'isolated': dict(walls=0, plate_t=0.0, ground=145.0, plate=86.6,
                     feed=17.7),
}
MESHES = {
    'coarse': dict(h_max=12.0, h_plate=8.0, h_top=4.0, h_rod=2.0),
    'fine': dict(h_max=10.0, h_plate=5.0, h_top=3.0, h_rod=1.5),
}


def feet(foot=3.0):
    """Where the walls are soldered to the ground as built: the centre
    of each foot and the wall it is on (``'x'``: a wall along x), ten to
    a wall at 5.28 + 10.56 n mm from its corner, less the one left off
    the +y wall where the H feed line passes under it: 39."""
    half = CELL / 2
    along = -half + 5.28 + 10.56 * np.arange(10)
    out = []
    for side in (-half, half):
        for a in along:
            if side > 0 and abs(a - 15.84) < 1e-6:
                continue                           # the foot left off
            out.append((a, side, 'x'))
        out += [(side, a, 'y') for a in along]
    return out


def geo(walls=1, plate_t=2.0, ground=130.0, plate=84.6, feed=16.5, tw=0.0,
        rod=1.25, post=2.5, h_max=12.0, h_plate=8.0, h_top=4.0, h_rod=2.0,
        curv=8, lift=0.0, foot=3.0, h_foot=None, discs=False, **_):
    """The Gmsh script of the body, in millimetres.

    ``walls=0`` leaves the walls out. ``tw`` is the wall thickness:
    ``0``, sheets standing on the ground, which runs on under them;
    more, a solid ring that thick with the ground cut away under it.
    ``plate_t=0`` makes the plate a sheet. ``rod`` and ``post`` are the
    radii of the feed screws and the centre post. ``discs`` keeps the
    ground under the post and the screws.

    ``lift=0`` joins the walls to the ground along their whole length.
    ``lift > 0`` is the contact as built: the walls stand ``lift`` mm
    clear of the ground and touch it only at their feet
    (:func:`feet`), each ``foot`` mm long: a tab of sheet under a sheet
    wall, a block under a solid one.

    The mesh sizes: ``h_max`` on the ground away from the plate,
    ``h_plate`` on the plate and on the ground under and round it,
    ``h_top`` along the tops of the walls, ``h_rod`` round the rods,
    ``h_foot`` along the foot of the walls and on the ground beside it
    (``lift`` if not given; with ``lift=0`` nothing finer than the rest
    unless it is given); ``curv`` is the number of edges round a circle.
    """
    sheet = bool(walls) and tw == 0
    band = bool(walls) and (lift > 0 or (sheet and h_foot is not None))
    d = dict(tw=tw, g=ground, g2=ground / 2, half=CELL / 2, cell=CELL,
             wh=WALL_H, p=plate, p2=plate / 2, gap=GAP, pt=plate_t,
             post=post, rod=rod, feed=feed, h_max=h_max, h_plate=h_plate,
             h_top=h_top, h_rod=h_rod, curv=int(curv), lift=lift,
             h_foot=lift if h_foot is None else h_foot,
             mar=tw if tw > 0 else 1.0)
    out = ['SetFactory("OpenCASCADE");', 'tw = %(tw)g; e = 1e-3;',
           'Rectangle(1) = {-%(g2)g, -%(g2)g, 0, %(g)g, %(g)g};']
    solids, pads = [], []
    if sheet:
        # sheets: the square's outline drawn upward, and under it at each
        # foot a tab down to the ground where the walls stand clear
        out += ['pw = newp; Point(pw) = {-%(half)g, -%(half)g, %(lift)g}; '
                'Point(pw + 1) = {%(half)g, -%(half)g, %(lift)g}; '
                'Point(pw + 2) = {%(half)g, %(half)g, %(lift)g}; '
                'Point(pw + 3) = {-%(half)g, %(half)g, %(lift)g};',
                'lw = newl; Line(lw) = {pw, pw + 1}; '
                'Line(lw + 1) = {pw + 1, pw + 2}; '
                'Line(lw + 2) = {pw + 2, pw + 3}; Line(lw + 3) = {pw + 3, pw};',
                'Extrude {0, 0, %(wh)g - %(lift)g} '
                '{ Curve{lw, lw + 1, lw + 2, lw + 3}; }']
        if lift > 0:
            for x, y, axis in feet(foot):
                dx, dy = (foot / 2, 0.0) if axis == 'x' else (0.0, foot / 2)
                out += ['pt = newp; Point(pt) = {%.6g, %.6g, 0}; '
                        'Point(pt + 1) = {%.6g, %.6g, 0}; lt = newl; '
                        'Line(lt) = {pt, pt + 1}; '
                        'Extrude {0, 0, %%(lift)g} { Curve{lt}; }'
                        % (x - dx, y - dy, x + dx, y + dy)]
        out += ['sh() = Surface{:};']      # the ground, the walls, the tabs
    elif walls:                            # a square ring, as a solid
        out += ['Box(1) = {-%(half)g - tw/2, -%(half)g - tw/2, %(lift)g, '
                '%(cell)g + tw, %(cell)g + tw, %(wh)g - %(lift)g};',
                'Box(2) = {-%(half)g + tw/2, -%(half)g + tw/2, -1, '
                '%(cell)g - tw, %(cell)g - tw, %(wh)g + 2};',
                'BooleanDifference(3) = { Volume{1}; Delete; }'
                '{ Volume{2}; Delete; };']
        solids.append('3')
        if lift > 0:                       # and a block under it at each foot
            blocks = []
            for i, (x, y, axis) in enumerate(feet(foot)):
                lx, ly = (foot, tw) if axis == 'x' else (tw, foot)
                pads.append((x - lx / 2, y - ly / 2, x + lx / 2, y + ly / 2))
                out += ['Box(%d) = {%.6g, %.6g, 0, %.6g, %.6g, %.6g};'
                        % (100 + i, x - lx / 2, y - ly / 2, lx, ly, lift)]
                blocks.append(str(100 + i))
            out += ['BooleanUnion(9) = { Volume{3}; Delete; }{ Volume{'
                    + ', '.join(blocks) + '}; Delete; };']
            solids[-1] = '9'
    out += ['Cylinder(5) = {0, 0, 0, 0, 0, %(gap)g, %(post)g};',
            'Cylinder(6) = {%(feed)g, 0, 0, 0, 0, %(gap)g, %(rod)g};',
            'Cylinder(7) = {0, %(feed)g, 0, 0, 0, %(gap)g, %(rod)g};']
    sheets = 'sh()' if sheet else '1'
    if plate_t > 0:                        # plate, post and screws: one solid
        out += ['Box(4) = {-%(p2)g, -%(p2)g, %(gap)g, %(p)g, %(p)g, %(pt)g};',
                'BooleanUnion(8) = { Volume{4}; Delete; }'
                '{ Volume{5, 6, 7}; Delete; };']
        solids.append('8')
    else:                                  # a sheet, the rods through it
        out += ['pl = news; Rectangle(pl) = {-%(p2)g, -%(p2)g, %(gap)g, '
                '%(p)g, %(p)g};']
        sheets += ', pl'
        solids += ['5', '6', '7']
    if band:
        # the fine mesh along the foot of the walls would spread over
        # all of the ground inside them: cut the ground in three, so
        # that it stays in a band under the walls
        out += ['gi = news; Rectangle(gi) = {-%(half)g + 4, -%(half)g + 4, 0, '
                '%(cell)g - 8, %(cell)g - 8};',
                'go = news; Rectangle(go) = {-%(half)g - 4, -%(half)g - 4, 0, '
                '%(cell)g + 8, %(cell)g + 8};']
        sheets += ', gi, go'
    # cut the sheets by the solids, then keep the outside: every surface
    # but the pieces of sheet that lie inside a solid's footprint
    out += ['BooleanFragments{ Surface{' + sheets + '}; Delete; }{ Volume{'
            + ', '.join(solids) + '}; Delete; }',
            'Delete { Volume{:}; }', 'keep() = Surface{:};']
    for z in ([] if discs else [0.0]) + ([] if plate_t > 0 else [GAP]):
        for cx, cy, r in ((0.0, 0.0, post), (feed, 0.0, rod),
                          (0.0, feed, rod)):
            out += ['dd() = Surface In BoundingBox{%g - e, %g - e, %g - e, '
                    '%g + e, %g + e, %g + e}; keep() -= dd();'
                    % (cx - r, cy - r, z, cx + r, cy + r, z)]
    for x0, y0, x1, y1 in pads:            # the ground under a foot
        out += ['dd() = Surface In BoundingBox{%.6g - e, %.6g - e, -e, '
                '%.6g + e, %.6g + e, e}; keep() -= dd();' % (x0, y0, x1, y1)]
    if walls and not sheet and lift == 0:  # the strip of ground under a wall
        out += ['inner() = Surface In BoundingBox{-%(half)g + tw/2 - e, '
                '-%(half)g + tw/2 - e, -e, %(half)g - tw/2 + e, '
                '%(half)g - tw/2 + e, e};',
                'ring() = Surface In BoundingBox{-%(half)g - tw/2 - e, '
                '-%(half)g - tw/2 - e, -e, %(half)g + tw/2 + e, '
                '%(half)g + tw/2 + e, e};',
                'ring() -= inner(); keep() -= ring();']
    out += ['Physical Surface(1) = {keep()};',
            'MeshSize{ Point{:} } = %(h_max)g;',
            'top() = Point In BoundingBox{-%(g2)g, -%(g2)g, %(wh)g - e, '
            '%(g2)g, %(g2)g, %(wh)g + e};',
            'MeshSize{ top() } = %(h_top)g;',
            'pl() = Point In BoundingBox{-%(p2)g - e, -%(p2)g - e, '
            '%(gap)g - e, %(p2)g + e, %(p2)g + e, %(gap)g + %(pt)g + e};',
            'MeshSize{ pl() } = %(h_plate)g;',
            'rods() = Point In BoundingBox{-%(post)g - e, -%(post)g - e, -e, '
            '%(feed)g + %(post)g, %(feed)g + %(post)g, %(gap)g + e};',
            'MeshSize{ rods() } = %(h_rod)g;',
            ] + ([] if not band else [
            # the foot of lifted walls, and the ground under it
            'low() = Point In BoundingBox{-%(half)g - %(mar)g, '
            '-%(half)g - %(mar)g, -e, %(half)g + %(mar)g, %(half)g + %(mar)g, '
            '%(lift)g + e};',
            'far() = Point In BoundingBox{-%(half)g + 2, -%(half)g + 2, -e, '
            '%(half)g - 2, %(half)g - 2, %(lift)g + e};',
            'low() -= far(); MeshSize{ low() } = %(h_foot)g;']) + [
            # the cavity under and round the plate: the ground as fine
            # as the plate
            'Field[1] = Box; Field[1].VIn = %(h_plate)g; '
            'Field[1].VOut = %(h_max)g;',
            'Field[1].XMin = -%(half)g; Field[1].XMax = %(half)g; '
            'Field[1].YMin = -%(half)g; Field[1].YMax = %(half)g;',
            'Field[1].ZMin = -1; Field[1].ZMax = %(gap)g + %(pt)g + 1; '
            'Field[1].Thickness = 6;',
            ] + (['Background Field = 1;'] if not band else [
            'Field[%d] = Box; Field[%d].VIn = %%(h_foot)g; '
            'Field[%d].VOut = %%(h_max)g; Field[%d].XMin = %.6g; '
            'Field[%d].XMax = %.6g; Field[%d].YMin = %.6g; '
            'Field[%d].YMax = %.6g; Field[%d].ZMin = -0.5; '
            'Field[%d].ZMax = %%(lift)g + 0.5; Field[%d].Thickness = 2;'
            % ((n,) * 4 + (x0,) + (n,) + (x1,) + (n,) + (y0,) + (n,) + (y1,)
               + (n,) * 3)
            for n, (x0, x1, y0, y1) in enumerate((
                (-CELL / 2 - 1.5, CELL / 2 + 1.5, -CELL / 2 - 1.5,
                 -CELL / 2 + 1.5),
                (-CELL / 2 - 1.5, CELL / 2 + 1.5, CELL / 2 - 1.5,
                 CELL / 2 + 1.5),
                (-CELL / 2 - 1.5, -CELL / 2 + 1.5, -CELL / 2 - 1.5,
                 CELL / 2 + 1.5),
                (CELL / 2 - 1.5, CELL / 2 + 1.5, -CELL / 2 - 1.5,
                 CELL / 2 + 1.5)), start=2)] + [
            'Field[6] = Min; Field[6].FieldsList = {1, 2, 3, 4, 5};',
            'Background Field = 6;']) + [
            'Mesh.MeshSizeFromCurvature = %(curv)d;',
            'Mesh.MeshSizeMax = %(h_max)g;', 'Mesh.MeshSizeMin = 0.3;',
            'Mesh.Algorithm = 6;']
    return '\n'.join(out) % d


def build(**kw):
    """The body's mesh, in metres, oriented, and its RWG basis."""
    mesh = tm.run_gmsh(geo(**kw))
    mesh = tm.TriMesh(mesh.v * MM, mesh.t)
    mesh.orient()
    return mesh, tm.RWG(mesh)


def ports(rwg, feed=16.5, rod=1.25, gap='screw', **_):
    """The H and the V port: a voltage gap round the foot of each feed
    screw, positive current flowing up the screw.

    Where the ground is cut away under a screw there is one place for
    the gap, between the screw and the edge of its hole. Where the
    ground runs on under it (``discs``) the foot is a junction of the
    screw, the ground round it and the disc of ground under it, and
    there are two: ``gap='screw'`` puts the gap in the screw, just above
    the ground; ``gap='ground'`` puts it in the ground round the foot,
    and the disc stays with the screw as its closed end."""
    mesh = rwg.mesh
    v = mesh.v[rwg.edge]                                   # (n, 2, 3)
    up = mesh.centroid[:, 2] > 1e-9
    out = []
    for cx, cy in ((feed, 0.0), (0.0, feed)):
        r = np.hypot(v[:, :, 0] - cx * MM, v[:, :, 1] - cy * MM)
        ring = np.flatnonzero(np.all((r < 1.02 * rod * MM)
                                     & (np.abs(v[:, :, 2]) < 1e-9), axis=1))
        beyond = up
        if gap == 'ground':
            beyond = up | (np.hypot(mesh.centroid[:, 0] - cx * MM,
                                    mesh.centroid[:, 1] - cy * MM) < rod * MM)
        out.append(exc.DeltaGap(rwg, ring, beyond=beyond))
    return out


def _local_edges(mesh):
    """For every triangle and each of its edges (the edge opposite
    vertex ``i``): the two ends in millimetres, ``(nt, 3, 2, 3)``, and a
    number that is the same for the triangles that share the edge."""
    i, j = mesh.t[:, [1, 2, 0]], mesh.t[:, [2, 0, 1]]
    key = np.minimum(i, j) * len(mesh.v) + np.maximum(i, j)
    return np.stack([mesh.v[i], mesh.v[j]], axis=2) / MM, key


def _foot(mesh, tw):
    """The mesh edges along which the walls are joined to the ground,
    as a mask over ``(triangle, edge)``, and which triangles stand above
    the ground. Solid walls: the foot of the inner and of the outer
    face. Sheets: the line they stand on, or their tabs."""
    ends, key = _local_edges(mesh)
    raised = mesh.centroid[:, 2] > 1e-9
    r = np.max(np.abs(ends[..., :2]), axis=3)              # (nt, 3, 2)
    line = np.zeros(r.shape[:2], dtype=bool)
    for rr in {CELL / 2 - tw / 2, CELL / 2 + tw / 2}:
        line |= np.all(np.abs(r - rr) < 1e-6, axis=2)
    line &= np.all(np.abs(ends[..., 2]) < 1e-9, axis=2)
    joined = line & np.isin(key, key[raised][line[raised]])
    return joined, raised


def report(rwg, walls=1, ground=130.0, plate=84.6, plate_t=2.0, tw=0.0,
           **_):
    """What the mesh is, as lines of text: its size, how many triangles
    share its edges, that the only free edges are the outlines that
    should be free, that the only junctions are where they should be,
    and how the walls are joined to the ground."""
    mesh = rwg.mesh
    ends, key = _local_edges(mesh)
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    ends = ends.reshape(-1, 2, 3)[first]                   # one a mesh edge
    e = mesh.edge_lengths() / MM
    lines = ['%d triangles, %d unknowns, edges %.2f to %.2f mm'
             % (mesh.nt, rwg.n, e.min(), e.max()),
             'mesh edges shared by one triangle: %d, by two: %d, by three '
             '(junctions): %d, by more: %d'
             % ((cnt == 1).sum(), (cnt == 2).sum(), (cnt == 3).sum(),
                (cnt > 3).sum())]
    r = np.max(np.abs(ends[..., :2]), axis=2)              # (edges, 2)
    z = ends[..., 2]
    flat = np.all(np.abs(z) < 1e-9, axis=1)
    on_line = np.all(np.abs(r - CELL / 2) < 1e-6, axis=1)
    free = cnt == 1
    on_board = free & flat & np.all(r > ground / 2 - 1e-6, axis=1)
    on_plate = free & (plate_t == 0) & np.all(
        np.abs(z - GAP) < 1e-9, axis=1) & np.all(r > plate / 2 - 1e-6, axis=1)
    on_walls = free & bool(walls) & (tw == 0) & on_line & ~flat
    lines.append('free edges: %d on the outline of the board, %d on the '
                 'outline of the plate, %d on the rims of the walls, %d '
                 'elsewhere'
                 % (on_board.sum(), on_plate.sum(), on_walls.sum(),
                    (free & ~on_board & ~on_plate & ~on_walls).sum()))
    junc = cnt > 2
    at_walls = junc & flat & on_line & bool(walls) & (tw == 0)
    at_rods = junc & flat & np.all(r < CELL / 2 - 1.0, axis=1)
    if junc.any():
        lines.append('junctions: %d along the foot of the walls, %d round '
                     'the feet of the post and the screws, %d elsewhere; '
                     '%d of the unknowns are on them'
                     % (at_walls.sum(), at_rods.sum(),
                        (junc & ~at_walls & ~at_rods).sum(),
                        rwg.junction.sum()))
    if walls and tw == 0:
        length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        lines.append('the walls are joined to the ground along %.1f mm of '
                     'the %.1f mm round them: %d mesh edges, each shared by '
                     'a wall triangle and a ground triangle on either side '
                     'of it, and carrying two functions'
                     % (length[at_walls].sum(), 4 * CELL, at_walls.sum()))
    elif walls:
        v = mesh.v[rwg.edge] / MM
        z_p = mesh.centroid[rwg.tri_p][:, 2]
        z_m = mesh.centroid[rwg.tri_m][:, 2]
        flat = np.all(np.abs(v[:, :, 2]) < 1e-9, axis=1)
        r = np.max(np.abs(v[:, :, :2]), axis=2)
        for name, rr in (('inner', CELL / 2 - tw / 2),
                         ('outer', CELL / 2 + tw / 2)):
            base = flat & np.all(np.abs(r - rr) < 1e-6, axis=1)
            joined = base & ((z_p > 1e-9) ^ (z_m > 1e-9))
            lines.append('the %s face of the walls is joined to the ground '
                         'along %.1f mm of the %.1f mm round it: %d mesh '
                         'edges, each carrying a function from a ground '
                         'triangle to a wall triangle'
                         % (name, rwg.length[joined].sum() / MM, 8 * rr,
                            joined.sum()))
    return lines


def edge_current(rwg, sol):
    """The current that leaves each triangle across each of its edges
    for the solution ``sol`` (amperes), ``(nt, 3)``: the functions on
    the edge, two of them at a junction, each with its sign there."""
    f = rwg.tri_fun
    c = np.where(f >= 0, np.asarray(sol)[np.maximum(f, 0)], 0.0)
    return np.sum(c * rwg.tri_sign, axis=2) * rwg.tri_len


def joint_current(rwg, sol, tw=0.0, **_):
    """The current that crosses the foot of the walls for the solution
    ``sol`` (amperes): what the ground inside the walls brings to it,
    what the ground outside them does, and what goes up the walls, each
    the magnitudes of the currents across the mesh edges of the foot
    added up. With sheets the two grounds meet the wall at one edge and
    the wall carries their sum there; with solid walls the ground inside
    is joined to the inner face and the ground outside to the outer."""
    mesh = rwg.mesh
    joined, raised = _foot(mesh, tw)
    cur = np.abs(edge_current(rwg, sol))
    inside = ~raised & (np.max(np.abs(mesh.centroid[:, :2]), axis=1)
                        < CELL / 2 * MM)
    outside = ~raised & ~inside
    return tuple(float(np.sum(cur[joined & who[:, None]]))
                 for who in (inside, outside, raised))


def matrix(rwg, k):
    """The EFIE matrix at wavenumber ``k`` with the oracle's rules: the
    near matrix of a tree whose one leaf box holds the whole body."""
    tree = mlfmm.Tree(rwg.mesh.v[rwg.edge].mean(axis=1), 10.0)
    if tree.levels != 0 or not np.array_equal(tree.order, np.arange(rwg.n)):
        raise ValueError('the body does not fit one leaf box')
    return mlfmm.near_matrix(rwg, k, tree, rules=dense.Rules(),
                             dtype=np.complex128).toarray()


def two_port(rwg, prt, f):
    """The admittance matrix (siemens) of the ports ``prt`` at ``f``
    hertz, ``y[b, a]`` the current through port ``b`` for a volt at port
    ``a``, and the two currents on the body, one for each port driven."""
    k = 2 * np.pi * f / dense.C0
    lu = sla.lu_factor(matrix(rwg, k), overwrite_a=True, check_finite=False)
    sols = [sla.lu_solve(lu, p.rhs(1.0)) for p in prt]
    y = np.array([[prt[b].current(sols[a]) for a in range(len(prt))]
                  for b in range(len(prt))])
    return y, sols


def fed(y, sols, z0=50.0):
    """The H feed driven from a source of 1 V behind ``z0``, the V feed
    closed on ``z0``: ``(coef, v, i)``, the current on the body and the
    voltages and currents at the two ports."""
    v = np.linalg.solve(np.eye(2) + z0 * y, np.array([1.0, 0.0]))
    return v[0] * sols[0] + v[1] * sols[1], v, y @ v


def radiated_power(rwg, coef, k, ntheta=32):
    """The power radiated by the current ``coef`` (watts, peak
    amplitudes): its far field integrated over the sphere, by a
    Gauss-Legendre rule in ``cos(theta)`` and equal steps in phi."""
    mu, wmu = np.polynomial.legendre.leggauss(ntheta)
    nphi = 2 * ntheta
    theta, phi = np.meshgrid(np.arccos(mu), 2 * np.pi * np.arange(nphi) / nphi,
                             indexing='ij')
    rhat = ff.directions(theta.ravel(), phi.ravel())[0]
    w = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
    f = ff.far_field(rwg, coef, k, rhat)
    return float(np.sum(np.sum(np.abs(f) ** 2, axis=1) * w) / (2 * dense.ETA0))


def s_params(y, z0=50.0):
    """Scattering parameters from an admittance matrix."""
    eye = np.eye(len(y))
    return (eye - z0 * y) @ np.linalg.inv(eye + z0 * y)
