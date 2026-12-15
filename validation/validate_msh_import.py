# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Gmsh import, and the generators that use the gmsh program.

Needs the ``gmsh`` command; SKIPs without it.

Gates
-----
1. A sphere meshed by gmsh and read back: both ``.msh`` formats (2.2 and
   4.1, ASCII) give the same closed surface; after ``orient()`` it is
   outward, its area is a sphere's to within the faceting error, and it
   carries 3/2 functions per triangle.
2. ``slotted_plate``: the plate's area and the slots' are exact (the
   mesh follows the slots' outlines), the mesh edge is ``h_slot`` at a
   slot and ``h`` away from it, and no triangle is a sliver. A slot
   inside the plate leaves it in one piece with the slot's outline as
   new boundary; a slot from edge to edge cuts it in two.
3. ``subset``: the basis on the slotted plate is the basis on the filled
   one less the functions that touch a slot, in the same order and with
   the same signs, so the slotted plate's EFIE matrix is a block of the
   filled plate's (to rounding).
4. ``bent``: every vertex on the cylinder, heights and arc lengths kept,
   normals outward, and the flat mesh's own edge lengths to within the
   chord's shortening.
5. Junctions as Gmsh meshes them (``BooleanFragments``): a fin on a
   plate and a fin on a box, read and oriented as they come. The foot of
   the fin is edges of three triangles; the plate and its fin are one
   open piece, the box a closed piece with outward normals and its fin
   an open one; and the EFIE's backscatter is within 0.4 dB of the
   structured mesh's (``validate_junction.py``) at the same lambda/10,
   under three waves. Measured 2026-12-14: 0.22, 0.04 and 0.05 dB on
   the plate (382 triangles for the structured mesh's 300), 0.02, 0.03
   and 0.00 on the box (1060 for 832).
6. STL as Gmsh writes it (``surfmesh.read_stl``; its own gates are in
   ``validate_stl_import.py``): one mesh of the sphere saved as
   ``.msh``, as ASCII STL and as binary STL. Both STL files give the
   ``.msh`` file's triangles, corner for corner and in its order, the
   ASCII one to the last digit Gmsh prints and the binary one to single
   precision, with as many vertices and no edge left open.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm
from junction_shapes import box_fin, tee

if shutil.which('gmsh') is None:
    print('SKIP: the gmsh program is not installed')
    sys.exit(0)

fails = []


def check(name, ok, detail=''):
    print('%-52s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


GEO = """
SetFactory("OpenCASCADE");
Sphere(1) = {0, 0, 0, 0.5};
Mesh.CharacteristicLengthMin = 0.12;
Mesh.CharacteristicLengthMax = 0.12;
"""
work = tempfile.mkdtemp(prefix='glint_msh_')
try:
    geo = os.path.join(work, 'sphere.geo')
    with open(geo, 'w') as fh:
        fh.write(GEO)
    meshes = {}
    for fmt in ('msh2', 'msh4'):
        out = os.path.join(work, 'sphere_%s.msh' % fmt)
        run = subprocess.run(['gmsh', '-2', '-format', fmt, '-o', out, geo],
                             capture_output=True, text=True)
        if run.returncode != 0 or not os.path.exists(out):
            print('SKIP: gmsh could not mesh the test sphere (%s)' % fmt)
            sys.exit(0)
        meshes[fmt] = tm.read_msh(out).orient()
    for fmt, m in meshes.items():
        b = tm.RWG(m)
        check('%s: closed and oriented' % fmt,
              m.is_closed() and m.is_oriented())
        check('%s: outward after orient()' % fmt,
              m.volume() > 0
              and np.all(np.einsum('nk,nk->n', m.normal, m.centroid) > 0))
        ratio = m.area.sum() / np.pi                  # 4 pi 0.5^2 = pi
        check('%s: area is the sphere\'s, less faceting' % fmt,
              0.97 < ratio < 1.0, 'ratio %.4f' % ratio)
        check('%s: 3/2 functions per triangle' % fmt, 2 * b.n == 3 * m.nt,
              '%d triangles' % m.nt)
        r = np.linalg.norm(m.v, axis=1)
        check('%s: every vertex on the sphere' % fmt,
              np.abs(r - 0.5).max() < 1e-9, 'err %.1e' % np.abs(r - .5).max())
    a, b = meshes['msh2'], meshes['msh4']
    check('both formats: the same surface',
          a.nt == b.nt and abs(a.area.sum() - b.area.sum()) < 1e-12)
finally:
    shutil.rmtree(work, ignore_errors=True)

# ---- 2: a plate with slots ---------------------------------------------------
LX, LY, H, HS = 1.0, 0.6, 0.05, 0.005
SLOTS = [(0.1, 0.05, 0.24, 0.02, np.pi / 4)]          # x, y, length, width, angle
flat, plug = tm.slotted_plate(LX, LY, H, SLOTS, HS)
check('slotted plate: its area, and the slot\'s, exactly',
      abs(flat.area.sum() - LX * LY) < 1e-12
      and abs(flat.area[plug].sum() - 0.24 * 0.02) < 1e-12,
      'slot %.6f for %.6f' % (flat.area[plug].sum(), 0.24 * 0.02))
check('... in the plane z = 0, normals to +z',
      np.abs(flat.v[:, 2]).max() == 0.0 and np.all(flat.normal[:, 2] > 0)
      and flat.is_oriented())
pairs = flat._edges()[0]
length = np.linalg.norm(flat.v[pairs[:, 0]] - flat.v[pairs[:, 1]], axis=1)
mid = flat.v[pairs].mean(axis=1)[:, :2] - SLOTS[0][:2]
c, sn = np.cos(SLOTS[0][4]), np.sin(SLOTS[0][4])
u, w = mid @ np.array([c, sn]), mid @ np.array([-sn, c])
dist = np.hypot(np.maximum(np.abs(u) - 0.12, 0), np.maximum(np.abs(w) - 0.01, 0))
at_slot, away = dist < 0.01, dist > 0.2
check('... edge h_slot at the slot and h away from it',
      0.6 * HS < np.median(length[at_slot]) < 1.3 * HS
      and 0.8 * H < np.median(length[away]) < 1.2 * H
      and length.max() < 1.5 * H,
      'median %.4f and %.4f, longest %.4f'
      % (np.median(length[at_slot]), np.median(length[away]), length.max()))
tv = flat.tv
side = [np.linalg.norm(tv[:, i - 1] - tv[:, i - 2], axis=1) for i in range(3)]
half = 0.5 * sum(side)
quality = (8.0 * (half - side[0]) * (half - side[1]) * (half - side[2])
           / (side[0] * side[1] * side[2]))          # 1 for equilateral
check('... and no slivers', quality.min() > 0.4,
      'worst %.2f, mean %.2f' % (quality.min(), quality.mean()))
cut = tm.subset(flat, ~plug)
full_b, cut_b = tm.RWG(flat), tm.RWG(cut)
label = cut.components()[0]
check('a slot inside: one piece, the outline is new boundary',
      label.max() == 0 and cut_b.n_boundary > full_b.n_boundary
      and abs(cut.area.sum() - (LX * LY - 0.24 * 0.02)) < 1e-12,
      '%d boundary edges for %d' % (cut_b.n_boundary, full_b.n_boundary))
seam, seam_plug = tm.slotted_plate(LX, LY, H, [(0.2, 0.0, LY, 0.01, np.pi / 2)],
                                   0.005)
two = tm.subset(seam, ~seam_plug)
check('a slot from edge to edge: two pieces',
      two.components()[0].max() == 1
      and abs(two.area.sum() - (LX - 0.01) * LY) < 1e-12)

# ---- 3: the basis of a subset -------------------------------------------------
keep = ~plug[full_b.tri_p] & ~plug[full_b.tri_m]
same = (cut_b.n == int(keep.sum())
        and np.allclose(cut.v[cut_b.edge], flat.v[full_b.edge[keep]])
        and np.allclose(cut.centroid[cut_b.tri_p],
                        flat.centroid[full_b.tri_p[keep]]))
check('subset: the kept functions, in order, with their signs', same,
      '%d of %d' % (cut_b.n, full_b.n))
small, small_plug = tm.slotted_plate(0.4, 0.3, 0.05, [(0.0, 0.0, 0.2, 0.02, 0.3)],
                                     0.01)
sb = tm.RWG(small)
sk = ~small_plug[sb.tri_p] & ~small_plug[sb.tri_m]
k0 = 2 * np.pi / 0.5
z_full = dense.assemble(sb, k0)
z_cut = dense.assemble(tm.RWG(tm.subset(small, ~small_plug)), k0)
err = np.abs(z_cut - z_full[np.ix_(sk, sk)]).max() / np.abs(z_cut).max()
check("... so the slotted plate's matrix is a block of the filled one's",
      err < 1e-12, '%.1e' % err)

# ---- 4: bending ---------------------------------------------------------------
R = 0.4
roll = tm.bent(flat, R)
rad = np.hypot(roll.v[:, 0], roll.v[:, 1])
ang = np.arctan2(roll.v[:, 1], roll.v[:, 0])
check('bent: on the cylinder, heights and arc lengths kept',
      np.abs(rad - R).max() < 1e-12
      and np.abs(roll.v[:, 2] - flat.v[:, 1]).max() == 0.0
      and np.abs(R * ang - flat.v[:, 0]).max() < 1e-12)
outward = np.einsum('nk,nk->n', roll.normal[:, :2], roll.centroid[:, :2])
check('... normals outward, x = 0 on the +x axis',
      np.all(outward > 0) and roll.is_oriented())
lr = roll.edge_lengths()
check('... edges shortened by no more than the chord',
      np.all(lr <= length + 1e-15)
      and (1 - lr / length).max() < (H * 1.5 / R) ** 2 / 24 + 1e-12,
      'at most %.1e' % (1 - lr / length).max())
try:
    tm.bent(roll, R)
    refused = False
except ValueError:
    refused = True
check('... and a mesh off the plane is refused', refused)

# ---- 5: junctions as Gmsh meshes them ---------------------------------------
LAM = dense.C0 / 10e9
KJ = 2 * np.pi / LAM
SIDE = 0.78 * LAM
FIN = """SetFactory("OpenCASCADE");
%s
Rectangle(100) = {%.12g, 0, 0, %.12g, %.12g};
Rotate {{1, 0, 0}, {0, 0, 0}, Pi/2} { Surface{100}; }
Translate {0, 0, %.12g} { Surface{100}; }
BooleanFragments{ Surface{%s}; Delete; }{ Surface{100}; Delete; }
Mesh.MeshSizeMin = %.12g; Mesh.MeshSizeMax = %.12g;
Mesh.Algorithm = 6;
"""
on_plate = FIN % ('Rectangle(1) = {%.12g, %.12g, 0, %.12g, %.12g};'
                  % (-0.5 * LAM, -0.5 * LAM, LAM, LAM),
                  -0.5 * LAM, LAM, 0.5 * LAM, 0.0, '1', 0.1 * LAM, 0.1 * LAM)
on_box = FIN % ('Box(1) = {%.12g, %.12g, %.12g, %.12g, %.12g, %.12g};\n'
                'Delete { Volume{1}; }'
                % ((-0.5 * SIDE,) * 3 + (SIDE,) * 3),
                -0.5 * SIDE, SIDE, 0.5 * SIDE, 0.5 * SIDE, '1:6',
                SIDE / 8, SIDE / 8)
WAVES = (([0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
         ([0.0, np.sin(0.7), -np.cos(0.7)], [0.0, np.cos(0.7), np.sin(0.7)]),
         ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]))


def backscatter(rwg):
    z = dense.assemble(rwg, KJ)
    out = []
    for d, p in WAVES:
        v = exc.plane_wave(rwg, KJ, d, p)[0]
        out.append(10.0 * np.log10(4.0 * np.pi * abs(
            ff.monostatic(v, np.linalg.solve(z, v), KJ)) ** 2))
    return np.array(out)


for name, geo, ref, want, top in (
        ('a fin on a plate', on_plate, tee(LAM, 10), [False], 0.0),
        ('a fin on a box', on_box, box_fin(SIDE, 8), [True, False],
         0.5 * SIDE)):
    mesh = tm.run_gmsh(geo).orient()
    cnt = np.bincount(mesh._edges()[2], minlength=4)
    label, closed = mesh.components()
    rwg = tm.RWG(mesh)
    fin_tri = mesh.centroid[:, 2] > top + 1e-6 * LAM
    out = np.einsum('nk,nk->n', mesh.normal, mesh.centroid)
    ok = (cnt[3] > 0 and cnt[4:].sum() == 0 and closed.tolist() == want
          and rwg.n == int((cnt * (np.arange(len(cnt)) - 1))[2:].sum())
          and int(rwg.junction.sum()) == 2 * cnt[3]
          and not mesh.inward().any()
          and abs(mesh.area.sum() / ref.area.sum() - 1.0) < 1e-4)
    if len(want) == 2:                # the box closed and outward, the fin open
        ok = (ok and np.array_equal(label == 1, fin_tri)
              and np.all(out[~fin_tri] > 0))
    check('%s by Gmsh: junction edges, pieces, the basis' % name, ok,
          '%d triangles, %d edges of three' % (mesh.nt, cnt[3]))
    apart = np.abs(backscatter(rwg) - backscatter(tm.RWG(ref)))
    check("... and the structured mesh's backscatter", apart.max() < 0.4,
          '%.2f, %.2f and %.2f dB' % tuple(apart))

# ---- 6: STL as Gmsh writes it -------------------------------------------------
work = tempfile.mkdtemp(prefix='glint_stl_')
try:
    geo = os.path.join(work, 'sphere.geo')
    with open(geo, 'w') as fh:
        fh.write(GEO + 'Mesh 2;\nMesh.MshFileVersion = 2.2;\n'
                 'Save "sphere.msh";\nMesh.Binary = 0;\nSave "ascii.stl";\n'
                 'Mesh.Binary = 1;\nSave "binary.stl";\n')
    run = subprocess.run(['gmsh', '-nt', '1', geo, '-'], cwd=work,
                         capture_output=True, text=True)
    made = all(os.path.exists(os.path.join(work, f))
               for f in ('sphere.msh', 'ascii.stl', 'binary.stl'))
    check('gmsh writes the sphere as .msh and as STL, twice',
          run.returncode == 0 and made)
    if made:
        ref = tm.read_msh(os.path.join(work, 'sphere.msh'))
        for name, gate in (('ascii', 1e-15), ('binary', 1e-7)):
            with open(os.path.join(work, name + '.stl'), 'rb') as fh:
                text = fh.read(5) == b'solid'
            got = tm.read_stl(os.path.join(work, name + '.stl'))
            err = (np.abs(got.v[got.t] - ref.v[ref.t]).max()
                   if got.nt == ref.nt else np.inf)
            check("Gmsh's %s STL: the .msh file's triangles" % name,
                  text == (name == 'ascii') and err <= gate
                  and got.nv == ref.nv and got.is_closed(),
                  '%d triangles, %d vertices, off by %.1e'
                  % (got.nt, got.nv, err))
finally:
    shutil.rmtree(work, ignore_errors=True)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
