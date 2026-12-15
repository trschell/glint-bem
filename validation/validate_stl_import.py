# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""STL import (``surfmesh.read_stl``).

The files are written here, by a writer of a dozen lines that shares
nothing with the reader. (An STL file written by the gmsh program is
read in ``validate_msh_import.py``.)

Gates
-----
1. Round trip. A sphere, a plate, a box with a fin on it and two plates
   through each other, written facet by facet and read back: from an
   ASCII file with 17 digits every triangle has its three corners back
   to the last bit, in the file's order; from a binary file, the same
   rounded to single precision. No vertex is left double, vertices are
   numbered as the file first names them, and what is closed, what the
   pieces are, the junction edges and the number of functions are the
   original's. The orientation is the file's.
2. The solution. The EFIE's backscatter on the mesh read back is the
   original's: to rounding from the ASCII file, to single precision from
   the binary one. On a body with a junction too, where the vertex
   numbers decide which two triangles each function gets.
3. Units and tolerance. ``scale`` turns a file in millimetres into
   metres. With every corner of every facet moved on its own by up to
   2e-7 of the size, the default tolerance still makes one surface of
   them, the original's, whatever the file's unit; ``tol=0`` leaves
   every facet on its own.
4. Facets that are not triangles of the surface: one with two corners in
   one point, one with all three in one, a facet given twice and once
   more the other way round. The mesh read is the original. A facet with
   two corners closer than the tolerance goes the same way, and stays,
   a sliver, with ``tol=0``. A facet with a corner on the line between
   its other two, which CAD programs write where a corner of one face
   lies along the edge of the next: it goes, and the triangle beyond
   that edge is cut in two at the corner, so that the surface is in one
   piece there, with its area and its orientation; the same with the
   corner within the tolerance of the line, with two such corners on
   one edge, and at a free edge.
5. Files as they come. A binary file whose heading begins with "solid";
   normals that are zero or not numbers, and spare bytes in use; ASCII
   in capitals, with a byte-order mark, CR LF, tabs, blank lines, signs
   and capital exponents, no line end at the end, two solids in one
   file, and seven digits to a coordinate; 0 and -0 as one point.
6. Refusals, each a ``ValueError`` that names the file: an empty file,
   one that is not STL, a binary file cut short or padded, a loop of
   four corners, a file that stops inside a facet, a coordinate that is
   not a number or not finite, and a file with no facet that has an
   area.
7. ``TriMesh.quality``: 1 for an equilateral triangle, 2 / (1 + sqrt 2)
   for half a square, the same at any size and from any corner, and
   toward 0 as a triangle flattens.
"""
import os
import shutil
import struct
import sys
import tempfile

import numpy as np

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm
from junction_shapes import box_fin, cross, tee

rng = np.random.default_rng(11)
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# ---- a writer of its own -----------------------------------------------------
def facets_of(mesh):
    return mesh.v[mesh.t]                             # (nt, 3, 3)


def binary(facets, head=b'glint validation', normal=0.0, spare=0):
    """The bytes of a binary STL file."""
    out = [head.ljust(80, b' ')[:80], struct.pack('<I', len(facets))]
    for f in np.asarray(facets, dtype=np.float64):
        out.append(struct.pack('<12fH', normal, normal, normal,
                               *f.ravel().tolist(), spare))
    return b''.join(out)


def ascii_(facets, fmt='%.17g', name='glint', eol='\n'):
    """The text of an ASCII STL file."""
    lines = ['solid ' + name]
    for f in np.asarray(facets, dtype=np.float64):
        lines += [' facet normal 0 0 0', '  outer loop']
        lines += ['   vertex ' + ' '.join(fmt % x for x in p) for p in f]
        lines += ['  endloop', ' endfacet']
    lines.append('endsolid ' + name)
    return (eol.join(lines) + eol).encode('ascii')


work = tempfile.mkdtemp(prefix='glint_stl_')


def read(data, name='t.stl', **kw):
    path = os.path.join(work, name)
    with open(path, 'wb') as fh:
        fh.write(data)
    return tm.read_stl(path, **kw)


def refused(data, word, name='bad.stl', **kw):
    """True if the file is refused with a ValueError that names it and
    has ``word`` in it."""
    try:
        read(data, name, **kw)
    except ValueError as err:
        return name in str(err) and word in str(err)
    return False


def topology(mesh):
    """What must come back: edges by their number of triangles, the
    pieces, and the number of functions."""
    cnt = np.bincount(mesh._edges()[2], minlength=6)
    label, closed = mesh.components()
    return (cnt.tolist(), label.tolist(), closed.tolist(), tm.RWG(mesh).n,
            mesh.is_oriented())


def in_file_order(mesh):
    """Vertices numbered as the triangles first name them."""
    first = np.unique(mesh.t.ravel(), return_index=True)[1]
    return bool(np.all(np.diff(first) > 0))


try:
    # ---- 1: round trip -------------------------------------------------------
    A = 0.3
    shapes = (('a sphere', tm.icosphere(0.7, 4)),
              ('a plate', tm.plate(0.4, 0.3, 5, 4, center=(0.1, -0.2, 0.05))),
              ('a box with a fin', box_fin(A, 4)),
              ('two plates crossing', cross(A, 4)))
    for name, mesh in shapes:
        want = facets_of(mesh)
        for kind, data, exact in (
                ('ASCII', ascii_(want), want),
                ('binary', binary(want),
                 want.astype(np.float32).astype(np.float64))):
            got = read(data)
            check('%s, %s: every corner of every triangle' % (name, kind),
                  got.nt == mesh.nt and np.array_equal(facets_of(got), exact),
                  '%d triangles' % got.nt)
            check('... no vertex double, numbered as the file has them',
                  got.nv == mesh.nv and in_file_order(got)
                  and len(np.unique(got.v, axis=0)) == got.nv,
                  '%d vertices' % got.nv)
            check('... closed, pieces, junctions, functions, orientation',
                  topology(got) == topology(mesh),
                  'edges of 1/2/3/4: %d/%d/%d/%d'
                  % tuple(topology(got)[0][1:5]))

    # ---- 2: the solution -----------------------------------------------------
    LAM = 1.0
    K0 = 2 * np.pi / LAM
    WAVES = (([0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
             ([0.0, np.sin(0.7), -np.cos(0.7)],
              [0.0, np.cos(0.7), np.sin(0.7)]))

    def backscatter(mesh):
        rwg = tm.RWG(mesh)
        z = dense.assemble(rwg, K0)
        out = []
        for d, p in WAVES:
            v = exc.plane_wave(rwg, K0, d, p)[0]
            out.append(ff.monostatic(v, np.linalg.solve(z, v), K0))
        return np.array(out)

    for name, mesh in (('a sphere', tm.icosphere(0.35 * LAM, 3)),
                       ('a fin on a plate', tee(LAM, 6))):
        ref = backscatter(mesh)
        for kind, data, tol in (('ASCII', ascii_(facets_of(mesh)), 1e-11),
                                ('binary', binary(facets_of(mesh)), 1e-5)):
            got = backscatter(read(data))
            err = np.abs(got - ref).max() / np.abs(ref).max()
            check("%s, %s: the original's backscatter" % (name, kind),
                  err < tol, '%.1e (gate %.0e)' % (err, tol))

    # ---- 3: units and tolerance ---------------------------------------------
    ball = tm.icosphere(0.7, 4)
    orig = facets_of(ball)
    mm = read(binary(orig * 1e3), scale=1e-3)
    err = np.abs(facets_of(mm) - orig).max()
    check('scale: a file in millimetres, in metres', err < 1e-7,
          'off by %.1e m' % err)
    size = np.ptp(ball.v, axis=0).max()
    shaken = orig + 2e-7 * size * rng.uniform(-1, 1, orig.shape) / np.sqrt(3)
    joined = read(ascii_(shaken))
    err = np.abs(facets_of(joined) - orig).max() / size
    check('corners 2e-7 of the size apart: one surface, the original',
          joined.nv == ball.nv and topology(joined) == topology(ball)
          and err < 2.1e-7, 'vertices within %.1e of the size' % err)
    apart = read(ascii_(shaken), tol=0.0)
    check('... and with tol=0 every facet on its own',
          apart.nv == 3 * apart.nt and tm.RWG(apart).n == 0
          and np.all(apart._edges()[2] == 1))
    for unit, factor in (('millimetres', 1e3), ('kilometres', 1e-3)):
        got = read(ascii_(shaken * factor))           # and left in its unit
        check('... the tolerance is relative: the same file in %s' % unit,
              got.nv == ball.nv and topology(got) == topology(ball),
              'size %.1e' % np.ptp(got.v, axis=0).max())

    # ---- 4: facets that are not triangles of the surface -------------------
    a, b, c = orig[7]
    extra = np.array([[a, a, b],                      # two corners in one
                      [c, c, c],                      # all three in one
                      orig[20],                       # a facet again
                      orig[33][[0, 2, 1]]])           # and the other way round
    mixed = np.concatenate([orig[:50], extra, orig[50:]])
    for kind, data, exact in (('ASCII', ascii_(mixed), orig),
                              ('binary', binary(mixed),
                               orig.astype(np.float32).astype(np.float64))):
        got = read(data)
        check('%s: facets without area and facets given twice go' % kind,
              np.array_equal(facets_of(got), exact) and got.nv == ball.nv
              and topology(got) == topology(ball),
              '%d facets in the file, %d triangles' % (len(mixed), got.nt))
    near = a + 1e-8 * size * np.array([0.6, 0.0, 0.8])
    thin = np.concatenate([orig, [[a, near, b]]])
    got = read(ascii_(thin))
    check('a facet with two corners within the tolerance goes too',
          np.array_equal(facets_of(got), orig) and got.nv == ball.nv)
    got = read(ascii_(thin), tol=0.0)
    check('... and with tol=0 it stays, a sliver',
          got.nt == ball.nt + 1 and got.nv == ball.nv + 1
          and got.quality()[-1] < 1e-6 and got.quality()[:-1].min() > 0.5,
          'quality %.1e' % got.quality()[-1])

    # a corner of one triangle on the edge of the next, with a facet that
    # has no area between them, as CAD programs write it
    grid = tm.plate(1.0, 1.0, 4, 4)                  # corners on eighths
    pairs, inv, counts, fwd = grid._edges()
    eid = int(np.flatnonzero(counts == 2)[5])
    (t1, k1), (t2, k2) = np.argwhere(inv == eid)
    if not fwd[t1, k1]:
        (t1, k1), (t2, k2) = (t2, k2), (t1, k1)
    pa, pb = grid.v[pairs[eid]]                      # t1 runs it a to b
    pc, pd = grid.v[grid.t[t1, k1]], grid.v[grid.t[t2, k2]]
    others = np.delete(facets_of(grid), [t1, t2], axis=0)
    whole = facets_of(grid)[t2]

    def low_corner(mesh):
        """What the plate must be with ``t1`` and ``t2`` both cut."""
        cnt = np.bincount(mesh._edges()[2], minlength=4)
        return (mesh.nt, mesh.nv, cnt[1], cnt[2], cnt[3:].sum(),
                tm.RWG(mesh).n, mesh.is_oriented(),
                bool(np.all(mesh.normal[:, 2] > 0)))

    for label, lift, gate in (('on the line', 0.0, 0.0),
                              ('1e-8 off the line', 1e-8, 1e-15)):
        pm = 0.5 * (pa + pb) + lift * (pc - pa)
        cut = [[pa, pm, pc], [pm, pb, pc], [pm, pa, pb]]
        got = read(ascii_(np.concatenate([others, [whole], cut])))
        near = np.flatnonzero(np.abs(got.v - pm).max(axis=1) < 1e-12)
        ring = got._edges()[0]
        ring = np.unique(ring[(ring == near[0]).any(axis=1)])
        check('a corner %s between two others: one surface' % label,
              low_corner(got) == (grid.nt + 2, grid.nv + 1, 16,
                                  grid.nt * 3 // 2 - 8 + 3, 0,
                                  grid.nt * 3 // 2 - 8 + 3, True, True)
              and abs(got.area.sum() - 1.0) <= gate and len(ring) == 5,
              '%d triangles, area off by %.1e'
              % (got.nt, abs(got.area.sum() - 1.0)))
    got = read(ascii_(np.concatenate([others, [whole], cut])), tol=0.0)
    check('... and with tol=0 the low facet stays, a sliver',
          got.nt == grid.nt + 2 and got.quality().min() < 1e-6
          and np.bincount(got._edges()[2])[1] == 16)
    m1, m2 = pa + 0.25 * (pb - pa), pa + 0.75 * (pb - pa)
    row = [[pa, m1, pc], [m1, m2, pc], [m2, pb, pc],
           [m1, pa, pb], [m2, m1, pb]]
    got = read(binary(np.concatenate([others, [whole], row])))
    check('two corners on one edge, a facet without area for each',
          low_corner(got) == (grid.nt + 4, grid.nv + 2, 16,
                              grid.nt * 3 // 2 - 8 + 6, 0,
                              grid.nt * 3 // 2 - 8 + 6, True, True)
          and got.area.sum() == 1.0, '%d triangles' % got.nt)
    eid = int(np.flatnonzero(counts == 1)[3])        # at the plate's rim
    (t1, k1), = np.argwhere(inv == eid)
    pa, pb = grid.v[grid.t[t1, (k1 + 1) % 3]], grid.v[grid.t[t1, (k1 + 2) % 3]]
    pc, pm = grid.v[grid.t[t1, k1]], 0.5 * (pa + pb)
    rim = np.concatenate([np.delete(facets_of(grid), t1, axis=0),
                          [[pa, pm, pc], [pm, pb, pc], [pm, pa, pb]]])
    got = read(binary(rim))
    check('... and at a free edge the facet just goes',
          low_corner(got)[:5] == (grid.nt + 1, grid.nv + 1, 17,
                                  grid.nt * 3 // 2 - 8 + 1, 0)
          and got.area.sum() == 1.0 and got.is_oriented())

    # ---- 5: files as they come ----------------------------------------------
    b32 = orig.astype(np.float32).astype(np.float64)
    got = read(binary(orig, head=b'solid made by a program that says so'))
    check('binary with a heading that begins "solid"',
          np.array_equal(facets_of(got), b32))
    got = read(binary(orig, normal=float('nan'), spare=0x7fff))
    check('binary: normals that are not numbers, spare bytes in use',
          np.array_equal(facets_of(got), b32))
    low = tm.plate(0.4, 0.3, 5, 4)                   # in z = 0
    signed = facets_of(low).copy()
    signed[::2, :, 2] = -0.0
    got = read(binary(signed))
    check('binary: 0 and -0 are one point',
          got.nv == low.nv and topology(got) == topology(low)
          and np.array_equal(facets_of(got),
                             facets_of(low).astype(np.float32)))
    text = ascii_(orig, fmt='%+.16E', name='A Name With  Spaces', eol='\r\n')
    text = text.upper().replace(b'   VERTEX ', b'\t\tVERTEX\t  ')
    text = b'\r\n\r\n' + text.replace(b'ENDFACET\r\n', b'ENDFACET\r\n\r\n')
    got = read(b'\xef\xbb\xbf' + text.rstrip())
    check('ASCII in capitals: CR LF, tabs, blank lines, +1.0E+00',
          np.array_equal(facets_of(got), orig) and got.nv == ball.nv)
    other = facets_of(tm.plate(0.4, 0.3, 5, 4, center=(0.0, 0.0, 2.0)))
    two = ascii_(orig, name='ball') + ascii_(other, name='plate')
    got = read(two)
    label, closed = got.components()
    check('ASCII with two solids: both, as two pieces',
          np.array_equal(facets_of(got), np.concatenate([orig, other]))
          and closed.tolist() == [True, False]
          and int((label == 1).sum()) == len(other))
    got = read(ascii_(orig, fmt='%.6e'))
    err = np.abs(facets_of(got) - orig).max() / size
    check('ASCII with seven digits: one surface', got.nv == ball.nv
          and topology(got) == topology(ball) and err < 1e-6,
          'vertices within %.1e of the size' % err)

    # ---- 6: refusals ---------------------------------------------------------
    good_b, good_a = binary(orig), ascii_(orig)
    check('refused: an empty file', refused(b'', 'not an STL'))
    check('refused: a file that is not STL',
          refused(b'$MeshFormat\n2.2 0 8\n$EndMeshFormat\n' * 9, 'not an STL'))
    check('refused: a binary file cut short',
          refused(good_b[:-7], 'cut short'))
    check('refused: a binary file with bytes after its facets',
          refused(good_b + b'\0' * 50, 'padded'))
    check('refused: one cut short whose heading begins "solid"',
          refused(binary(orig, head=b'solid by name')[:-50], 'cut short'))
    four = good_a.replace(b'  endloop', b'   vertex 0 0 0\n  endloop', 1)
    check('refused: a loop of four corners',
          refused(four, 'not a triangle'))
    last = four.rindex(b'   vertex')                 # the last corner out
    four_two = four[:last] + four[four.index(b'\n', last) + 1:]
    check('refused: one loop of four and another of two',
          four_two.count(b'vertex') == good_a.count(b'vertex')
          and refused(four_two, 'not a triangle'))
    check('refused: a file that stops inside a facet',
          refused(good_a[:good_a.rindex(b'vertex') + 40], 'cut short'))
    first = b'vertex %.17g' % orig[0, 0, 0]
    check('refused: a coordinate that is not a number',
          refused(good_a.replace(first, b'vertex 0.1.2e', 1), 'not a number')
          and refused(good_a.replace(first, b'vertex', 1), ''))
    check('refused: a coordinate that is not finite',
          refused(good_a.replace(first, b'vertex nan', 1), 'not finite')
          and refused(binary(np.concatenate([orig, [[a, b, [np.inf, 0, 0]]]])),
                      'not finite'))
    check('refused: no facet with an area',
          refused(binary(extra[:2]), 'no facet with an area')
          and refused(binary(orig[:0]), 'no facets')
          and refused(b'solid none\nendsolid none\n', 'no facets'))

    # ---- 7: the shape of a triangle -----------------------------------------
    def shape(*pts):
        return tm.TriMesh(np.array(pts, dtype=float), [[0, 1, 2]]).quality()[0]

    h = np.sqrt(0.75)
    q_eq = shape((0, 0, 0), (1, 0, 0), (0.5, h, 0))
    q_sq = shape((0, 0, 0), (1, 0, 0), (0, 1, 0))
    check('quality: 1 for equilateral, 2/(1 + sqrt 2) for half a square',
          abs(q_eq - 1.0) < 1e-14 and abs(q_sq - 2 / (1 + np.sqrt(2))) < 1e-14,
          '%.12f and %.12f' % (q_eq, q_sq))
    tri = rng.normal(size=(3, 3))
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    check('... the same at any size, place and from any corner',
          abs(shape(*tri) - shape(*(3e-4 * tri[[2, 0, 1]] @ rot + 7.0)))
          < 1e-9 * shape(*tri))
    flat = [shape((0, 0, 0), (1, 0, 0), (0.5, e, 0)) for e in (1e-2, 1e-4)]
    check('... and toward 0 as a triangle flattens',
          flat[0] < 0.01 and abs(flat[1] / flat[0] - 1e-4) < 2e-6,
          '%.1e and %.1e' % tuple(flat))
    ball_q = tm.icosphere(0.7, 4).quality()
    check('... on a mesh: one value a triangle, none over 1',
          ball_q.shape == (320,) and ball_q.max() <= 1.0 + 1e-14
          and ball_q.min() > 0.7, '%.2f to %.2f' % (ball_q.min(), ball_q.max()))
finally:
    shutil.rmtree(work, ignore_errors=True)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
