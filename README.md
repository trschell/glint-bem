# glint

A surface integral-equation solver for very large scattering problems on
objects that still have features smaller than a wavelength: method of
moments on triangle meshes (RWG basis functions) with a multilevel fast
multipole (MLFMM) far field. Where everything is larger than a
wavelength an asymptotic method is the better tool; glint is for what is
left. The working example is radar backscatter at X band from half a
cylinder, a curved piece of sheet metal as tall as it is wide; a long
thin pole is the second test case.

**Status (2026-12-14):** the plan's nineteen prototypes are built and
measured. The dense oracle passes its gates and has solved the working
example up to eight wavelengths across (30 000 unknowns). The multilevel
operator (`src/mlfmm.py`) reproduces the oracle's matrix-vector product
and the oracle's solution, and has been measured to 482 000 unknowns at
5 kB and a few microseconds for each. A preconditioner built from its
near matrix (`src/precond.py`) divides the iteration count on the
working example by 6 to 8 and makes it independent of the mesh density;
the count still grows with the size of the body. It is the default
(`Operator.solve`). With narrow slots and a gap 0.02 wavelengths wide
cut in the working example, on meshes graded down to them, the fast
solver matches the oracle as it does without them, and has been run to
sixteen wavelengths across (156 000 unknowns); the fine mesh costs
memory, about what ten square wavelengths of plain surface take for
each slot or wavelength of gap. The fast operator takes CFIE rows as
well as EFIE ones, piece by piece, which is what a closed body needs at
size: a sphere 32 wavelengths across (1.1 million unknowns, 10.6 GB)
sets up in 57 minutes and solves in 28 iterations at a CFIE weight of
0.5, with its backscatter 0.04 dB from the Mie series, where the EFIE
does not converge in 300 iterations at half that size. The default
weight is 0.8, which takes about twice the iterations and is several
times more accurate. Setup and solve have since been compiled: with
the Fortran kernels on six cores the same sphere's near matrix takes
103 s (435 s streamed through a GPU without them), and at the default
weight it solves in 70 iterations and 50 s, to 0.015 dB of Mie, where
the NumPy matvec took 19 minutes. From mesh to current that is under
three minutes and 9.8 GB, most of the time now the near matrix. At
scale: the working example at 64 wavelengths (1.9 million unknowns) is
set up in under three minutes and solved in 171 iterations and about
four minutes for each wave, its backscatter on physical optics to 0.00 dB,
and a sphere of 2.5 million unknowns in 83 iterations, 2.1e-3 from Mie;
what limits the next size is memory and, on open bodies, the growing
iteration count. The solve restarts GMRES every 50 iterations, so its
memory no longer grows with the count. The largest boxes of the far
field are resampled with an FFT of the kernels' own, which is what a
long thin body needs: a pole 160 wavelengths long (48 000 unknowns)
solves in 29 s where it took 169. The other boxes are resampled without
one, with the rings of the grid taken in mirrored pairs and the two
matrix products of a step done in blocks that stay in the processor's
registers; the passes up and down the tree take under two thirds of
what they did before the two. Where there is a CUDA device the tree of
the far field (the steps up, across and down, between the two steps at
the leaves) runs on it: the far part of a product with 2.5 million
unknowns takes 0.40 s where the kernels alone take 0.96, and the
working example at 64 wavelengths solves in 162 s where it took 241.
A mesh in which three or more surfaces meet along an edge is taken (a
fin standing on a plate, plates that cross, a wall inside a box): such
an edge carries one function fewer than it has triangles, a body stays
closed under what is fastened to it and can keep the CFIE, and a box 8
wavelengths on a side with a fin on its lid (118 000 unknowns) solves in
35 iterations where the EFIE takes 319. The detail tried so far is
slots and gaps cut out of a sheet, one groove in a cube, fins and
ribs at a tenth of a wavelength, and, with the dense solver, the walls
of a patch antenna's cavity standing on its ground plane, meshed down to
a two-hundredth of a wavelength along their foot. The plan and the measured
results are in
[docs/prototype_plan.md](docs/prototype_plan.md).

glint is a sibling of SuperPEEC (`sppeec`), the voxel PEEC extractor.
The two share very little numerically; what is and is not carried over,
and why, is recorded in
[docs/sppeec_carryover.md](docs/sppeec_carryover.md).

## The dense oracle

A direct-solve MoM code for perfect conductors: EFIE, MFIE and CFIE on
RWG functions, plane-wave and delta-gap excitation, far field and radar
cross-section, with a Mie-series reference for the sphere. It is the
yardstick every later fast operator is measured against, so its
integration is accurate first and cheap second. It reaches about 30 000
unknowns on a 64 GB machine.

It needs Python 3.12+ with NumPy and SciPy, and runs on those alone.
Two things are optional: the compiled kernels, which `make` builds with
gfortran and which make the fast operator's setup and its solve much
faster, and CuPy with a CUDA device, which can do part of the setup.

```python
import numpy as np, scipy.linalg as sla
import sys; sys.path.insert(0, 'src')
import surfmesh, dense, excitation, farfield, formulation, mie

k = 2 * np.pi                                  # wavelength 1 m
rwg = surfmesh.RWG(surfmesh.icosphere(radius=0.5, nu=6))
choice = formulation.Formulation(rwg, k, cfie=[0])   # CFIE on piece 0
print(choice)                                  # the table of pieces
z = dense.assemble(rwg, k, formulation=choice)
v_e, v_m = excitation.plane_wave(rwg, k, direction=[0, 0, 1],
                                 polarization=[1, 0, 0])
current = sla.solve(z, dense.combine(v_e, v_m, choice.weight))

theta = np.radians(np.arange(0, 181))
rhat, theta_hat, phi_hat = farfield.directions(theta, 0.0)
f = farfield.far_field(rwg, current, k, rhat)
sigma = farfield.rcs(np.einsum('dk,dk->d', f, theta_hat))   # E-plane, m^2
sigma_mie, _ = mie.rcs(k, 0.5, theta, 0.0)
```

The EFIE is the default on every piece of a mesh. The CFIE is asked for
piece by piece and only a closed piece can have it; asking for it on an
open one is an error, and on a thin or slender closed one a warning. Its
weight on the EFIE is 0.8 unless another is given (`alpha=`).

Surfaces may meet along a line. `surfmesh.weld` joins meshes whose
vertices coincide where they meet, and a conforming mesh from Gmsh is
taken as it comes; `orient()` then makes every closed part outward. A
fin on a body is a piece of its own, open, and the body under it stays
closed:

```python
skin = surfmesh.box(1.0, 1.0, 1.0, 10)
fin = surfmesh.placed(surfmesh.plate(1.0, 0.5, 10, 5),       # stood upright
                      origin=(0, 0, 0.75), x=(1, 0, 0), y=(0, 0, 1))
rwg = surfmesh.RWG(surfmesh.weld([skin, fin]).orient())
choice = formulation.Formulation(rwg, k, cfie='closed')   # the box; the fin stays on the EFIE
```

A mesh can be read from a file as well (`surfmesh.read_msh`, a Gmsh
`.msh` file). An STL file is read as geometry: its facets, each written
with corners of its own, are joined into one surface
(`surfmesh.read_stl`, binary or ASCII), and `remesh.remesh` then makes a
mesh of a set edge length on that surface:

```python
import remesh
part = surfmesh.read_stl('part.stl', scale=1e-3)             # a file in millimetres
mesh = remesh.remesh(part, h=0.1 * wavelength).orient()
print(mesh.nt, mesh.components()[1], mesh.edge_lengths().max(), mesh.quality().min())
```

An STL file names no unit, hence `scale`. What a CAD program writes is a
tessellation made to be looked at or printed, with triangles as large as
the part is flat and as thin as it takes; `remesh` puts triangles near
equilateral, with edges near `h` and none over 4/3 `h`, on the same
surface, every vertex on it. Edges of the part sharper than `angle` (40
degrees unless told otherwise), free edges and junctions are kept as
chains of mesh edges, and corners as vertices: a box keeps its edges, a
plate its outline, a fin its foot. It is one length for the whole
surface, so where two sharp edges run closer together than `h` (the rim
of a thin plate, a narrow chamfer) the triangles between them are as
narrow as the gap; `mesh.quality()` (1 for equilateral) shows them. And
where a rounded part folds more sharply than triangles of size `h` can
follow, a vertex may be left a little off the surface rather than spoil
a triangle, with a warning that says how many and how far. It needs
nothing but NumPy and SciPy, and takes 50 to 500 microseconds a
triangle: four minutes for a million.

A mesh or a solution is written for ParaView with `export`:

```python
import export
export.write_mesh('part', mesh)                  # part.vtp: shape, piece, free edges
export.write_current('sphere', rwg, current, k)  # sphere.vtp: J, its divergence, the charge
export.write_cycle('sphere_cycle', rwg, current, k)   # sphere_cycle.pvd: the current through a cycle, to play
```

The files are VTK's XML PolyData, written by glint itself. A mesh keeps
its shared vertices, so that ParaView's Feature Edges filter draws the
free edges and the junctions, and each triangle carries its shape, its
piece and how many of its edges are free. A current is written with
three points to a triangle and the current at each: linear in each
triangle and broken along the edges, which is the current as the RWG
basis has it and not a smoothed picture of it. Complex quantities are
three arrays (`J_re`, `J_im`, `J_abs`); several solutions on one mesh
are given by name (`{'H': ..., 'V': ...}`). `export.write_pattern`
draws a quantity over directions as a surface round a point.

For a mesh too large for the full matrix, the multilevel operator takes
its place:

```python
import mlfmm
op = mlfmm.Operator(rwg, k, single=True, formulation=choice)
current, iterations, residuals = op.solve(
    dense.combine(v_e, v_m, choice.weight), tol=1e-4)
```

Without `formulation` the operator is the EFIE's and the right-hand side
is `v_e`. The boxes are a quarter of a wavelength across. The near
matrix is integrated with cheaper rules than the oracle's
(`mlfmm.NEAR_RULES`, 2e-5 from them); `rules=dense.Rules()` asks for the
oracle's own.

Setting up the near matrix is the costly step, and there are three ways
to do it, which give the same matrix to the last digits (the kernels
also make the leaf patterns and build the preconditioner):

* **NumPy**, always there, and the reference for the other two.
* **The compiled kernels** (`make`, which needs gfortran and builds
  `src/libglint_kernels.so`): Fortran with OpenMP on every core, about
  ten times faster than NumPy. Used whenever they are built;
  `GLINT_KERNELS=0` turns them off and `OMP_NUM_THREADS` sets their
  threads. After a change to the Fortran, run `make` again.
* **A CUDA device** through CuPy: the integrals are streamed through it
  in batches, so its memory limits the size of a batch and not of the
  problem. Used when the kernels are not built, or when asked for
  (`GLINT_GPU=1`), in which case the kernels do what the device does
  not. `GLINT_GPU=0` keeps it out and `GLINT_GPU_MEM` (megabytes) caps
  what is taken of its memory.

`Operator(..., compiled=, device=, megabytes=)` says the same for one
operator. `solve` is GMRES with a preconditioner built from the
operator's near matrix (`precond.near_inverse`); `preconditioner=None`
turns it off. Every product with the operator and with the
preconditioner goes through the kernels too where they are built, on
every core, and through NumPy on one core where they are not. The
kernels' threads want the cores to themselves, so `solve` keeps
NumPy's BLAS on one thread while it iterates; a loop of your own that
applies the operator should do the same (`threads.blas(1)`), or it can
run many times slower.

| Module | What it holds |
|---|---|
| `src/surfmesh.py` | meshes, generators (sphere, plate, box, cylinder, open cylindrical sheet, a plate with narrow slots meshed by Gmsh), bending a flat mesh round a cylinder, welding meshes into one surface, Gmsh and STL import, the shape of each triangle, what is closed and which way is out, the RWG basis with its functions on junction edges |
| `src/export.py` | meshes, currents (also through a cycle) and patterns as files for ParaView |
| `src/remesh.py` | a mesh of a set edge length on a surface given by triangles (an STL file's), with its sharp edges, corners, free edges and junctions kept |
| `src/quadrature.py` | triangle rules, including the corner-graded rules for touching triangles |
| `src/potint.py` | closed-form potential integrals over a triangle |
| `src/dense.py` | the EFIE, MFIE and CFIE matrices, and single rows of them for checking a fast operator |
| `src/formulation.py` | which equation tests which piece of a mesh: the EFIE by default, the CFIE on the closed pieces it is asked for, an error on an open one, the EFIE for the functions that join a piece to another at a junction, and the table of pieces |
| `src/excitation.py` | plane waves and delta-gap ports, a port at a junction among them |
| `src/farfield.py` | far field and radar cross-section |
| `src/mie.py` | Mie series for a conducting sphere |
| `src/cyl2d.py` | exact series for an infinite conducting cylinder |
| `src/planewave.py` | plane-wave translation of the kernel, RWG radiation and receiving patterns (EFIE and CFIE), resampling and shifting of patterns between levels |
| `src/mlfmm.py` | the multilevel operator: the box tree, the sparse near matrix, the matvec of the EFIE or of a formulation with CFIE rows, and `solve` |
| `src/krylov.py` | GMRES for an operator given as a matvec, full or restarted, with a right preconditioner, fixed or flexible; holds the BLAS to the threads the operator asks for |
| `src/precond.py` | preconditioners built from the near matrix: a sparse approximate inverse on its pattern (the default), a thinned one for fine meshes, the block diagonal, an inner solve |
| `src/threads.py` | one BLAS thread for the sections that make many small BLAS calls, and for the solve while the kernels' own threads apply the operator |
| `src/backend.py` | where the heavy array work runs: NumPy on the host or CuPy on a CUDA device, and the memory budget work is streamed through |
| `src/kernels.f90`, `src/kernels.py` | the compiled kernels of the near matrix (Fortran, OpenMP) and the loader of all the kernels; a second implementation of the pair integrals, held to the NumPy one |
| `src/setup.f90`, `src/setup.inc` | the compiled kernels of the rest of the setup, in single and in double precision: the leaf patterns and the near inverse (whose factorisations are SciPy's LAPACK, called by pointer) |
| `src/devtree.py` | the tree of the far pass on a CUDA device (CuPy): the steps up, across and down between the two leaf steps, a third implementation held to the NumPy one, taking as many levels as the device's memory holds |
| `src/matvec.f90`, `src/matvec.inc` | the compiled kernels of the matvec, in single and in double precision: the steps of the far pass (the largest boxes resampled with an FFT written there, the others without one) and the sparse products, a second implementation held to the NumPy one in `mlfmm.py` |

Conventions: SI units, time dependence `exp(+jωt)`, outward normals on
closed surfaces, and an RWG coefficient that is the current density
crossing its edge. Each module's docstring states its own.

## Validation

    bash validation/run_baseline.sh

runs every `validation/validate_*.py`; each prints PASS, FAIL or SKIP,
and a skip is counted separately, never as a pass. The validators gate
on closed forms, exact identities and brute-force integration rather
than on stored outputs. Two of them (`validate_msh_import.py` and
`validate_detail.py`) mesh with the `gmsh` program and skip without it;
`validate_export_vtk.py` needs the `vtk` package for Python and
`validate_export_paraview.py` ParaView's `pvpython`;
`validate_kernels.py`, `validate_setup.py`, `validate_matvec.py` and
`validate_junction_kernels.py` need the kernels built,
`validate_device.py` CuPy and a CUDA device, and `validate_devtree.py`
both. The script takes the Python to use as its
argument. With the kernels built every operator in the suite is set up
and applied by them, with the tree of its far pass on the device where
there is one; `GLINT_GPU=0` in front of the script gives the kernels'
baseline alone, `GLINT_KERNELS=0` the device's without them, and
`GLINT_KERNELS=0 GLINT_GPU=0` NumPy's.
The plan cites the scripts behind its measurements as `studies/...`;
they are not part of this repository. `examples/` holds real structures
run through the solver, each with its own README; the first is a
cavity-backed patch antenna with two feeds, its walls sheets that stand
on the ground plane.

## License

MIT; see [LICENSE](LICENSE). Every source file carries an
`SPDX-License-Identifier` line.
