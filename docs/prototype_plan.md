# Prototype plan (2026-12-10)

## Scope

* Surface method of moments on arbitrary triangle meshes, RWG basis
  functions, Galerkin testing.
* Full-wave (Helmholtz kernel) with an MLFMM far field.
* Purpose: an open-source solver for very large scattering problems on
  objects that still have features smaller than a wavelength. Where
  everything is larger than a wavelength an asymptotic method (PO, UTD)
  is the right tool, and where everything is smaller SuperPEEC is; glint
  sits between them and may later work alongside both.
* Working example (ruled 2026-12-10, replacing the pole): radar
  backscatter at X band from half a cylinder, a tube cut from end to end
  with no caps, as tall as it is wide: a curved piece of sheet metal,
  large in two dimensions and open. Plane-wave source first, a phased
  array later. The first working example, a long thin pole, showed the
  MLFMM at its least necessary (the rank of a far block along it does
  not grow) and stays as the thin-body test case. A reflector dish was
  the alternative considered; it would test the same things with a point
  focus in place of a line.
* The solver is to serve a wide variety of geometries. Nothing is built
  that accelerates one class of shape only (ruled 2026-12-10, on the
  body-of-revolution proposal below).
* First version is PEC. A Leontovich surface-impedance term can follow;
  no conductor-interior model is planned.
* A second solver in the same package, for printed boards (ruled
  2026-12-15): metal in a stack of dielectric layers that runs on
  sideways without end, with the stack in the kernel and the unknowns
  on the metal only; currents flat on the layers, and vertical in the
  vias ("2.5D", the kind Momentum and Sonnet are). It is an exception
  to the rule above and was taken as one. It shares the meshes, the
  basis functions with their junctions, the integration, the ports and
  the solvers; it does not use the MLFMM, whose expansion is for the
  free-space kernel and whose boxes are a quarter wavelength, where a
  board is a wavelength or less across. Its steps are listed under
  prototype 21.

## Scaling approach (ruled 2026-12-10)

The far field is an MLFMM. The largest targets are very large, and
every method that compresses from matrix entries pays for electrical
size: the rank of a far block grows with its size in wavelengths
(`studies/block_rank.py`: 7 to 132 on a dish between 1 and 32
wavelengths, against a constant 5 for the static kernel), so an
H-matrix's storage grows as N^1.3 to N^1.5 where the MLFMM's grows as
N log N.

Alternatives looked at and where they stand:

* **Plain H-matrix (ACA).** A real option to about a million unknowns on
  one smooth open surface, and it brings a direct solver. Not the
  backbone; may return as a preconditioner.
* **Butterfly direct solvers.** N log^2 N storage, N^1.5 log N to factor;
  published for closed-body CFIE to 14 million unknowns. A library
  (ButterflyPACK) exists. The answer to many excitations, if needed.
* **IFGF, non-uniform grid, directional FMM.** N log N rivals with no
  translation operators. Young for Maxwell; no comparison with the
  MLFMM found.
* **FFT-based (AIM, pFFT).** N^1.5 on a general surface.
* **An FFT over the lattice of boxes** (added 2026-12-13; SuperPEEC's
  top level, and FMM-FFT in the literature, N^(4/3) on a surface). At
  each level the boxes are equal cubes on a regular lattice, so the
  step across is a convolution over it for each direction sample.
  glint already uses that: a translator depends only on the offset, at
  most 316 are kept for a level, and each is applied as a pointwise
  product. A transform over the lattice does not pay on a surface: the
  lattice is 0.7 % full at the leaf level and 38 % at the top
  (`studies/scale.py lattice`, the half cylinder at 64 wavelengths) and
  a box translates from 16 to 37 others, not from all of them. In the
  literature its use is on distributed-memory machines, where the top
  of a tree is hard to share out.
* **Higher-order bases on curved patches.** Roughly ten times fewer
  unknowns on smooth surfaces, and they combine with the MLFMM. Changes
  the basis layer and the leaf grouping; revisit after prototype 3.
* **Phase-extracted bases.** Up to a hundred times fewer unknowns on
  smooth convex bodies; they need ordinary bases near edges. Research.
* **Physical-optics hybrid.** How the very largest reflectors are done
  in practice, at the cost of full-wave accuracy on the reflector. Keep
  a seam: part of the current may be prescribed, not solved for.
* **Body of revolution.** A symmetric dish with an on-axis feed reduces
  to one-dimensional unknowns per azimuthal mode.

*Ruled (2026-12-10): no body-of-revolution solver.* It was proposed as
a large-scale reference (a pole is a body of revolution, and one-
dimensional unknowns per azimuthal mode would reach poles far longer
than the dense oracle's 1.2 m). It is a trick for one class of geometry,
and this solver is for a wide variety; it can be added later if it turns
out to matter. Beyond the oracle's reach the fast operator is checked
without a second solver: against sampled rows of the exact matrix
(`dense.rows`), by its symmetry, and by the EFIE's power balance.

## The prototypes

Each one ends in a measured gate, and nothing is built on a result that
has not passed its gate. They are ordered by dependency.

### 1. Dense RWG oracle

A small direct-solve MoM code: mesh import, RWG assembly, singular
integration, EFIE, MFIE and CFIE, plane-wave and delta-gap excitation,
far-field readout.

* **Gate:** PEC sphere against the Mie series; reciprocity; convergence
  under mesh refinement.
* **Decides:** the quadrature rules, and whether the RWG-tested MFIE is
  accurate enough on sharp-edged bodies. That second point is
  architectural: if it is not, dual-mesh testing functions are needed,
  and those are expensive to retrofit.
* **Afterwards:** it stays as the permanent oracle for everything
  below. It reaches about 20-30k unknowns, roughly a 5-wavelength
  sphere at a tenth-wavelength mesh.

#### Result (2026-12-10): built, gates passed

The oracle is `src/` as it stands: `surfmesh`, `quadrature`, `potint`,
`dense`, `excitation`, `farfield`, `mie`. NumPy and SciPy only, nothing
compiled. Nine validators, all passing (`bash validation/run_baseline.sh`).

**Gates**

| Gate | Result | Where |
|---|---|---|
| Sphere against Mie, ka = pi, 1080 unknowns, rms RCS error | EFIE 4.7e-3, CFIE 1.3e-2, MFIE 3.8e-2 | `validate_sphere.py` |
| Convergence under refinement, 270 to 12 000 unknowns | second order: EFIE 2.11, CFIE 2.04, MFIE 2.01 | `studies/sphere_convergence.py` |
| Reciprocity of scattering, box and bent plate | EFIE 9e-10; CFIE and MFIE 1e-2 (not symmetric formulations) | `validate_reciprocity.py` |
| Scattered power = extinction, sphere | EFIE 1.5e-8 | `validate_sphere.py` |
| Port power = radiated power, strip dipole and a two-port | 3e-11 | `validate_port.py` |
| Resonant strip dipole | 71.6 - 1.9j ohm at 0.47 wavelengths | `validate_port.py` |
| Interior resonance at ka = 2.74 | EFIE and MFIE condition numbers rise 46x and 70x, CFIE 1.05x | `validate_sphere.py` |
| Matrix blocks against brute-force double integrals | EFIE 1e-13, MFIE 1e-12 | `validate_dense.py` |
| Largest run: 30 720 unknowns, a sphere 5.3 wavelengths across, CFIE | rms RCS error 8.2e-3 against Mie | `studies/sphere_convergence.py --big` |

**How the integration is done.** Far pairs get a product rule. Near
pairs get the odd powers of R taken out of both kernels in closed form
(three terms each), and an outer rule chosen by how the triangles touch.
The first outer rules tried, graded toward a shared edge only, stalled
near 1e-5 on the self term: a potential behaves like `rho log rho` at a
shared VERTEX as well as like `d log d` at a shared edge. Collapsing the
rule about the singular vertex and grading it both along rays and in
angle fixed that. At ten points per direction the self term is good to
4e-9 on well-shaped triangles and 7e-8 on a 1:6 sliver, a shared edge to
2e-9 (2e-7 for a 30-degree knife edge), a shared vertex to 7e-10.

**Decision 1: quadrature rules** (`studies/quadrature_rules.py`)

Quadrature does not limit accuracy at lambda/10. The reference set
(degree 5 far, degree 8 near and inner, 10-point corner rules, near
factor 2) is converged to 4e-7 in the matrix. The crudest set tried moves
the RCS by 1e-4, fifty times less than the discretisation error. What a
production near field needs:

* far rule: three points leave 1.3e-4 in the matrix, six points 8e-7.
  This is the rule the radiation patterns will be sampled with, so it is
  a model choice, separate from the multipole error budget.
* corner rule for touching pairs: at least 6 points per direction (4
  costs 3.5e-3 in the matrix).
* near zone: triangles whose bounding balls are within half a radius sum
  (near factor 1.5) is enough.

**Decision 2: is the RWG-tested MFIE accurate enough?**
(`studies/cube_mfie.py`)

| Edge lambda/10 | EFIE | CFIE, alpha 0.5 | MFIE |
|---|---|---|---|
| Sphere, rms RCS error against Mie | 4.7e-3 | 1.3e-2 | 3.8e-2 |
| Cube, against the EFIE at lambda/20, face-on | 7.2e-3 | 2.4e-2 | 9.8e-2 |
| Cube, diagonal illumination | 6.9e-3 | 2.6e-2 | 6.4e-2 |

The MFIE alone is 8 to 14 times less accurate than the EFIE, and sharp
edges make it somewhat worse but not categorically so. The CFIE at
alpha = 0.5 is about 3 times less accurate on both bodies: 2.5 % rms in
the RCS at lambda/10, roughly 0.1 dB. Its error falls as alpha rises
while its condition number climbs (alpha 0.5: 2.4e-2 at condition 6.7;
alpha 0.8: 1.0e-2 at 19.8; EFIE: 7e-3 at 38.6, on 1800 unknowns).
alpha = 0.2 is the worst of both.

*Rulings (2026-12-10).* The CFIE was first tabled, because much of what
this code is for is not a closed surface. The working example reopened
it (a pole is closed), and it is now back **for closed bodies**: the
EFIE stays the formulation the fast solver is built and tuned around,
and the CFIE is carried for the closed bodies that need it.

For compact closed bodies the recommendation is plain RWG testing with
the CFIE at alpha >= 0.5, and no dual-mesh testing functions. The
deficit is a constant factor of three, it converges at second order,
and it can be traded against iterations through alpha.

**Which piece of a mesh gets which equation**
(`studies/formulation_choice.py`, `validation/validate_formulation.py`)

The MFIE half is valid only on a surface that bounds a volume. Forced
onto an open plate, the CFIE is 10 to 30 dB wrong away from the normal
and its answer depends on the winding of the triangles, yet its matrix
is better conditioned than the EFIE's (5.9 against 32) and GMRES
converges three times faster. Nothing in the solve gives it away; only
the mesh can tell, so the mesh decides:

* `TriMesh.components()` splits a mesh into connected pieces and marks
  the closed ones (every edge shared by exactly two triangles).
* Each function is tested by the piece it lies on, with one weight per
  row: CFIE rows on the closed pieces that asked for it, EFIE rows on
  the rest, every row seeing every current. On a box over a plate the
  CFIE on the box agrees with the EFIE to 1.7e-2 rms in the RCS at 650
  unknowns and 5.1e-3 at 2632; on a sphere over a plate the EFIE's
  condition number peaks at the sphere's cavity resonance (34 to 484)
  and with the CFIE on the sphere it does not (10.6 to 9.3).
* Asking for the CFIE on an open piece is an error, not a warning. So
  is a closed piece with inward normals.
* The test is topological: a seam that was never welded makes a body
  open. That fails safe, to the EFIE, and a front end should say so.
* In the MLFMM the CFIE needs nothing new between the leaves: a CFIE row
  is the EFIE formula with a combined receiving pattern
  (`planewave.cfie_receive`), checked against the oracle to 2.8e-8.

**Closed is necessary, not sufficient**

The CFIE damps the wave that travels along a thin pole. The pole's
travelling-wave lobe, CFIE against EFIE, 10 mm pole at lambda/10:

| Length | 0.15 m | 0.30 m | 0.60 m | 1.20 m |
|---|---|---|---|---|
| CFIE, alpha 0.5 | -0.73 dB | -1.67 dB | -3.39 dB | -5.99 dB |
| CFIE, alpha 0.8 | -0.34 dB | -0.74 dB | -1.46 dB | not run |

* That is 0.15 to 0.17 dB for every wavelength of pole, so about 30 dB
  on a 200-wavelength pole: the lobe would be gone.
* The EFIE is the reference: its lobe moves by 0.03 to 0.07 dB between
  lambda/10 and lambda/15, and it conserves energy in the discrete
  problem where the CFIE does not.
* The current shows it directly: along the 0.60 m pole the CFIE's
  axial current falls from 1.0 dB to 2.0 dB below the EFIE's in the
  direction of travel.
* The loss is close to second order in the mesh (0.73, 0.32, 0.20 dB at
  lambda/10, /15, /20 on the 0.15 m pole) and a little under half as
  large at alpha 0.8, which costs 1.5 to 1.9 times the iterations.
  Neither rescues a long pole.
* On a 30 mm pole of 10 wavelengths the loss is 0.44 dB against 1.67 dB:
  thin bodies are where it bites. A thin closed plate is the other bad
  shape, 0.6 to 0.9 dB off the normal at lambda/10.
* The broadside flash is untouched (0.04 to 0.07 dB), which is all the
  first comparison on the pole looked at. That comparison was wrong to
  call the CFIE cheap there.

So the pole is solved with the EFIE. It is unique on the thin pole,
whose interior is below cut-off (a circular cross-section under 0.586
wavelengths across), and prototype 4 is still the answer to its
iteration count.

*Ruled (2026-12-10): the rule for a closed piece.* "Closed, therefore
CFIE" is right about validity and wrong for a thin pole, so the choice
is not automatic:

* The EFIE everywhere by default, closed pieces included.
* The CFIE is asked for piece by piece. Asking for it on an open piece
  is an error that names the piece and the way out.
* Asking for it on a closed piece that is thin (under a quarter
  wavelength thick) or slender (five times longer than thick, with half
  a decibel or more to lose) draws a warning with the loss to expect:
  0.8 dB for the 0.15 m pole (0.73 measured), 6.7 dB for 1.2 m (5.99).
* A closed piece left on the EFIE that is thick enough for its interior
  to resonate (0.45 wavelengths; the first resonance is at 0.47 for a
  cube, 0.58 for a sphere, 0.59 for a long rod) draws advice to switch.
* A table of pieces: open or closed, size in wavelengths, equation, why.

It is `src/formulation.py` (`Formulation(rwg, k, cfie=...)`, taken by
`dense.assemble`), gated by `validation/validate_formulation.py`. The
old `formulation='auto'` is gone. Two things about how it is built:

* "Thick" is four times a piece's volume over its area: the diameter of
  a rod, twice the thickness of a slab, two thirds of a sphere's
  diameter. It does not change when a thin body is bent (a 10 mm rod
  bent into a quarter circle keeps 0.317 wavelengths, while the middle
  side of its bounding box grows from 0.33 to 2.2), which removes the
  silent failure the rejected automatic rule had. It does not see the
  cavity modes of a flat closed body; a thin closed plate gets no advice
  and is better meshed as an open sheet.
* The table is `print(choice)`. The studies print it; there is no front
  end yet to print it on every run. The warning is raised whenever a
  `Formulation` is made, printed or not.

The rejected alternative was fully automatic: the EFIE on a closed piece
that is thin, the CFIE on one that is fat. Its failure was silent.

Two things stay open. One piece may be fat in one place and thin in
another (a fuselage with a whip), which wants the weight set by region
and not by piece; the solvers take one weight per testing function, so
that can be added. And if the CFIE is ever needed on something long,
dual-mesh testing functions are the known cure for the MFIE's
inaccuracy; whether they cure this damping has not been tested.

**Things worth carrying forward**

* The Galerkin EFIE conserves energy to the accuracy of its quadrature
  (1e-8 here) at any mesh. Power balance is therefore a free check on any
  later EFIE solve, fast operator included, with no reference solution.
* The CFIE is neither energy-conserving nor reciprocal at the discrete
  level: its power balance is off by 1.3 % on the 1080-unknown sphere and
  its reciprocity by 1 % on a 474-unknown box. Those are discretisation
  defects, and useful as error indicators.
* Build time for both matrices on 8 threads: 3.3 s at 1080 unknowns,
  28 s at 4320, 176 s at 12 000. The near pass is linear in the triangle
  count, the far pass quadratic.
* The reach is as planned. The 30 720-unknown run took about 19 minutes
  to build and 4 to factor, with a 14.1 GB matrix. Its peak was 28.7 GB
  because SciPy's LU copied the matrix into column order first;
  `dense.factor` now factors the transpose in place (measured at 12 000
  unknowns: 2.39 GB peak against 4.40). The large run was not repeated
  with it.

**Not in the oracle:** dielectrics, junctions (edges with three
triangles; built since, prototype 16), wires, any port model other than
a delta gap, and binary Gmsh files.

#### The first working example in the oracle: the pole (2026-12-10)

A capped cylinder 10 mm across at 10 GHz (`studies/pole.py`,
`validation/validate_pole.py`; mesh generator `surfmesh.cylinder`,
reference `src/cyl2d.py`).

| Length | Unknowns | Build | GMRES, EFIE | GMRES, CFIE | Broadside, E along the pole | From the infinite cylinder |
|---|---|---|---|---|---|---|
| 0.15 m, 5 lambda | 1 560 | 6 s | 83 / 118 | 30 / 38 | -15.51 dBsm | -0.11 dB |
| 0.30 m | 3 060 | 17 s | 116 / 169 | 38 / 52 | -9.45 dBsm | -0.07 dB |
| 0.60 m | 6 060 | 53 s | 168 / 244 | 51 / 74 | -3.42 dBsm | -0.05 dB |
| 1.20 m, 40 lambda | 12 060 | 247 s | 238 / 344 | 72 / 103 | +2.61 dBsm | -0.04 dB |

Iterations are for unpreconditioned GMRES to 1e-4, a wave arriving
broadside / 30 degrees off the axis.

* The 1.2 m pole from end-on to broadside: a flash of +2.61 dBsm 0.60
  degrees wide, a travelling-wave lobe of -19.7 dBsm 7.45 degrees off the
  axis, about -37 dBsm elsewhere. The sweep is 3 600 right-hand sides,
  which one factorisation serves and an iterative solver would not.
* The mesh is good to about 1 % in the RCS (lambda/10 against lambda/16).
* Iterations grow as the square root of the length for both
  formulations. That is the number prototype 4 has to beat.
* The CFIE columns are for comparison only. The CFIE needs 3.3 times
  fewer iterations and matches the broadside flash to 0.04 dB, but it
  damps the travelling wave: its lobe is 5.99 dB low on the 1.2 m pole
  and falls further with every wavelength (Decision 2). The pole is
  solved with the EFIE.
* Along a thin pole the rank of a far block is 2 to 8 and does not grow
  with length (`studies/block_rank.py --pole`). A pole tests the solver
  well and shows the MLFMM at its least necessary; the second working
  example should be large in two dimensions.

#### The working example in the oracle: half a cylinder (2026-12-10)

A tube cut in half from end to end, no caps, as tall as it is wide, at
10 GHz and lambda/10 (`studies/half_cylinder.py`,
`validation/validate_half_cylinder.py`; mesh generator
`surfmesh.cylinder_arc`). It is one open piece, so the EFIE. "Bulge" is
the radar looking at the convex side, "hollow" into the concave one; V is
E along the axis, H across it; "PO" is the specular flash of physical
optics, k a h^2, which is the same for both sides.

| Across | Unknowns | Build | GMRES, bulge V / H | hollow V / H | Bulge V | from PO | Hollow V | from PO |
|---|---|---|---|---|---|---|---|---|
| 1 lambda | 454 | 1 s | 43 / 44 | 43 / 44 | -23.69 dBsm | +1.81 dB | -26.25 dBsm | -0.75 dB |
| 2 | 1 809 | 4 s | 127 / 128 | 129 / 136 | -16.63 | -0.17 | -10.69 | +5.77 |
| 4 | 7 457 | 35 s | 214 / 213 | 221 / 222 | -7.27 | +0.16 | -1.21 | +6.22 |
| 8 (240 mm) | 30 034 | 488 s | 290 / 294 | 314 / 324 | +1.61 | +0.01 | -2.36 | -3.96 |

Iterations are for unpreconditioned GMRES to 1e-4.

* The bulge is physical optics, to 0.01 dB at eight wavelengths with E
  along the axis (0.76 dB low with E across it, where the edges matter
  more).
* The hollow is not. One bounce would give the same k a h^2; the return
  is 6 dB above it at two and four wavelengths and 4 dB below it at
  eight, as the two, three and more bounces round the inside add to the
  specular one or cancel it. That is what makes this a full-wave problem.
* Nothing on the sheet but its edges is smaller than a wavelength. It
  tests the solver's scaling in two dimensions and the EFIE on an open
  surface, which the pole could not; the sub-wavelength detail that the
  solver exists for (a slot, a rib, the pole standing in the hollow) can
  be added to it once the solver scales.
* The mesh is good to 2 % rms in the RCS at lambda/10 and converges at
  second order (2.0e-2 at lambda/10, 6.1e-3 at lambda/15, against
  lambda/20).
* Iterations grow by 1.36 to 1.46 from four wavelengths to eight, for
  four times the unknowns: close to the square root of the size, as on
  the pole. The oracle stops at eight wavelengths (a 14.4 GB matrix).
* The saved sweeps (`results/half_cylinder_4lam_monostatic.npz` and
  `..._8lam_...`, 721 angles, both polarisations) are the reference the
  fast operator is solved against.

### 2. Translation error bench

Two boxes and a handful of sources: aggregate, translate and
disaggregate, compared with the direct kernel.

* **Sweep:** box size, separation, truncation order, angular sampling,
  fp32 against fp64. Then add one level of interpolation and compare
  local Lagrange interpolation with the exact FFT-based scheme.
* **Decides:** the minimum leaf box size and the reachable accuracy
  (expected to be capped at two to three digits for quarter-wavelength
  boxes).
* **Why early:** these numbers set the two largest stores, the
  near-field matrix and the leaf radiation patterns. It is days of
  work, not weeks.

#### Result (2026-12-10): a single level

`src/planewave.py` holds the sphere rule, the translator and the RWG
patterns; `validation/validate_translation.py` gates them against the
kernel and against the oracle's EFIE entries (9.5e-9 at the 3-digit rule
for one-wavelength boxes three apart); `studies/translation_error.py`
has the sweep. The far part of the 0.15 m pole's matrix, rebuilt from
patterns and translators:

| Leaf box | Near entries a row | Far-part error, 3-digit rule | 6-digit rule |
|---|---|---|---|
| 0.25 lambda | 218 | 1.1e-2 | 2.6e-3 |
| 0.30 | 262 | 8.5e-3 | 1.9e-3 |
| 0.40 | 342 | 1.3e-3 | 2.4e-4 |
| 0.50 | 421 | 2.2e-4 | 4.8e-5 |
| 1.00 | 784 | 1.3e-6 | 3.4e-8 |

* Two digits at quarter-wavelength boxes, as expected, and the cause is
  RWG functions overhanging their boxes; the kernel alone gives 3.3e-4.
* In double precision the order can be raised well past the rule: at a
  quarter wavelength L = 14 gives 1.1e-3 where the rule's L = 8 gives
  1.1e-2. Single precision stops helping near L = 10.
* Single precision is free at the 3-digit rule up to half-wavelength
  boxes and floors at 3.5e-5 for one-wavelength boxes.
* Patterns need no more than the degree-5 rule.
* *Ruled (2026-12-10): half-wavelength leaf boxes for the pole* (fifty
  times the accuracy of quarter-wavelength for twice the near field,
  because a pole grows in one direction). The surface case, where the
  near field quadruples, was decided from prototype 3's cost model:
  quarter-wavelength leaves (below).

#### Result (2026-12-10): moving patterns between levels

`planewave.interpolation` and `planewave.shift`
(`validation/validate_interpolation.py`, `studies/interpolation_error.py`).
The 0.30 m pole in half-wavelength leaves with one- and two-wavelength
boxes above them; the far part of its EFIE matrix built as an MLFMM
builds it, each pair of boxes translated at the coarsest level where
they are not neighbours, against the oracle.

| Patterns at the upper levels | Pattern error, 1 lambda | Far blocks, 1 lambda | Whole far part |
|---|---|---|---|
| integrated there (no resampling) | 0 | 1.3e-6 | 2.1e-4 |
| resampled exactly | 5.3e-11 | 1.3e-6 | 2.1e-4 |
| local, 4 x 4 samples | 9.7e-4 | 1.3e-1 | 7.3e-2 |
| local, 6 x 6 | 1.3e-4 | 2.2e-2 | 1.2e-2 |
| local, 8 x 8 | 2.7e-5 | 5.4e-3 | 2.9e-3 |

* **Recommendation: resample exactly.** For the theta and phi components of a
  band-limited vector pattern that is an FFT in phi and, for each
  azimuthal mode, polynomial interpolation in cos(theta) between the
  Gauss-Legendre nodes (with a factor of sin(theta) for the even modes).
  It is exact to rounding and adds nothing to the leaf level's 2.1e-4.
* Local Lagrange resampling is not good enough, and its pattern error
  does not say so: what it leaves behind is not band-limited, and the
  translator's high orders multiply it by more than a hundred.
* The same effect limits how coarsely leaf patterns can be stored:
  242 samples (order 10) lose nothing against the leaf rule's 392, 200
  cost a third more error, 162 more than double it.
* The exact scheme is also the cheaper one at small boxes (8 232
  multiply-adds a component from order 13 to 20, against 31 752 on
  6 x 6 samples). Its count grows as the cube of the order, so it costs
  more than local resampling above order 72 to 128, where boxes are few.
* With exact resampling the upper levels are far more accurate than the
  leaves under the same rule (1.3e-6 and 6e-10 against 2.6e-4), so
  their orders can come down. Prototype 3's cost model decides by how
  much.
* The CFIE needs nothing new here: a combined receiving pattern at the
  leaves (`planewave.cfie_receive`), against the oracle to 2.8e-8.

With this the sweep of prototype 2 is done. Ruled: half-wavelength
leaves for the pole. *Ruled (2026-12-10), after prototype 3 was built on
them:* exact resampling between levels; the 3-digit rule (2.1e-4 in the
far part on half-wavelength leaves, set by the leaf level); leaf
patterns stored on a coarser rule than the leaf level's (order 10 for
13 on half-wavelength leaves, order 6 for 8 on quarter-wavelength ones);
and single precision throughout, which prototype 3 measured. All four
are parameters of `mlfmm.Operator`. Lower orders at the upper levels
have not been tried.

### 3. Matrix-free matvec

The full multilevel operator, checked against the oracle at small N,
then run to about a million unknowns on a sphere against Mie.

* **Gate:** matvec error, bytes per unknown, time per unknown.
* **Decides:** the calibrated cost model for leaf size and tree depth,
  and which fp32 storage tiers are safe.

#### Result (2026-12-10): the multilevel operator

`src/mlfmm.py` holds the box tree, the exact resampling done by FFT, the
sparse near matrix and the matvec; `src/krylov.py` a plain full GMRES;
`dense.rows` single rows of the exact matrix for checking beyond the
oracle's reach. `validation/validate_mlfmm.py` gates them and
`studies/matvec.py` has the measurements, all on the half cylinder at
lambda/10 with the 3-digit rule.

**What the validator establishes.** Every pair of leaf boxes is near or
is translated at exactly one level (checked pair by pair on a line, a
surface and a volume). The near matrix is the oracle's entries to
rounding. On one-wavelength leaves with the 6-digit rule the far part is
right to 2.3e-7 through three levels, which no mistake in a shift, a
translator or a resampling would survive. The far part is symmetric to
rounding.

**Accuracy, four wavelengths across (7 457 unknowns), against the whole
oracle.** "Current" and "backscatter" are the solution by GMRES through
the operator against the oracle's direct solution, the worse of the two
polarisations for the wave into the hollow.

| Leaf | Precision; leaf patterns stored at | Far part | Matvec | Current | Backscatter | kB an unknown |
|---|---|---|---|---|---|---|
| 0.5 lambda | double; order 13 (the leaf rule) | 3.5e-4 | 1.7e-5 | 1.9e-4 | 0.0001 dB | 26.5 |
| 0.5 | single; order 10 | 3.5e-4 | 1.7e-5 | 2.0e-4 | 0.0001 dB | 12.2 |
| 0.25 | double; order 8 (the leaf rule) | 7.5e-3 | 5.0e-4 | 3.6e-3 | 0.0045 dB | 10.5 |
| 0.25 | single; order 6 | 7.5e-3 | 5.1e-4 | 3.8e-3 | 0.0036 dB | 4.6 |

* Half-wavelength leaves reproduce the oracle's solution to 2e-4 in the
  current and 0.0001 dB.
* Quarter-wavelength leaves are 15 to 25 times less accurate in the
  current and still within 0.005 dB, an order of magnitude inside the
  mesh's own error at lambda/10 (2e-2 rms, 0.06 to 0.2 dB), for a little
  over a third of the memory.
* Single precision throughout, and leaf patterns stored at order 10
  (half-wavelength leaves) or 6 (quarter), cost nothing at the 3-digit
  rule. Single precision is not safe with more digits on small boxes:
  the 6-digit rule's order 12 on a quarter-wavelength box takes the far
  part from 2.3e-3 to 1.0e-2. Order 10 is still safe.
* More digits buy a factor of four at most: the 6-digit rule improves
  the far part 3.5 times on half-wavelength leaves and 4 times on
  quarter-wavelength ones, for 1.5 and 2 times the pattern storage. What
  limits small boxes is functions overhanging them.

**Scaling**, single precision, against 48 rows of the exact matrix at
each size:

| Across | Unknowns | Levels (0.5 / 0.25) | kB an unknown, 0.5 lambda leaves | 0.25 | Matvec, 0.5 | 0.25 | Row error, 0.5 | 0.25 |
|---|---|---|---|---|---|---|---|---|
| 4 lambda | 7 457 | 2 / 3 | 12.2 | 4.6 | 0.04 s | 0.04 s | 1.4e-5 | 4.3e-4 |
| 8 | 30 034 | 3 / 4 | 12.9 | 4.7 | 0.18 s | 0.16 s | 1.0e-5 | 2.0e-4 |
| 16 | 120 069 | 4 / 5 | 13.1 | 4.7 | 0.74 s | 0.73 s | 2.2e-5 | 3.9e-4 |
| 32 (0.96 m) | 482 057 | 5 / 6 | 13.4 | 4.7 | 3.39 s | 4.29 s | 2.5e-5 | 4.9e-4 |

* The error does not grow with the size or with the number of levels,
  to six levels and 482 057 unknowns.
* Memory is linear in the unknowns: 13 kB each on half-wavelength leaves
  (8.9 near, 3.9 patterns, 0.6 the rest at the largest size) and 4.7 kB
  on quarter-wavelength ones (2.2, 1.6, 0.9): 2.3 GB for 482 057
  unknowns. The near matrix follows the leaf's area, 740 and 185 entries
  a row at lambda/10, and is the larger share at both sizes. It is
  stored whole; its symmetry would halve it.
* A matvec is 5 to 6 microseconds an unknown at either leaf size up to
  120 000 unknowns, in NumPy and essentially on one thread. At 482 057 it
  is 7 on half-wavelength leaves and 9 on quarter-wavelength ones, which
  have 30 208 boxes; where the extra goes has not been profiled.
* The setup is the near matrix, 1.5 ms an unknown on quarter-wavelength
  leaves and 2.0 to 2.4 on half-wavelength ones, on 8 threads with the
  oracle's rules, which are more than a production near field needs
  (decision 1): 12 and 19 minutes at 482 057 unknowns.

**Solves**, unpreconditioned GMRES to 1e-4 through the operator:

| Across | Unknowns | Backscatter against the oracle | Iterations: bulge V | hollow V | oblique V |
|---|---|---|---|---|---|
| 2 lambda | 1 809 | | 135 | 139 | 173 |
| 4 | 7 457 | within 0.0004 dB | 220 | 227 | 246 |
| 8 | 30 034 | within 0.0013 dB | 299 | 323 | 338 |
| 16 | 120 069 | no oracle | 397 | 441 | 438 |

* Eight wavelengths: about a minute of setup on a quiet machine and
  about 70 s a solve, where the oracle took 488 s to build its matrix
  alone.
* Sixteen wavelengths (480 mm across at 10 GHz) is beyond the oracle,
  whose matrix would be 230 GB. The bulge is 0.02 dB from physical
  optics, as it was where the oracle could check it. The two leaf sizes,
  which split the matrix into near and far differently, agree to the
  0.01 dB printed
  (+6.05 and +6.04 dBsm into the hollow, -25.13 and -25.14 dBsm for the
  oblique wave). A solve took about six minutes.
* The oblique wave arrives from 20 degrees above the plane z = 0. The
  mesh is its own mirror image in that plane, a wave in it excites one
  of the two symmetry classes of the current only, and GMRES on the
  exact matrix then works in half the space: the oracle's counts for the
  bulge and the hollow (127 and 129 at two wavelengths) are flattered,
  and the fast operator, whose boxes are not mirror images, loses part
  of that (135 and 139). For the oblique wave the fast operator's count
  is the oracle's exactly (173). Iteration studies should use it.
* Iterations grow by 1.30 to 1.37 from eight wavelengths to sixteen, and
  the factor has fallen at every doubling (oblique: 1.42, 1.37, 1.30).
  That is slower than the square root of the size. It is where prototype
  4 starts from.


**Not done.** The million-unknown sphere against Mie that this prototype
planned: a sphere that size needs the CFIE, and the near matrix built
here is the EFIE's only (the far part already takes CFIE rows,
`planewave.cfie_receive`). Nothing is compiled and nothing but the setup
is threaded, so the times above are NumPy's and not a production
kernel's. The near matrix does not use its symmetry or its block
structure, and the upper levels keep the full order of the rule although
prototype 2 found room to lower it.

*Ruled (2026-12-10): quarter-wavelength leaves for surfaces.* They are
the default of `mlfmm.Operator`: 4.7 kB an unknown in single precision
with the 3-digit rule and leaf patterns stored at order 6, which would
put ten million unknowns in 47 GB, and a solution inside the mesh's own
error. Half-wavelength leaves (13 kB) stay available where four digits
in the current are wanted, and remain the ruling for the pole. Prototype
4 may reopen this: a preconditioner is built from the near matrix and
may want it larger than the matvec does.

### 4. Iteration-growth study

The one with real research risk. Compact closed bodies under the CFIE
converge easily; the EFIE does not, and it is the EFIE that open
surfaces and long thin closed ones (the pole) need.

* **Cases:** the half cylinder first (`studies/half_cylinder.py` has
  the dense baseline), then the pole (`studies/pole.py`: unpreconditioned
  GMRES grows as the square root of its length), a plate and an open
  cavity.
* **Measure:** iterations against electrical size and against mesh
  density, for a block-diagonal preconditioner, a near-field sparse
  approximate inverse, and an inner-outer solve that uses a
  loose-accuracy matvec as the preconditioner.
* **Depends on:** prototype 3. Trends at 5 wavelengths do not predict
  100.

#### Result (2026-12-10): a preconditioner from the near matrix

`src/precond.py` (the preconditioners), `src/krylov.py` (GMRES with a
right preconditioner, fixed or flexible), `src/threads.py` (one BLAS
thread for the sections that make many small BLAS calls, carried over
from SuperPEEC), gated by `validation/validate_precond.py` and measured
in `studies/iterations.py`. Everything is the EFIE through the
multilevel operator in single precision, GMRES to 1e-4, at 10 GHz and
lambda/10 unless stated. The explanation of how the preconditioner is
built is in `docs/resampling_and_preconditioning.md`.

The **near inverse** is a sparse approximate inverse on the pattern of
the near matrix: for each leaf box, the near matrix restricted to the box
and the boxes touching it is inverted, and the box's own rows are kept.
Its transpose is applied on the right. It takes as much memory as the
near matrix and needs nothing the operator does not already hold.

**Size.** Half cylinder, a wave from 20 degrees above its plane of
symmetry; iterations for the two polarisations.

| Across | Unknowns | None | Block diagonal | Near inverse, 0.25 lambda leaves | 0.5 lambda leaves |
|---|---|---|---|---|---|
| 2 lambda | 1 809 | 173 / 171 | 224 / 230 | 21 / 22 | 12 / 11 |
| 4 | 7 457 | 246 / 255 | 406 / 421 | 32 / 33 | 18 / 19 |
| 8 | 30 034 | 338 / 342 | not run | 48 / 48 | 26 / 27 |
| 16 | 120 069 | 438 | not run | 71 / 70 | 40 / 45 |
| 32 (0.96 m) | 482 057 | not run | not run | 108 / 109 | not run |

The 32-wavelength case: operator set up in 808 s and the preconditioner
in 63 s, 3.3 GB in all (6.9 kB an unknown), then 482 and 490 s a solve.
The wave at the bulge with E along the axis took 96 iterations and its
backscatter is 0.01 dB from physical optics, as at every size before it.

**Mesh density.** The 4-wavelength half cylinder, quarter-wavelength
leaves.

| Mesh | Unknowns | None | Near inverse | Near entries a row | Preconditioner, kB an unknown |
|---|---|---|---|---|---|
| lambda/10 | 7 457 | 246 / 255 | 32 / 33 | 178 | 2.1 |
| lambda/15 | 16 766 | 345 / 357 | 31 / 31 | 396 | 4.8 |
| lambda/20 | 30 034 | 434 / 452 | 30 / 31 | 709 | 8.5 |

**Other bodies**, quarter-wavelength leaves, with the near inverse (and
without, where it was run). One polarisation is shown; the other is
within 8 % of it except on the pole, which has a row for each.

| Body | Sizes | Unknowns | Near inverse | None |
|---|---|---|---|---|
| Flat plate | 4, 8, 16 lambda | 4 720 to 76 480 | 29, 40, 54 | 226, 304, not run |
| Open box (a cube less one face) | 2, 4, 8 lambda | 5 960 to 95 840 | 49, 97, 158 | 280, 403, not run |
| Pole, E in the plane of its axis | 0.3 to 4.8 m | 3 060 to 48 090 | 31, 46, 71, 109, 174 | 171, 246, 345, 499, not run |
| Pole, E across its axis | the same | the same | 13, 13, 14, 14, 14 | 139, 152, 155, 157, not run |

* **It divides the count by 6 to 8 on the working example** and makes it
  independent of the mesh density (32, 31, 30 where the count without
  goes 246, 345, 434). At sixteen wavelengths a solve is 60 s for 71
  iterations where it was 336 s for 438.
* **It does not stop the growth with size.** On the half cylinder the
  count grows by 1.5 at every doubling with it (1.52, 1.50, 1.48) and by
  1.3 to 1.4 without; from sixteen wavelengths to thirty-two it is 1.52
  again. What is built from the near matrix removes the local part of
  the problem; the wave going round the body it cannot see.
* **The shapes order as expected.** A flat plate grows slowest (1.38 and
  1.35 a doubling). The open box is the hard case: 49, 97, 158, and the
  gain over no preconditioner falls from 5.7 times to 4.2 between two
  wavelengths and four. On the pole the wave that travels along it grows
  the count by 1.5 to 1.6 a doubling of the length, and the other
  polarisation not at all.
* **The block diagonal is worse than nothing** at every size tried on
  quarter-wavelength leaves. It is not an option for the EFIE on small
  boxes.
* **The inner-outer solve saves memory, not work:** 55 matvecs for 48 at
  eight wavelengths, holding about twenty vectors at a time for 48.
* **Costs.** On quarter-wavelength leaves at lambda/10: 2.2 kB an
  unknown on top of the operator's 4.7, and a setup of 0.1 ms an
  unknown. Both follow the near matrix, so both grow as the square of
  the mesh density at a fixed leaf size (8.5 kB an unknown at lambda/20).
* **Leaf size.** Half-wavelength leaves take about 1.8 times fewer
  iterations (40 for 71 at sixteen wavelengths) for three times the
  memory and a preconditioner setup ten times as long. The ruling for
  surfaces, quarter-wavelength leaves, stands on these numbers: memory
  is what limits the size of problem a machine holds.
* **Threads.** The preconditioner's setup is thousands of small matrix
  inversions, and a 12-thread BLAS on a busy machine took 242 s for 300
  of them where one thread took 0.45 s. `threads.blas(1)` now wraps
  that setup and the resampling in the matvec.

**Not done.** Restarted or streamed GMRES (every count here is full
GMRES, which keeps every vector); any preconditioner that sees beyond
the near field, which is what the growth with size would need; the CFIE;
sizes above thirty-two wavelengths; and tolerances other than 1e-4.

*Ruled (2026-12-11): the near inverse is the default preconditioner.*
`Operator.solve(b)` is GMRES with the near inverse on the near matrix's
own pattern, built on first use and kept; `preconditioner=None` turns it
off and any other right preconditioner can be handed in
(`validation/validate_precond.py`, gate 7). The catch recorded with the
ruling is its memory on a fine mesh, which prototype 5 measures.

### 5. Detail smaller than a wavelength

Added 2026-12-11, once the four prototypes above were measured. Detail
smaller than a wavelength on a large body is what the solver is for
(Scope), and everything before this was measured on meshes of one
density.

* **Cases:** the half cylinder with one narrow slot, with a gap from
  edge to edge (the seam between two panels), and with a slot every
  wavelength; the mesh refined at them.
* **Measure:** the oracle on a graded mesh; the fast solver against the
  oracle; what the fine mesh costs in memory, setup and iterations, to
  sizes the oracle cannot reach; and whether holding the near field in
  two scales where the mesh is fine would pay.
* **Depends on:** prototypes 3 and 4.

#### Result (2026-12-11): it works, and the fine mesh is paid for in memory

`surfmesh.slotted_plate` makes a flat plate with narrow slots, meshed by
the Gmsh program with the mesh graded down to them, and `surfmesh.bent`
rolls it round a cylinder. `validation/validate_detail.py` gates the
physics and the fast solver on such meshes, and `studies/detail.py` has
the measurements. Everything is the EFIE in single precision on
quarter-wavelength leaves, `Operator.solve` to 1e-4, at 10 GHz, with the
mesh edge lambda/10 away from the detail.

The details are a **slot** 0.48 by 0.05 wavelengths turned 45 degrees, a
**seam** (a gap 0.02 wavelengths wide, 0.6 mm, from the bottom edge to
the top) and **slots** (a slot like the first every wavelength, turned
alternately one way and the other). The slots are meshed too, so every
body is solved with its detail open and with it filled in on one mesh;
the difference between the two currents is the detail's doing and not
the mesh's, and what it radiates back is the detail's **own return**.
Returns are monostatic, in dBsm.

**The oracle on a graded mesh** (gates of `validate_detail.py`):

* A strip the size of the slot, alone, with E along it, returns
  0.850 lambda^2. It is the resonant half-wave dipole, whose textbook
  value is 0.86.
* Babinet's principle. On an infinite screen a slot's own return is the
  complementary strip's. On a plate three wavelengths square the
  unbroken plate carries 1.32 times the current of an infinite one where
  the slot is cut, and the slot both receives and radiates in that
  proportion: 2.59 lambda^2 measured for 0.850 x 1.315^4 = 2.54. On a
  plate two wavelengths square the factor is 0.655 and the slot's return
  is 0.163 lambda^2 for 0.156, a sixteenth of the other plate's.
* Tighter quadrature everywhere changes the matrix by 5e-7 and the
  current by 2e-7, on a mesh whose edges run from lambda/40 to
  lambda/10.

**How fine the mesh at a detail has to be.** The 2-wavelength body; the
detail's own return against the finest mesh tried, the worst of the
components above -50 dBsm; memory is the operator's and the
preconditioner's together.

| Detail | Mesh edges across it | Mesh edge | Unknowns | Near entries a row | Memory | Own return off by |
|---|---|---|---|---|---|---|
| Slot, 0.05 lambda wide | 1 | lambda/20 | 2 385 | 221 | 18 MB | 0.9 dB |
| | 2 | lambda/40 | 2 977 | 411 | 36 MB | 0.2 dB |
| | 3 | lambda/60 | 3 639 | 780 | 76 MB | 0.1 dB |
| | 4 | lambda/80 | 4 561 | 1 384 | 160 MB | the reference |
| Seam, 0.02 lambda wide | a half | lambda/25 | 2 715 | 265 | 23 MB | 0.7 dB |
| | 1 | lambda/50 | 4 299 | 642 | 75 MB | 0.3 dB |
| | 2 | lambda/100 | 8 478 | 1 939 | 409 MB | 0.1 dB |
| | 3 | lambda/150 | 14 209 | 3 867 | 1 343 MB | the reference |

The rest of this result uses two edges across a slot and one across the
seam, which puts a detail's own return within 0.3 dB.

**Against the oracle,** the body 4 wavelengths across. Iterations are
for the wave from 20 degrees above the plane of symmetry on the hollow
side, theta polarisation; the other three waves solved are within 6 of
it. "Seam, lambda/100" is the seam with two mesh edges across it.

| Body | Unknowns | In the fullest box | Near entries a row | kB an unknown | Memory | Matvec error | Current error | Iterations | Without the preconditioner |
|---|---|---|---|---|---|---|---|---|---|
| Plain | 8 714 | 32 | 205 | 7.3 | 64 MB | 3.9e-4 | 3.1e-3 | 33 | 274 |
| Slot | 9 592 | 191 | 272 | 8.8 | 84 MB | 4.1e-4 | 3.6e-3 | 33 | 1 059 |
| Seam | 12 881 | 147 | 516 | 14.5 | 187 MB | 4.1e-4 | 5.9e-3 | 42 | over 2 000 |
| Slots (15) | 20 360 | 283 | 709 | 18.9 | 385 MB | 3.2e-4 | 2.9e-3 | 31 | 1 746 |
| Seam, lambda/100 | 21 250 | 415 | 1 658 | 41.7 | 886 MB | 4.1e-4 | 6.5e-3 | 43 | over 2 000 |

A box of the plain mesh holds 18 functions on average. The current
error is the largest of the four waves. What the detail does to the
return, and how well the fast solver has it:

| Body | Wave | Change in the return | The detail's own return | Fast solver, own return |
|---|---|---|---|---|
| Slot | at the bulge, cross-polar | from -72 to -37.6 dBsm | -37.7 dBsm | within 0.01 dB |
| | oblique, phi-phi | +4.1 dB | -32.5 dBsm | within 0.01 dB |
| Seam | at the bulge, phi-phi (E across the gap) | +1.1 dB | -26.0 dBsm | within 0.02 dB |
| | oblique, theta-theta | -2.4 dB | -32.1 dBsm | within 0.01 dB |
| | oblique, phi-phi | +5.6 dB | -36.4 dBsm | within 0.01 dB |
| Slots (15) | at the bulge, cross-polar | from -66 to -28.1 dBsm | -28.2 dBsm | within 0.01 dB |
| | oblique, phi-phi | +8.3 dB | -33.0 dBsm | within 0.01 dB |

The change is between the body with its detail open and the same mesh
with it filled in. At the bulge the unbroken body's cross-polar return
is zero by symmetry; the -72 and -66 dBsm are what the filled meshes
give for it. Over every component of the two waves above -40 dBsm the
fast solver's own return is within 0.07 dB of the oracle's; the weakest
that symmetry does not make zero, the seam's at -54 dBsm, is 0.3 dB off.

**To sizes the oracle cannot reach.** The seam runs the height of the
body, so it is as long as the body is across; "gap" is the same gap
4 wavelengths long on the 16-wavelength body. Iterations and the time
of a solve are for the same wave as above; the other three are within 9
of it.

| Across | Body | Unknowns | kB an unknown | Memory | Operator setup | Preconditioner setup | Iterations | A solve |
|---|---|---|---|---|---|---|---|---|
| 2 lambda | Plain | 2 141 | 6.9 | 15 MB | 4 s | under 1 s | 22 | under 1 s |
| | Seam | 4 299 | 17.4 | 75 MB | 9 s | 1 s | 26 | 1 s |
| 4 | Plain | 8 714 | 7.3 | 64 MB | 14 s | under 1 s | 33 | 2 s |
| | Slot | 9 592 | 8.8 | 84 MB | 16 s | under 1 s | 33 | 2 s |
| | Seam | 12 881 | 14.5 | 187 MB | 25 s | 1 s | 42 | 4 s |
| | Slots (15) | 20 360 | 18.9 | 385 MB | 46 s | 3 s | 31 | 5 s |
| 8 | Plain | 34 714 | 7.3 | 0.25 GB | 55 s | 2 s | 50 | 11 s |
| | Seam | 43 331 | 11.8 | 0.51 GB | 84 s | 4 s | 70 | 19 s |
| | Slots (84) | 100 246 | 20.4 | 2.04 GB | 279 s | 15 s | 44 | 26 s |
| 16 | Plain | 138 995 | 7.5 | 1.04 GB | 231 s | 6 s | 74 | 69 s |
| | Slot | 140 494 | 7.6 | 1.07 GB | 234 s | 6 s | 75 | 75 s |
| | Seam | 156 224 | 10.0 | 1.56 GB | 284 s | 12 s | 126 | 134 s |
| | Gap, 4 lambda long | 143 672 | 8.1 | 1.17 GB | 227 s | 7 s | 82 | 77 s |

At 16 wavelengths the wave at the bulge with E along the axis returns
10.65 dBsm from the plain body, where physical optics gives 10.63; with
the seam or the gap it is 10.65 still (E is along them), and with the
slot 10.62. The one slot shows in the cross-polar return there, -37.9
dBsm where the plain body has -68.5.

* **The fast solver is as accurate with detail as without.** The matvec
  is 3e-4 to 4e-4 from the oracle's on every mesh, graded or not. The
  current is 3e-3 off on the plain body and 6e-3 with the seam, and a
  detail's own return is right to a few hundredths of a dB. (One
  check outside the study: on the 2-wavelength body with the seam
  meshed at lambda/100, where the matrix's condition number is 5.9e4,
  solving to 1e-6 in place of 1e-4 left the current error where it was,
  1.7e-3 to 3.2e-3. It is the operator's error, not the solve's.)
* **The near inverse is what makes detail solvable.** Without it one
  slot takes the count from 274 to 1 059, fifteen to 1 746, and the seam
  beyond 2 000. With it the counts are 33, 33, 31 and 42. This is the
  dense-mesh difficulty of the EFIE that prototype 4 met under uniform
  refinement, and the near inverse removes it where the refinement is
  local as it did there.
* **The detail shows in the return.** One slot gives the body a
  cross-polar return at the bulge of -37.6 dBsm where it had none, and
  its own return there is -37.2, -38.4 and -37.7 dBsm in the three
  components; a slot turned 45 degrees in an infinite flat screen would
  give 0.86 lambda^2 / 4, -37.1 dBsm, in each. The seam does nothing to
  the wave at the bulge with E along it (-0.04 dB) and changes the other
  returns by 1 to 6 dB.
* **Memory is the price, and it belongs to the detail.** The plain
  surface takes 2.5 MB a square wavelength (2.4 to 2.6 at the four
  sizes). A slot adds 21 MB, whether there is one, fifteen or
  eighty-four. A wavelength of seam adds 31 MB (30 to 33 at the four
  sizes, and 30 for the short gap). So a slot costs what 8 square
  wavelengths of plain surface do and a wavelength of seam what 12 do.
  The law is the one prototype 4 found: the near matrix and the
  preconditioner each hold, for an unknown, an entry for every function
  in its leaf box and the boxes touching it, so a fine patch costs as
  the square of the number of functions in it. The fullest box holds 32
  functions on the plain mesh and 147 to 283 with detail.
* **So the mesh at a detail should be no finer than it has to be.**
  Every further mesh edge across a slot doubles the memory (18, 36, 76,
  160 MB on the 2-wavelength body), and every step of the seam's table
  more than triples it (23, 75, 409, 1 343 MB); at lambda/100 a
  wavelength of seam costs 206 MB, not 31. Two edges across a slot and
  one across a gap are within 0.3 dB.
* **A long gap adds to the growth with size.** With the seam the count
  is 26, 42, 70, 126 at 2, 4, 8 and 16 wavelengths where the plain body
  takes 22, 33, 50, 74: a factor of 1.6 to 1.8 a doubling against 1.5.
  It follows the gap's length and not the body's size: a gap
  4 wavelengths long adds 9 iterations as the seam of the 4-wavelength
  body and 8 on the 16-wavelength one. A gap guides a wave along
  itself, and that is beyond the reach of anything built from the near
  matrix. A slot adds one iteration or none, and the bodies with a slot
  every wavelength take fewer than the plain ones (31 for 33, 44 for
  50).
* **Setup follows the near matrix too:** 284 s with the seam for 231 s
  without at 16 wavelengths, and 279 s for the 84 slots where the plain
  body of that size takes 55 s. The preconditioner takes a fortieth to
  a fifteenth of the operator's time.

**Would holding the near field in two scales pay?** An experiment
(`studies/detail.py --two-scale`), not solver code. A leaf box with more
than 80 functions is cut into cells; a cell's rows are kept exactly for
the columns in the cells touching it, and as a truncated SVD for the
rest of what the near matrix holds for them. The same is done to the
near inverse. On the 4-wavelength body with the seam, the boxes that are
cut hold a third of the unknowns and 60 % of the near entries, 959 a row
of which 460 are between touching cells; with the seam at lambda/100
they hold 58 % of the unknowns and 86 % of the entries, 2 461 a row of
which 506. Below, the current is against the one the stored near matrix
gives, and iterations are the larger of the two polarisations of the
oblique wave.

| | Kept, of singular values | Seam: entries a fine row | Effect | Seam at lambda/100: entries a fine row | Effect |
|---|---|---|---|---|---|
| Near matrix | exact | 959 | | 2 461 | |
| | above 1e-2 | 576 | current 2.0e-2 off | 1 013 | current 1.2e-1 off |
| | above 1e-3 | 657 | 2.2e-3 | 1 269 | 2.1e-2 |
| | above 1e-4 | 741 | 2.6e-4 | 1 564 | 1.8e-3 |
| Near inverse | exact | 959 | 43 iterations | 2 461 | 43 iterations |
| | none (touching cells only) | 460 | 62 | 506 | 105 |
| | above 1e-1 | 490 | 44 | 676 | 145 |
| | above 3e-2 | 516 | 43 | 782 | 43 |

* **It would save too little.** With the near matrix kept to 1e-4 and
  the inverse to 3e-2, which moves the current by less than the fast
  solver's own error and leaves the count alone, the two together
  shrink by 1.26 on the standard mesh and by 1.8 with the seam at
  lambda/100, a mesh finer than the seam needs. Not worth building.
* **The near matrix cannot be stored loosely.** An error of 2.7e-5 in
  the matvec, a fifteenth of what the far field already makes, moves the
  current by 2e-2, and by 1.2e-1 at lambda/100: on a fine mesh the
  matrix is ill-conditioned, and the near entries are the ones the
  condition number multiplies. The preconditioner is the opposite; it
  only has to be roughly right.
* **Thinning the preconditioner alone** (`precond.near_inverse(op,
  limit=80)`, the exact part with nothing beyond it) costs little at a
  slot: 28 iterations for 25 at two thirds of the preconditioner's
  memory (`validate_detail.py`, gate 7). Along the seam it costs 62 for
  43, and 105 for 43 at lambda/100. It is there for a machine short of
  memory and is not the default.

**Not done.**

* Junctions. A mesh edge shared by three or more triangles has no RWG
  function here, and `surfmesh.RWG` refuses such a mesh. That is what a
  thin part fastened to a surface along a line makes: a fin or a rib
  standing on a skin, plates that cross, a box fixed behind a sheet.
  Gmsh meshes these conformingly (a fin on a plate was tried: the edges
  along its foot come out shared by three triangles); the limit is the
  basis. (Built: prototype 16.)
* Detail other than cut-outs. A step, a groove, a dent or a cavity that
  the surface itself lines has two triangles at every edge and needs
  nothing new (a step and a groove from Gmsh were accepted by the
  basis), but none was solved: `surfmesh.slotted_plate` makes cut-outs
  only.
* Closed bodies with detail. The fast operator's near matrix is the
  EFIE's only (prototype 3), so nothing closed was run.
* Detail on the open box, which is the hard case for the iteration
  count without any.
* Detail on bodies over 16 wavelengths, and the fast solver on meshes
  finer than lambda/100.
* A mesher. The graded meshes come from the Gmsh program, one flat
  sheet at a time, bent afterwards; glint reads `.msh` files and makes
  no graded mesh of its own. Any other body with detail has to arrive
  as a `.msh` file.

**What this points to next (not ruled).** The fast solver does what the
project is for on the cases a sheet with cut-outs can pose. What limits
it now is what it can be given: closed bodies (the CFIE in the fast
operator's near matrix) and thin parts fastened to a surface
(junctions). Either is a larger gain in what can be solved than
anything measured here would buy in memory or iterations.

*Ruled (2026-12-11): the CFIE in the fast operator is next.* It is
prototype 6.

### 6. The CFIE in the fast operator

Added 2026-12-11. Until here the fast operator was the EFIE's only: its
far part could already take CFIE rows (prototype 2), its near matrix
could not. Closed bodies need the CFIE, and so did the sphere against
Mie that prototype 3 planned and could not run.

* **Build:** CFIE rows in the near matrix and in the far pass, taken
  from a `Formulation` as the oracle takes them, so that a mesh can mix
  closed pieces on the CFIE with open ones on the EFIE.
* **Measure:** the fast solver against the oracle on closed bodies;
  iterations with each preconditioner; memory and time; a sphere of a
  million unknowns against Mie; and one closed body with detail smaller
  than a wavelength, to see what the CFIE does to it.
* **Depends on:** prototypes 3 to 5.

#### Result (2026-12-11)

`mlfmm.Operator(rwg, k, formulation=choice)` is the matrix of
`dense.assemble(rwg, k, formulation=choice)`, and the right-hand side
is `dense.combine(v_e, v_m, choice.weight)` as for the oracle. Gated by
`validation/validate_mlfmm_cfie.py`, measured in `studies/cfie.py`.
Everything below is at 10 GHz and lambda/10, single precision,
quarter-wavelength leaves, `Operator.solve` to 1e-4, and the CFIE is
0.5 EFIE + 0.5 eta MFIE unless another weight is named.

What had to be built:

* **The near matrix.** The MFIE blocks of the triangle pairs in touching
  boxes: the oracle's singular and near-singular ones, the product rule
  for the rest (`dense._far_pairs`, which now gives both), and the
  identity half of the MFIE. Only for test triangles on a CFIE piece.
  The entries are the oracle's to rounding (1e-16).
* **The far pass.** A CFIE function receives with one combined pattern
  (`planewave.cfie_receive`) and radiates with its own, so it keeps two.
  Nothing between the leaves changes.
* **The preconditioner.** The near inverse kept the rows of each group's
  inverse and applied the transpose, which is a right inverse only for a
  symmetric matrix. It now keeps the columns, which is one for any
  matrix and the same thing for the EFIE. On the CFIE the old form is
  5e-2 from inverting its group.
* **Single rows of the exact CFIE matrix** (`dense.rows(...,
  formulation=)`), to check the operator where the oracle does not
  reach and Mie does not apply.

**Against the oracle.** The sphere is lit as the Mie series has it; the
cube by a wave from 60 degrees off its z axis. "Against Mie" is the rms
error of the bistatic RCS over the E- and H-planes, the larger of the
two.

| Body | Unknowns | Equation | Matvec error | Current error | Iterations: near inverse / block diagonal / none | Against Mie, oracle | Against Mie, fast solver |
|---|---|---|---|---|---|---|---|
| Sphere, 2 lambda across | 4 320 | EFIE | 3.7e-4 | 3.4e-3 | 38 / 246 / 123 | 1.1e-3 | 1.2e-3 |
| | | CFIE | 3.6e-4 | 6.3e-4 | 10 / 23 / 25 | 8.2e-3 | 8.2e-3 |
| Cube, 2 lambda | 7 200 | EFIE | 4.9e-4 | 3.9e-3 | 48 / over 300 / 256 | | |
| | | CFIE | 4.7e-4 | 8.4e-4 | 12 / 24 / 31 | | |
| Sphere, 4 lambda | 17 280 | EFIE | 4.1e-4 | 3.5e-3 | 120 / over 300 / 251 | 4.6e-4 | 4.2e-4 |
| | | CFIE | 3.9e-4 | 6.8e-4 | 13 / 28 / 29 | 8.2e-3 | 8.1e-3 |

The fast solver's backscatter is within 0.005 dB of the oracle's in
every row.

**To sizes the oracle does not reach.** The sphere. Times are for the
CFIE: setting up the operator, and a solve with the near inverse. The
matvec is checked against 16 rows of the exact matrix (`dense.rows`).
Against Mie: the rms error as above, and the backscatter.

| Across | Unknowns | CFIE: near inverse / block diagonal / none | EFIE, near inverse | Matvec error | Memory | Setup | Solve | CFIE against Mie | EFIE against Mie |
|---|---|---|---|---|---|---|---|---|---|
| 2 lambda | 4 320 | 10 / 23 / 25 | 38 | 2.5e-4 | 0.04 GB | 13 s | under 1 s | 8.2e-3, +0.038 dB | 1.2e-3, +0.020 dB |
| 4 | 17 280 | 13 / 28 / 29 | 120 | 4.1e-4 | 0.16 GB | 52 s | 2 s | 8.1e-3, +0.033 dB | 4.2e-4, -0.001 dB |
| 8 | 69 120 | 17 / 31 / 34 | 200 | 2.9e-4 | 0.66 GB | 199 s | 9 s | 8.5e-3, -0.012 dB | 1.2e-4, -0.002 dB |
| 16 | 276 480 | 22 / 36 / 39 | over 300 | 2.2e-4 | 2.64 GB | 850 s | 64 s | 9.0e-3, -0.002 dB | not converged |
| 32 (0.96 m) | 1 105 920 | 28 / 44 / 47 | not run | 1.8e-4 | 10.6 GB | 3 420 s | 447 s | 9.5e-3, -0.041 dB | |

The last row is the sphere of a million unknowns against Mie that
prototype 3 planned: ka = 100.5, 57 minutes to set up, a minute to build
the preconditioner and seven and a half to solve.

The cube, lit from 60 degrees off its z axis, where its return is 30 dB
and more below the return square to a face:

| Side | Unknowns | CFIE: near inverse / block diagonal / none | EFIE, near inverse | Matvec error | Memory | Setup | Solve | Backscatter, CFIE | Backscatter, EFIE |
|---|---|---|---|---|---|---|---|---|---|
| 2 lambda | 7 200 | 12 / 24 / 31 | 48 | 3.5e-4 | 0.06 GB | 25 s | 1 s | -38.96 dBsm | -38.07 dBsm |
| 4 | 28 800 | 14 / 27 / 34 | 109 | 3.0e-4 | 0.24 GB | 93 s | 2 s | -45.02 | -43.47 |
| 8 | 115 200 | 16 / 30 / 39 | 229 | 3.5e-4 | 0.94 GB | 369 s | 11 s | -40.67 | -40.40 |

* **The fast operator is right with CFIE rows.** Its near entries are
  the oracle's, its matvec is 2e-4 to 5e-4 from the exact rows at every
  size, as the EFIE's is, and its current is 6e-4 to 8e-4 from the
  oracle's, five times closer than the EFIE's on the same body: the
  CFIE's matrix is well conditioned and passes less of the matvec's
  error on. Against Mie the fast solver's error is within a tenth of the
  oracle's own.
* **The CFIE is what makes a closed body solvable at size.** With the
  near inverse it takes 10, 13, 17, 22 and 28 iterations on the sphere
  at 2, 4, 8, 16 and 32 wavelengths, 1.3 times as many at every
  doubling, and 12, 14 and 16 on the cube. The EFIE with the same
  preconditioner takes 38, 120, 200 and then does not converge in 300
  (48, 109, 229 on the cube). A closed body has interior resonances,
  more of them the larger it is, and near each one the EFIE is close to
  singular; nothing built from the near matrix helps with that.
* **The near inverse is worth less here than on the EFIE.** It takes the
  CFIE's count from 39 to 22 at 16 wavelengths and from 47 to 28 at 32,
  where it takes the EFIE's on an open sheet down by 6 to 8 times. The
  block diagonal does next to nothing (36 for 39, 44 for 47) on
  quarter-wavelength leaves, as before. At 32 wavelengths the near
  inverse saves four and a half minutes of a twelve-minute solve, for a
  minute's setup and 3.1 GB.
* **Memory:** 6.7 to 6.8 kB an unknown for the operator against the
  EFIE's 5.2, the difference being the second pattern of every CFIE
  function, and 2.8 for the near inverse as for the EFIE.
* **Time is now the setup.** At 276 480 unknowns the operator takes
  850 s to set up, nearly all of it the near matrix, and the solve 64 s;
  at 1 105 920 it is 3 420 s and 447 s. The CFIE's near matrix costs
  twice the EFIE's (850 s for 418) because the MFIE blocks are computed
  beside the EFIE's. It is 3 ms an unknown in NumPy, and it is what a
  compiled kernel would be for.
* **The CFIE's own accuracy is the price.** On the sphere its bistatic
  RCS is 8e-3 to 1e-2 rms from Mie at every size, where the EFIE's is
  1.2e-3 at 2 wavelengths and 1.2e-4 at 8; its backscatter is within
  0.05 dB. On the cube, at a look where the return is weak, the two
  equations are 0.9, 1.5 and 0.3 dB apart at the three sizes. Decision 2
  of prototype 1 found the RWG-tested CFIE three times less accurate
  than the EFIE on bodies a wavelength across. On larger ones the EFIE's
  error falls and the CFIE's does not, and where a return is 30 dB below
  the body's largest the difference is a decibel.

**The weight.** The CFIE is alpha EFIE + (1 - alpha) eta MFIE, and
everything above is at alpha = 0.5. With the near inverse, iterations
and error at three weights (the EFIE is alpha = 1). The sphere's error
is the rms of its bistatic RCS against Mie; the cube's is how far its
weak backscatter is from the EFIE's.

| Body | alpha = 0.5: iterations | Error | alpha = 0.8: iterations | Error | EFIE: iterations | Error |
|---|---|---|---|---|---|---|
| Sphere, 2 lambda | 10 | 8.2e-3 | 16 | 2.2e-3 | 38 | 1.2e-3 |
| 4 | 13 | 8.1e-3 | 26 | 9.9e-4 | 120 | 4.2e-4 |
| 8 | 17 | 8.5e-3 | 33 | 9.9e-4 | 200 | 1.2e-4 |
| 16 | 22 | 9.0e-3 | 49 | 1.5e-3 | over 300 | |
| Cube, 2 lambda | 12 | 0.89 dB | 19 | 0.22 dB | 48 | |
| 4 | 14 | 1.54 dB | 23 | 0.58 dB | 109 | |
| 8 | 16 | 0.27 dB | 28 | 0.02 dB | 229 | |

* **alpha = 0.8 buys most of the EFIE's accuracy for a fraction of its
  iterations.** On the sphere it is 4 to 9 times closer to Mie than
  alpha = 0.5 for 1.6 to 2.2 times the iterations; on the cube it takes
  the 0.9 and 1.5 dB off the EFIE down to 0.2 and 0.6. Its count grows
  somewhat faster with size, 16, 26, 33, 49 on the sphere where
  alpha = 0.5 has 10, 13, 17, 22. On the grooved cube with one edge across
  the groove, the error at the weak look falls from 0.9 dB to 0.4 and
  the count rises from 15 to 17 to 19 to 22.
* **At alpha = 0.8 the near inverse is no longer a convenience.** At
  8 wavelengths the sphere takes 33 iterations with it, 103 without and
  143 with the block diagonal (the cube: 28, 108 and 113). The more of
  the EFIE is in the equation, the more of the EFIE's need for it.
* **alpha = 0.2 is the worst of both,** as in the oracle: 18 iterations
  on the 8-wavelength sphere for 2.3e-2 and 0.2 dB in the backscatter.

**A closed body with detail.** At alpha = 0.5 again. A cube
2 wavelengths on a side with a groove 0.05 wavelengths wide and a
quarter of a wavelength deep cut across its top face from side to side,
meshed by Gmsh with one, two and three mesh edges across the groove
(edges of lambda/20, lambda/40 and lambda/60 there), and the plain cube
beside it. Monostatic returns from the oracle, for a wave from above
the top face, one from 40 degrees off it in the plane across the
groove, and one from 60 degrees off and 20 degrees round; "across" and
"along" say how E lies to the groove.

| | Above, across | Above, along | 40 degrees, across | 40 degrees, along | 60 degrees, theta | 60 degrees, phi |
|---|---|---|---|---|---|---|
| Plain cube, EFIE | -7.41 dBsm | -7.41 | -31.16 | -25.74 | -37.99 | -36.00 |
| Grooved, EFIE, 3 edges across | -7.70 dBsm | -7.41 | -20.97 | -25.71 | -29.24 | -36.57 |
| What the groove does | -0.29 dB | 0.00 | +10.19 | +0.03 | +8.75 | -0.57 |
| EFIE, 1 edge across, from the row above | -0.02 dB | 0.00 | +0.09 | +0.01 | +0.08 | -0.05 |
| CFIE, 1 edge across | -0.12 dB | -0.02 | +0.07 | +0.07 | -0.81 | -0.54 |
| CFIE, 2 across | -0.06 dB | -0.02 | +0.05 | +0.07 | -0.43 | -0.41 |
| CFIE, 3 across | -0.04 dB | -0.02 | +0.02 | +0.09 | -0.34 | -0.38 |
| CFIE on the plain cube, from the EFIE on it | -0.02 dB | -0.02 | +0.11 | +0.07 | -0.67 | -0.17 |

The fast solver on these meshes, six waves each:

| Mesh | Unknowns | In the fullest box | CFIE: kB an unknown | Iterations | Current error | EFIE: iterations | Current error |
|---|---|---|---|---|---|---|---|
| Plain | 8 487 | 70 | 6.7 + 2.8 | 11 to 12 | 1.1e-3 | 47 to 50 | 5.1e-3 |
| 1 edge across | 10 683 | 241 | 8.6 + 4.9 | 15 to 17 | 1.3e-3 | 80 to 84 | 7.4e-3 |
| 2 across | 16 173 | 802 | 21.0 + 17.5 | 15 to 17 | 1.8e-3 | 69 to 84 | 1.3e-2 |
| 3 across | 24 720 | 1 746 | 47.2 + 43.8 | 14 to 17 | 2.0e-3 | 77 to 83 | 1.8e-2 |

Its returns are within 0.02 dB of the oracle's on every mesh, with
either equation.

* **The CFIE keeps the detail.** A groove a quarter of a wavelength deep
  is a choke: it lifts the return by 9 to 10 dB where E lies across it
  and leaves it alone where E lies along it. Where it makes the return,
  the CFIE is within 0.12 dB of the converged EFIE with one mesh edge
  across the groove.
* **Its error is at the weak look, and the groove's share of it
  converges.** At 60 degrees, where the returns are -29 and -37 dBsm,
  the CFIE is 0.8 and 0.5 dB low with one edge across the groove, and
  0.3 and 0.4 dB with three. On the plain cube it is 0.7 and 0.2 dB low
  at the same look: the groove adds no more error than the cube's own
  edges already make on their lambda/10 mesh.
* **One mesh edge across is enough for the EFIE here too:** within
  0.09 dB of three.
* **The near inverse makes the count independent of the mesh at the
  detail, for the CFIE as for the EFIE:** 14 to 17 iterations at all
  three meshes. Without any preconditioner the CFIE is no longer easy
  once the mesh is fine: GMRES on the oracle's matrix takes 31
  iterations on the plain cube, 195 with one edge across the groove and
  over 300 with two. On a uniform mesh the near inverse is a convenience
  for the CFIE; with detail it is needed.
* **Memory follows the law of prototype 5,** and a groove folds more
  surface into a box than a gap does: 241 functions in the fullest box
  with one edge across, 802 with two, 1 746 with three. With one edge
  across, the groove costs 32 MB for each wavelength of its length, as
  the seam did; with two, 270 MB; with three, 1.1 GB.
* **Leaving the detail on the EFIE** (an experiment in the oracle: the
  CFIE's rows replaced by the EFIE's for the functions within a quarter
  of a wavelength of the groove) takes the error at the weak look from
  0.8 dB to 0.1 with one edge across and changes nothing elsewhere; the
  0.4 dB in the other polarisation stays, since it is not the groove's.
  Without a preconditioner it takes 105 iterations on the plain cube
  for the CFIE's 31. Not worth building on this evidence.

**Not done.**

* A mix of CFIE and EFIE pieces at size. It is gated on a cube with a
  plate over it at 2 080 unknowns and no larger.
* Closed bodies with detail above 2 wavelengths, and detail other than
  one groove.
* A weight set by region inside one piece. The far pass takes one
  weight for each function already; the near matrix and the oracle's
  assembly weigh by test triangle, which is the same thing only while a
  weight belongs to a whole piece.
* Anything for the EFIE at an interior resonance. The CFIE is the
  answer to it, and a closed body that must stay on the EFIE (a thin or
  slender one, Decision 2) is not helped.
* A compiled near-matrix kernel. Setup is NumPy's.
* Restarted GMRES, as before.

*Ruled (2026-12-11): alpha = 0.8 is the default weight.* It was 0.5,
from Decision 2, which had condition numbers to go on and no
preconditioner. With the near inverse the trade is different: 0.8 costs
about twice the iterations of 0.5, which from 4 wavelengths up is a
quarter of the EFIE's or less, and is several times more accurate.
`formulation.ALPHA` is the one place it is set; `Formulation`,
`dense.assemble` and `dense.combine` take it from there. Everything
measured in this plan at 0.5 says so, and the studies and validators
whose numbers are for 0.5 now ask for it by name.

**Where the time goes** (two profiles outside the studies, 2026-12-11,
on a 6-core machine; to be replaced by measurements of whatever is
built).

* Setup is the near matrix, and the near matrix is the singular and
  nearly singular triangle pairs. On the 4-wavelength sphere (17 280
  unknowns, EFIE) there are 26 of them an unknown at 320 microseconds
  of thread time each, and 100 ordinary pairs an unknown at 9; the
  first take nine tenths of the time. The thread pool keeps 5 to 6 of
  the 12 hardware threads busy.
* The oracle's rules are more than a fast operator needs. With 6 points
  a direction in the corner rules for 10, degree 6 for 8 in the near
  and inner rules and a near factor of 1.5 for 2.0, the near matrix
  takes 24 s for 50 and is 2e-5 from the oracle's; the iteration count
  and the error against Mie do not move. Decision 1 said as much.
* A matvec at 69 120 unknowns takes 0.49 s on one core: 0.04 s the near
  matrix, half of the rest the translations between boxes, and the
  remainder the resampling and the leaf steps.
* The pair integrals run on the GPU as they are written. With numpy
  swapped for CuPy in copies of `potint` and `dense` (an experiment, on
  an RTX 4070 SUPER, in double precision), a singular pair takes 18
  microseconds with the oracle's rules and 6 to 9 with the cheaper ones,
  and an ordinary pair 0.7 to 0.9, against 320 and 9 of thread time on
  the host; the answers agree to 4e-15 for the EFIE and 2e-12 for the
  MFIE. Double precision costs that card about twice single on bulk
  array work, not the large factor first assumed.

*Ruled (2026-12-11): cheaper rules in the fast operator's near matrix.*
`mlfmm.NEAR_RULES` (6 points a direction at touching triangles, degree
6 in the near and inner rules, a near factor of 1.5) is the default of
`Operator` and `near_matrix`; `rules=dense.Rules()` gives the oracle's
entries to rounding. Checked before it was made the default on three
meshes with detail (the slotted half cylinder, the seam at lambda/100,
the grooved cube with two edges across on the CFIE): the near matrix is
2e-5 from the oracle's as a whole and 7e-5 in its worst row, no
iteration count changes, and the returns move by 0.0001 dB. It halves
the setup on a plain mesh and on the slotted one, and takes a quarter
to a third off it on the other two, where the mesh is finest and the
ordinary pairs are most of the work. Gated in
`validate_mlfmm.py`, `validate_mlfmm_cfie.py` and `validate_detail.py`;
the gates and studies recorded before it ask for the oracle's rules by
name.

**What this points to next (not ruled).**

* *Setup time.* The million-unknown sphere spent 57 minutes setting up
  and seven and a half solving. A compiled kernel for the near matrix
  is now worth more than anything in the solve.
* *Junctions,* which still decide what geometry can be given at all.

*Ruled (2026-12-11): compiled setup, on the GPU first and on the CPU
too.* Some machines have no GPU, so both are wanted; the GPU kernel is
to stream, so that a device with little memory can serve a large
problem.

### 7. Compiled setup: a device, then a CPU kernel

Added 2026-12-11. Setting up the near matrix had become nine tenths of a
run (prototype 6).

* **Build:** the integrals over pairs of triangles on a CUDA device,
  streamed through it in batches, with the host's code as the one
  implementation and the reference.
* **Measure:** the device against the host, entry for entry and in time;
  what a small memory budget costs; the million-unknown sphere again.
* **Depends on:** prototype 6. A CPU kernel for machines without a
  device is the other half; it was built second (the second result
  below) and turned out the faster of the two.

#### Result (2026-12-11): the device

`src/backend.py` decides where array work runs; `potint.integrals`,
`dense._near_group` and `dense._far_pairs` take their array module from
their arguments, so the same lines run on NumPy or on CuPy;
`dense.Streamer` feeds them a device's arrays a batch at a time;
`mlfmm.near_matrix(device=)` and `Operator(device=, megabytes=)` use
it. Gated by `validation/validate_device.py` (which skips without a
device), measured in `studies/setup.py`. The device is an RTX 4070 SUPER
with 12 GB beside a 6-core Ryzen 5 5600X; the integrals stay in double
precision on both.

* **One implementation.** On the host the code is what it was, call for
  call, and every earlier gate passes on it unchanged. On the device it
  gives the host's blocks to 9e-16 (EFIE) and 6e-15 (MFIE) on the
  validator's pairs, the near matrix to 2e-15, and the same solve. The
  whole baseline passes with every operator set up on the device.
* **Streaming.** A batch is sized from what a pair was measured to need
  (about 110 bytes for each pair of quadrature points, 150 with the
  MFIE), only its own triangles are sent over, and its blocks come back
  before the next goes in. CuPy's pool is held to the budget meanwhile,
  and a batch that runs out is halved and tried again. Nothing of the
  problem stays on the device, so its memory sets the size of a batch
  and not of the mesh.

**Host against device.** The sphere on the CFIE at the default weight,
default rules, the near matrix in single precision. "Near" is the
singular and nearly singular pairs, "ordinary" the rest of the pairs,
and "the rest" the host finding the pairs and putting their blocks in
the matrix.

| Across | Unknowns | Host | Device | Device: near + ordinary + the rest | Faster by | Matrices apart |
|---|---|---|---|---|---|---|
| 4 lambda | 17 280 | 18.1 s | 6.5 s | 2.6 + 1.5 + 2.4 | 2.8 | identical |
| 8 | 69 120 | 72.0 s | 26.2 s | 10.1 + 6.2 + 9.8 | 2.8 | 1.9e-11 |
| 16 | 276 480 | 290.0 s | 107.3 s | 40.7 + 25.0 + 41.7 | 2.7 | 2.2e-11 |

The host's 290 s at 16 wavelengths were 842 s in prototype 6, before the
cheaper rules and before the EFIE and MFIE blocks of a pair were made
in one pass.

**The device held to a budget,** at 69 120 unknowns:

| Budget | Batches | Setup | Of which near pairs |
|---|---|---|---|
| 6.6 GB (six tenths of what was free) | 193 | 26.9 s | 10.2 s |
| 1 GB | 271 | 25.2 s | 9.3 s |
| 256 MB | 738 | 25.7 s | 9.2 s |
| 64 MB | 2 707 | 33.8 s | 16.2 s |
| 16 MB | 10 402 | 83.4 s | 58.8 s |

The matrix is the same, bit for bit, at every budget.

**The million-unknown sphere again,** 32 wavelengths across, now at the
default weight of 0.8 and set up on the device:

| | Prototype 6 (host, alpha 0.5) | Now (device, alpha 0.8) |
|---|---|---|
| Operator set up | 3 420 s | 469 s |
| of which near pairs, ordinary pairs, the rest | | 163, 101 and 171 s |
| Near inverse built | 64 s | 65 s |
| Solve | 28 iterations, 447 s | 70 iterations, 1 089 s |
| Matvec against 16 exact rows | 1.8e-4 | 2.0e-4 |
| Bistatic RCS against Mie, rms | 9.5e-3 | 1.9e-3 |
| Backscatter against Mie | -0.041 dB | +0.015 dB |

The setup went through the device in 3 070 batches.

* **Three times, not thirty.** The integrals themselves are 3.7 times
  faster on the device than on the host's eight threads (66 s for 245
  at 16 wavelengths), but the host's bookkeeping does not change, and at
  42 s it is now as large as either kind of pair. That part is where
  the CPU kernel belongs.
* **A quarter of a gigabyte is enough.** Down to 256 MB the budget costs
  nothing; at 64 MB a quarter more time; at 16 MB the device is no
  faster than the host, and still right. What a device needs does not
  grow with the problem.
* **The device's own ceiling is higher.** The pair code runs there as
  whole-array operations, each a pass over the batch, in double
  precision. A kernel written for the device, a pair's block computed
  in one go, would be a second implementation of the delicate part and
  was not attempted.
* **The solve is the larger part again.** At a million unknowns the
  setup is 8 minutes where it was 57, and the solve at the default
  weight is 18: 70 iterations of 15.6 s, on one core, of which the
  near matrix is a small part (prototype 6's profile). The matvec is
  what a device or more cores should take next.

**Not done.**

* The CPU kernel, for machines without a device. The host's bookkeeping
  (finding the pairs, placing their blocks) would be part of it, and is
  what limits the device too. (Built since: the next result.)
* Anything on the device but the pair integrals: the matvec, the
  patterns, the preconditioner.
* A kernel written for the device itself.
* A device other than the one RTX 4070 SUPER, and any that is not
  CUDA. `backend.py` is where another would be chosen.
* The exact-row check (`dense.rows`) takes about 30 GB of host memory at
  a million unknowns, eight rows at once. It is a check, not part of a
  solve, and wants doing in pieces.

#### Result (2026-12-11): the CPU kernel

*Ruled (2026-12-11): proceed with the CPU kernel.* `src/kernels.f90` is
Fortran with OpenMP, built by `make` with gfortran alone into a shared
library that `src/kernels.py` loads through ctypes. Without the library
everything runs on NumPy as before. Gated by
`validation/validate_kernels.py` (which skips without the library),
measured in `studies/setup.py`, parts 4 to 6.

It is a second implementation, which the device's path is not, so it is
held to the first one. Two routines:

* **`glint_near`,** the blocks of singular and nearly singular pairs:
  the closed-form potential integrals, the smooth remainders by the
  inner rule, the outer rule of each way two triangles can touch. It
  gives NumPy's EFIE blocks to 4e-15 and its MFIE blocks to 5e-13, over
  every class of pair with both sets of rules.
* **`glint_fill`,** the matrix itself. For each leaf box, every triangle
  with a function in the box against every triangle with a function in
  a touching box: the block is looked up if the pair is near and made
  by the product rule if not, weighted as a CFIE row where it is one,
  and added to the box's own rows. This replaces the host's
  bookkeeping, which gathered every pair, made them unique and
  scattered them afterwards. A pair that two boxes need is made twice;
  nothing is sorted and nothing is shared between boxes, so the boxes
  go in parallel and each entry is summed by one thread in a fixed
  order.

**Three ways to set up the near matrix.** The sphere on the CFIE,
single precision, in seconds; the kernels on the machine's twelve
hardware threads (six cores).

| Across | Unknowns | NumPy | Device | Device, kernels for the rest | Kernels | Kernels: near + fill | ms an unknown |
|---|---|---|---|---|---|---|---|
| 4 lambda | 17 280 | 18.2 | 6.0 | 3.0 | 2.0 | 1.3 + 0.7 | 0.114 |
| 8 | 69 120 | 71.3 | 24.8 | 12.0 | 6.7 | 4.2 + 2.3 | 0.097 |
| 16 | 276 480 | 284.7 | 101.9 | 47.3 | 26.5 | 16.4 + 9.5 | 0.096 |

**By threads,** at 69 120 unknowns: 46.0 s on one, 22.9 on two, 8.6 on
six and 6.6 on twelve. The matrix is the same, bit for bit, on all four.

* **Eleven times NumPy, four times the device.** On one thread the
  kernels are already faster than NumPy on its pool of eight (46 s for
  71).
* **The bookkeeping is gone.** What was 44 s of 285 at 16 wavelengths,
  and 41 s of the device's 102, is 0.6 s: the pattern of the matrix and
  the list of near pairs.
* **The device does not help the kernels.** Its near pairs take 37 s at
  16 wavelengths where the kernels' take 16, so the device is no longer
  used unless it is asked for or the kernels are not built. It would
  take a kernel written for the device to change that.
* **On meshes with detail** the kernels give NumPy's matrix as on plain
  ones (1.5e-15 on the grooved cube with two edges across and on the
  seam at lambda/100, 3e-14 on a plate squeezed until its edges run
  from 0.0002 to 0.16 wavelengths) and are 13 and 9 times faster on the
  first two, where the fill is most of the work.
* **In single precision the kernels are the more exact:** they sum a
  row's contributions in double and round once, where NumPy rounds each
  as it adds it. The two are 9e-8 apart.

**The million-unknown sphere, a third time,** at the default weight:

| | NumPy, morning (alpha 0.5, oracle's rules) | Device | Kernels |
|---|---|---|---|
| Near matrix | 3 385 s | 435 s | 104 s |
| Operator set up | 3 420 s | 469 s | 138 s |
| Near inverse built | 64 s | 65 s | 68 s |
| Solve at alpha 0.8 | | 70 iterations, 1 089 s | 70 iterations, 1 114 s |
| Matvec against 16 exact rows | 1.8e-4 | 2.0e-4 | 2.0e-4 |
| Against Mie, rms and backscatter | | 1.9e-3, +0.015 dB | 1.9e-3, +0.015 dB |

* **Setup is no longer the cost.** The near matrix takes 104 s where it
  took 56 minutes this morning: 65 s for the near pairs, 37 for the
  fill. The 34 s of the operator's setup beside it are the leaf
  patterns and the translators, still NumPy's. The solve is 19 minutes,
  seven tenths of a run of 27, and the near inverse another minute.

**Not done** (with what the device's result left open above).

* The matvec, on more than one core or on a device. It is the cost now.
  (On every core since: prototype 8.)
* The leaf patterns, a quarter of what setup is left.
* A kernel written for the device, which is what would make a device
  worth using beside these.
* Other compilers and other machines: built with gfortran 15 on one
  x86-64 machine and nowhere else. `-march=native` ties the library to
  the machine it was built on.
* The oracle (`dense.assemble`, `dense.rows`) is untouched and stays
  NumPy: it is the reference.

### 8. Compiled matvec

Added 2026-12-12. With setup compiled (prototype 7) the solve was seven
tenths of a run: 70 iterations of 16 s at a million unknowns, in NumPy
on one core.

* **Build:** an iteration's two products, with the operator and with
  the near inverse, as compiled kernels on every core, the NumPy code
  staying as the reference.
* **Measure:** the kernels against NumPy step by step, in value and in
  time; by threads; the million-unknown sphere again.
* **Depends on:** prototype 7, whose library and loader these join.

#### Result (2026-12-12)

*Ruled (2026-12-12): the matvec on the CPU first.* `src/matvec.f90` and
`src/matvec.inc` are Fortran with OpenMP, one body compiled for single
and for double precision, in the library `make` already builds.
`kernels.Matvec` and `kernels.Csr` are the Python side; `mlfmm._Compiled`
lays an operator out for them. `Operator(compiled=)` and
`GLINT_KERNELS` now say whether the kernels are used for the products as
well as for the setup; without the library everything runs on NumPy as
before. Gated by `validation/validate_matvec.py` (which skips without
the library), measured in `studies/apply.py`.

Like the kernels of the near matrix this is a second implementation,
held to the first:

* **The far pass, step for step.** Five routines for the five steps
  (leaf patterns from the functions, up, across, down, each function
  testing what its box received), one call for each step and level,
  the boxes shared among the threads. So that a box's sum is one
  thread's, a level's far pairs are sorted by the box that receives and
  a level's boxes are listed by parent. Nothing the size of a level is
  made and thrown away: the level arrays are kept from one product to
  the next (so an operator is not to be applied from two threads at
  once).
* **Resampling without an FFT.** A sample half a turn further round a
  ring has every even azimuthal mode unchanged and every odd one
  reversed, so the sum and the difference of the two halves of a ring
  are the two parities, and that is all the theta matrices need
  separated. Each parity is then interpolated round half the ring by a
  real matrix and from ring to ring by its theta matrix. It is the same
  linear map as `Resampler`, to rounding (3e-15), for two and a half to
  three times the multiply-adds the FFT route has in its small matrices
  and no FFTs, and all of it is real matrices on long runs of numbers.
  The white paper has the count.
* **The sparse products.** The near matrix and the near inverse, row by
  row, the rows shared among the threads, the products formed in
  double as SciPy forms them.

**Held to NumPy.** A sphere on the CFIE, a half cylinder on the EFIE and
a cube on the CFIE with a plate on the EFIE over it, each with the
patterns stored on the leaf rule and on a coarser one, in double
precision: what every box radiates and receives, at every level, to
1.6e-15; the far part to 8e-14 of its own size, the whole product to
5e-15, the near inverse to 2e-16. A solve takes the same 25 iterations
and gives the same current to 7e-14. In single precision the kernels
and NumPy round differently and are held to the double result instead:
the kernels' far part is 1.8e-5 from it and NumPy's 2.0e-5. One thread
and twelve give the same product bit for bit. The whole baseline passes
with every operator applied by the kernels.

**One product,** the sphere on the CFIE, single precision, in seconds.
NumPy on one core, the kernels on the machine's twelve hardware threads
(six cores). "Inverse" is one product with the near inverse, the other
half of an iteration.

| Across | Unknowns | | Product | Aggregate | Up | Across | Down | Test | Near | Inverse |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 lambda | 17 280 | NumPy | 0.100 | 0.019 | 0.012 | 0.038 | 0.011 | 0.010 | 0.010 | 0.010 |
| | | kernels | 0.0069 | 0.0012 | 0.0007 | 0.0017 | 0.0006 | 0.0010 | 0.0015 | 0.0008 |
| 8 | 69 120 | NumPy | 0.440 | 0.077 | 0.063 | 0.175 | 0.051 | 0.035 | 0.037 | 0.036 |
| | | kernels | 0.0305 | 0.0049 | 0.0037 | 0.0076 | 0.0032 | 0.0052 | 0.0054 | 0.0060 |
| 16 | 276 480 | NumPy | 2.580 | 0.290 | 0.327 | 1.40 | 0.259 | 0.160 | 0.139 | 0.141 |
| | | kernels | 0.118 | 0.017 | 0.018 | 0.028 | 0.015 | 0.017 | 0.021 | 0.026 |

**By threads,** at 276 480 unknowns:

| Threads | Product | Aggregate | Up | Across | Down | Test | Near | Inverse |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.4782 | 0.0385 | 0.1049 | 0.1370 | 0.0844 | 0.0651 | 0.0467 | 0.0470 |
| 2 | 0.2307 | 0.0215 | 0.0463 | 0.0653 | 0.0404 | 0.0322 | 0.0232 | 0.0248 |
| 6 | 0.1195 | 0.0169 | 0.0192 | 0.0283 | 0.0162 | 0.0160 | 0.0207 | 0.0220 |
| 12 | 0.1178 | 0.0170 | 0.0165 | 0.0296 | 0.0148 | 0.0161 | 0.0213 | 0.0234 |

* **Fourteen to twenty-two times on the product,** thirteen to nineteen
  on an iteration. One thread of the kernels is already five times
  faster than NumPy (0.48 s for 2.58).
* **The step across was the cost, and is not any more.** It was over
  half of NumPy's product: whole levels gathered, multiplied and
  scattered, one translator at a time. Summed box by box in place it is
  0.028 s where it was 1.40.
* **Six cores give four times one, and the hardware threads nothing
  more.** The steps that compute (up, across, down) gain 4.8 to 5.5 on
  six cores. The steps that mostly read (aggregate, the near matrix,
  the near inverse) gain 2.1 to 2.3. They are held by how fast memory
  delivers the patterns and the two sparse matrices, 2.4 GB for an
  iteration at this size, and together with the test step they are
  half of an iteration (0.076 s of 0.141).
* **Real work arrays.** The resampling was first written on complex
  arrays, and gfortran vectorised those loops poorly: the real and
  imaginary parts sit side by side and it shuffled them apart and back.
  With real work arrays, laid out so that the index summed over is the
  last and the vectors are long, the same arithmetic went 2.2 times
  faster up and 2.7 down on one thread. The step across is still
  complex times complex on the level arrays as they are.

**The million-unknown sphere, a fourth time,** at the default weight,
setup and products both by the kernels:

| | Prototype 7 (NumPy matvec) | Now |
|---|---|---|
| Operator set up | 138 s | 136 s |
| Near inverse built | 68 s | 63 s |
| Solve, 70 iterations | 1 114 s | 49.1 s |
| One iteration | 15.9 s | 0.70 s |
| The three together | 1 320 s | 248 s |
| Product against 16 exact rows | 2.0e-4 | 2.0e-4 |
| Against Mie, rms and backscatter | 1.9e-3, +0.015 dB | 1.9e-3, +0.015 dB |

Of the solve's 49.1 s the far pass is 29.8 (across 8.9, up 6.2, down
5.3, aggregate 5.0, test 4.4), the near matrix 6.0, the near inverse
6.5, and GMRES's own arithmetic, the orthogonalisation, 6.8.

* **Twenty-three times, and the same answer.** The residual, the error
  against Mie and the error against the exact rows are what they were.
* **The solve is a fifth of the run.** Of the 248 s the near matrix is
  103, the near inverse 63, the solve 49 and the leaf patterns 24. A
  million unknowns, from mesh to current, in a little over four
  minutes, where the morning of 2026-12-11 it was over an hour.
* **Memory.** The operator is counted at 7.74 GB where it was 7.52: the
  leaf boxes' patterns on the stored rule are now counted among the
  level arrays (0.22 GB; they were there before, uncounted). With the
  near inverse it is 10.8 GB.

**Two pools of threads.** The first solves through the kernels were
far slower than their products: at 17 280 unknowns an iteration took
0.107 s where the two products alone take 0.008. GMRES orthogonalises
through the BLAS, which has threads of its own, and those, once woken,
stay in the way for 50 to 100 ms after a call: a product of 7 ms
started within 10 ms of one BLAS call takes 85 ms, started 50 ms after
it 33 ms, and from 100 ms on what it takes anyway. That is when the
kernels' threads run the next product.
`krylov.gmres` now holds the BLAS to one thread while it iterates on an
operator that says it brings its own threads (`blas_threads`, which the
operator sets when the kernels apply it). An iteration of the solve, in
seconds:

| Across | Unknowns | Iterations | The two products alone | BLAS on 12 threads | BLAS on one |
|---|---|---|---|---|---|
| 4 lambda | 17 280 | 26 | 0.0079 | 0.1070 | 0.0093 |
| 8 | 69 120 | 33 | 0.0366 | 0.1249 | 0.0400 |
| 16 | 276 480 | 49 | 0.1387 | 0.2184 | 0.1713 |

* **Eleven times at the small end, a quarter at 276 480 unknowns,** and
  1 % at a million (49.6 s for 49.1), where a product is long against
  the time the BLAS's threads linger. It was found by solving a small sphere through the
  large-run script: the timings of bare products above could not show
  it, and the validators check values, not times.
* **One thread costs the BLAS nothing here.** The orthogonalisation is
  a pass over the basis, held by memory either way: its share of the
  solve went down with it (6.8 s for 7.1 at a million unknowns).
* **A loop of one's own has the same trap.** Anything that calls a
  threaded BLAS between two products through the kernels pays it;
  `threads.blas(1)` round the loop is the cure. The validator checks
  that the solver does this and puts back what was there.

**Not done.**

* The near inverse's build (63 s) and the leaf patterns (24 s): both
  still NumPy and SciPy, and now a third of the run between them.
  (Compiled since: prototype 9.)
* The products on a device. On the host half of an iteration is held
  by memory bandwidth, and what a device would make of that has not
  been measured. What an iteration reads (the patterns and the two
  sparse matrices) is 9.6 GB at a million unknowns, most of this
  device's 12, so beyond that size it would have to be streamed.
* The sparse products in block form. The rows of a box share one list
  of columns, so the list could be read once for the box and not once
  for each row: a third less memory read in the two steps that are
  held by it.
* The step across on real arrays, as the resampling now is.
* An FFT for the top of a very deep tree. The route by parity costs
  two and a half to three times the FFT route's multiply-adds at every
  level, and for each box that grows as the cube of the order. Up to
  the 8-wavelength boxes of this sphere it costs nothing (measured
  2026-12-12, `studies/apply.py`, part 6): on one thread SciPy's FFTs
  alone take 0.55 s for the step up, more than the kernels' whole step
  by parity (0.46 s), and more at every level but the top one, where
  they are 0.05 s of the parity step's 0.08. On rings of 18 to 116
  samples the transforms cost as much as the matrices they save. One
  or two levels further up, at tens of millions of unknowns, an FFT
  for those levels would pay. FFTW is GPL and stays out; FFTPACK and
  pocketfft are permissively licensed and would do. (Done since, with
  a transform of the kernels' own: prototype 12.)
* GMRES's own arithmetic, a seventh of the solve, is NumPy on the BLAS.
* A BLAS other than OpenBLAS. `threads.blas` can only ask OpenBLAS
  for one thread; with another (MKL, Accelerate) the BLAS's own thread
  setting would have to be given from outside, and none has been
  tried.
* Other compilers and other machines, as for prototype 7.

### 9. The rest of the setup compiled

Added 2026-12-12. After prototype 8 the near inverse's build and the
leaf patterns were a third of a run: 63 s and 24 s of 248 at a million
unknowns, in SciPy and NumPy on a pool of threads.

* **Build:** both as compiled kernels, the Python code staying as the
  reference and the fallback.
* **Measure:** the kernels against the Python code in value and in
  time; by threads; the million-unknown sphere again.
* **Depends on:** prototypes 7 and 8, whose library and loader these
  join.

#### Result (2026-12-12)

*Ruled (2026-12-12): compile the near inverse's build and the leaf
patterns next.* `src/setup.f90` and `src/setup.inc`, in the library
`make` already builds, one body compiled for single and for double;
`kernels.patterns` and `kernels.near_inverse` on the Python side;
`Tree.layout` gives both the layout of the near matrix. They are used
where the kernels are (`compiled=`, `GLINT_KERNELS`). Gated by
`validation/validate_setup.py`, measured in `studies/setup.py`, parts
7 and 8, and part 6 again.

* **The leaf patterns.** A pattern is a sum over a function's two
  triangles of phases at the rule's points, one for each direction. A
  triangle's phases are the same for each of its functions that lie in
  one box, and for the turned function a CFIE row receives with. NumPy
  made them again each time; the kernel makes them once for a triangle
  and a box, box by box. Its patterns are NumPy's to 6e-16 on four
  bodies, on the leaf rule and a coarser one and with two triangle
  rules.
* **The near inverse.** The time was not where it looked. Of the Python
  build's 14.3 s at 276 480 unknowns, SciPy's solves are 26.5 s of one
  core's time and gathering each group from the sparse matrix 6.7 s
  more, the gathering in Python, one thread at a time: the pool of
  eight threads got the work of 2.3 cores out of six. So the
  factorisation is left to LAPACK and the rest is compiled. The kernel
  gathers a group, has `zgesv` solve it and writes the columns straight
  where the transposed matrix has them, the groups shared among its
  threads. LAPACK is SciPy's own copy, reached through the pointer
  SciPy exports for compiled callers (`kernels.lapack_gesv`): nothing
  is linked, and where the pointer is not to be had the Python build is
  used. The result is the Python build's exactly, the same LAPACK on
  the same numbers.
* **A third less memory.** Boxes touch each other or not, so the
  inverse's pattern is the near matrix's. The Python build made the
  transpose with index arrays of its own; the kernel's matrix uses the
  near matrix's. One earlier gate changed with this:
  `validate_precond.py` held the inverse to as much memory as the near
  matrix, and now holds it to its values plus whatever index arrays it
  keeps of its own, in either build.

**Python against the kernels,** the sphere on the CFIE, single
precision, in seconds; NumPy and SciPy on a pool of eight threads, the
kernels on twelve.

| Across | Unknowns | Patterns, NumPy | Kernels | Faster by | Near inverse, SciPy | Kernels | Faster by | Its memory, before and now |
|---|---|---|---|---|---|---|---|---|
| 4 lambda | 17 280 | 0.48 | 0.02 | 28 | 0.92 | 0.20 | 4.6 | 0.05, 0.03 GB |
| 8 | 69 120 | 1.52 | 0.06 | 23 | 3.67 | 0.73 | 5.0 | 0.19, 0.13 GB |
| 16 | 276 480 | 6.08 | 0.25 | 24 | 14.39 | 2.74 | 5.3 | 0.76, 0.51 GB |

**By threads,** at 276 480 unknowns: the patterns in 1.41 s on one,
0.78 on two, 0.29 on six and 0.26 on twelve; the near inverse in 15.0,
7.7, 3.0 and 2.7 s. The same patterns and the same inverse, bit for
bit, on all four.

* **One thread of the kernel builds the inverse as fast as the Python
  build's pool of eight** (15.0 s for 14.4), and six cores give five
  times that.

**The million-unknown sphere, a fifth time,** everything by the
kernels:

| | Prototype 8 | Now |
|---|---|---|
| Leaf patterns | 24 s | 1.1 s |
| Near matrix | 103 s | 103 s |
| Operator set up | 136 s | 114 s |
| Near inverse built | 63 s | 11 s |
| Solve, 70 iterations | 49 s | 50 s |
| The three together | 248 s | 175 s |
| Memory: operator, near inverse | 7.74 and 3.05 GB | 7.74 and 2.03 GB |
| Product against 16 exact rows | 2.0e-4 | 2.0e-4 |
| Against Mie, rms and backscatter | 1.9e-3, +0.015 dB | 1.9e-3, +0.015 dB |

* **The near matrix is three fifths of a run** (103 s of 175: the near
  pairs 63, the fill 37), the solve 50 s, and the near inverse 11. The
  rest of the operator's setup, about 10 s, is the tree and the
  translators, still NumPy.
* **Under three minutes from mesh to current** for a million unknowns
  on six cores, in 9.8 GB.

**Not done.**

* The near matrix again: it is what a run now spends its time on.
* The tree and the translators, 10 s at a million unknowns.
* The other preconditioners: the inverse thinned by cells (`limit=`)
  and the block diagonal are built in Python as before.
* Factorising the groups in single precision. It would be faster, and
  it is not known what it does to the preconditioner where the mesh is
  fine and the groups are badly conditioned.
* Another SciPy. The pointer to LAPACK is taken from
  `scipy.linalg.cython_lapack` and checked against the signature
  expected (SciPy 1.16 here); a SciPy that does not hand it out means
  the Python build, not a failure.
* Other compilers and other machines, as for prototypes 7 and 8.

### 10. At scale

Added 2026-12-12. With setup and solve compiled (prototypes 7 to 9) a
million unknowns take three minutes, and nothing had been measured
beyond that: the plan's main risk, the iteration count on open bodies,
stood where prototype 4 left it at 482 000 unknowns.

* **Build:** nothing in the solver. A study that runs the two bodies of
  the earlier prototypes as large as the machine takes them and records
  time and memory at each stage.
* **Measure:** the half cylinder (open, EFIE) at 64 wavelengths and a
  sphere (CFIE) as large as fits; what limits the next size.
* **Depends on:** prototypes 4, 6 and 7 to 9.

#### Result (2026-12-12)

*Ruled (2026-12-12): take the working example to full scale before
building more.* `studies/scale.py`; the defaults throughout (default
rules, quarter-wavelength leaves, single precision, near inverse,
GMRES to 1e-4). The machine has 62 GB, about 43 free; each run was
held to 36 or 38 GB.

| | Half cylinder, 32 | Half cylinder, 64 | Sphere, 32 | Sphere, 48 |
|---|---|---|---|---|
| Unknowns | 482 057 | 1 927 955 | 1 105 920 | 2 488 320 |
| Operator set up | 38 s | 147 s | 120 s | 264 s |
| Near inverse built | 2.9 s | 12 s | 11 s | 25 s |
| Held by the solver | 3.07 GB | 12.4 GB | 9.77 GB | 22.0 GB |
| for each unknown | 6.4 kB | 6.4 kB | 8.8 kB | 8.8 kB |
| Highest during setup | 4.2 GB | 16.6 GB | 13.5 GB | 30.2 GB |
| Iterations | 108, 109, 96 | 171, 177, 156 | 70 | 83 |
| One solve | 36 s | 258 s | 51 s | 162 s |
| GMRES basis | 0.8 GB | 5.3 GB | 1.3 GB | 3.3 GB |
| Check | +0.01 dB from physical optics | +0.00 dB | 1.9e-3 from Mie | 2.1e-3 from Mie |

The half cylinder's three counts are for the oblique wave in its two
polarisations and the wave at the bulge; its check is the bulge's
backscatter against k a h^2. The sphere's backscatter is +0.015 and
+0.011 dB from Mie. The half cylinder at 32 wavelengths is prototype
4's largest case run again: the same counts and the same backscatter,
with the operator in 38 s for 808, the preconditioner in 2.9 s for 63
and a solve in 36 s for 482.

Where a solve's time went:

| | Far pass | Near matrix | Near inverse | GMRES itself |
|---|---|---|---|---|
| Half cylinder, 64 (258 s) | 151 s | 21 s | 24 s | 61 s |
| Sphere, 48 (162 s) | 101 s | 18 s | 20 s | 22 s |

* **It holds at two million unknowns and more.** Operator and
  preconditioner are ready in 159 s for the half cylinder at 64
  wavelengths and 289 s for the sphere at 48, and the answers are right
  where there is something to hold them to.
* **On the open body the count keeps growing, and now it is the cost.**
  21, 32, 48, 71, 108, 171 from 2 to 64 wavelengths: 1.5 times for each
  doubling, 1.58 for the last. A solve takes 7 times longer for 4 times
  the unknowns, and at 64 wavelengths one solve is longer than the
  whole setup (258 s against 159). Every further right-hand side, an
  angle of a monostatic sweep, costs that again.
* **GMRES itself is a quarter of that solve,** 61 s of 258: it
  orthogonalises against every vector so far, so its share grows with
  the count, and its basis is 5.3 GB, 43 % on top of what the solver
  holds.
* **A plain restart takes the basis away and costs little**
  (`scale.py restart`, the oblique wave):

  | | 32 wavelengths | | 64 wavelengths | | |
  |---|---|---|---|---|---|
  | | Iterations | Basis | Iterations | Time | Basis |
  | Full GMRES | 108 | 0.84 GB | 171 | 257 s | 5.31 GB |
  | Restart every 100 | 110 | 0.78 GB | 173 | 235 s | 3.12 GB |
  | every 50 | 111 | 0.39 GB | 180 | 239 s | 1.57 GB |
  | every 30 | 112 | 0.24 GB | 184 | 235 s | 0.96 GB |
  | every 20 | 115 | 0.16 GB | 192 | 245 s | 0.65 GB |

  The convergence is steady, so little is lost with the vectors thrown
  away: 8 % more iterations at a restart of 30 for a fifth of the
  memory. Nothing cleverer (deflation, recycling) is needed for that.
  It gives memory and not time, 235 s for 257: the products added take
  back most of what the shorter orthogonalisation saves. The time of a
  solve is the count times the product, and only fewer iterations or a
  cheaper product change it. This was measured by calling
  `krylov.gmres` cycle by cycle; the solver itself has no restart yet.
* **What 1e-4 means on the current.** Two solutions at that residual,
  full and restarted, differ by 2e-4 to 1e-3 in the current at 64
  wavelengths.
* **Memory is what stops this machine,** in two ways. The solver holds
  6.4 kB an unknown on the EFIE and 8.8 on the CFIE. And setting up
  needs up to three quarters more for a while (30.2 GB for 17.4 on the
  sphere): the blocks of all near pairs exist at once before the fill
  places them. A sphere at 64 wavelengths would hold 39 GB and peak
  near 54.
* **The closed body on the CFIE is not the problem:** 70 iterations at
  32 wavelengths, 83 at 48, at the default weight of 0.8.
* **The resampling without an FFT begins to show.** With a seventh
  level the step from order 104 to 196 is the dearest level of the pass
  up, 0.06 to 0.07 s of its 0.21 to 0.25 (`scale.py steps`). One more
  level and an FFT for the top is worth having (prototype 8).

**What it says to do next.** In this order:

1. A restart in `krylov.gmres`, default about 30: small, and it makes
   the solve's memory flat.
2. The cost of a solve on open bodies, which is now the count times the
   product: fewer iterations (a preconditioner that reaches further
   than the near matrix, or an inner solve on a cheaper, looser
   operator) and, for a sweep over angle, carrying work from one
   right-hand side to the next.
3. The setup's peak: placing the near pairs' blocks box by box as they
   are made.

Junctions and the near matrix's speed are not what limits anything
measured here.

**Not done.**

* Anything larger: 43 GB free does not hold the half cylinder at 128
  wavelengths (about 50 GB held) or the sphere at 64.
* A check against exact rows at these sizes (`dense.rows` needs more
  memory than was free beside the solver).
* The half cylinder's oblique waves have no reference at this size;
  only the bulge has (physical optics).

### 11. GMRES restarted, and what the near inverse leaves undone

Added 2026-12-13. *Ruled (2026-12-13): start with the GMRES restart,*
which SuperPEEC also uses; and say why the preconditioner is thought
not to reach far enough.

* **Build:** a restart in `krylov.gmres`.
* **Measure:** what a restart costs, body by body; and where the
  iterations that remain with the near inverse come from.
* **Depends on:** prototypes 4 and 10.

#### Result (2026-12-13)

**The restart.** `krylov.gmres(restart=k)` keeps `k + 1` vectors: after
`k` iterations the iterate is formed, the basis dropped, and the
iteration begun again from the residual. With the preconditioner on the
right that residual is the true one and is a combination of the cycle's
own basis, so a restart costs no product. Nothing is carried across a
restart. `restart=None` is full GMRES as before, to the bit, and is what
`krylov.gmres` does unless told; the studies say so where they count
iterations, since they measure the operator and the preconditioner.
`Operator.solve` restarts every 50 (`mlfmm.RESTART`): 51 vectors,
0.8 kB an unknown beside the 6.4 to 8.8 the operator and preconditioner
hold.

Iterations to 1e-4 (`studies/restart.py`; near inverse unless marked):

| Body | Unknowns | Full | 100 | 50 | 30 | 20 | 10 |
|---|---|---|---|---|---|---|---|
| Half cylinder, 16 wavelengths | 120 069 | 71 | 71 | 71 | 72 | 72 | 75 |
| Half cylinder, 64 (prototype 10) | 1 927 955 | 171 | 173 | 180 | 184 | 192 | |
| Plate, 16 | 76 480 | 54 | 54 | 54 | 54 | 55 | 56 |
| Open box, 8 | 95 840 | 158 | 166 | 175 | 195 | 216 | 233 |
| Pole, 160 long | 48 090 | 174 | 180 | 199 | 201 | 204 | 211 |
| Sphere, 16, CFIE | 276 480 | 49 | 49 | 49 | 49 | 50 | 52 |
| Sphere, 8, EFIE | 69 120 | 200 | 219 | 247 | 313 | 477 | over 1000 |
| Half cylinder, 4, no preconditioner | 7 457 | 246 | 268 | 295 | 326 | 364 | 485 |

* **Where the iteration is easy a restart is nearly free.** Open bodies
  with the near inverse and the sphere on the CFIE: nothing to 5 % at a
  cycle of 100, up to 14 % at 50, up to 23 % at 30.
* **Where it is hard a short cycle stalls.** The sphere on the EFIE,
  with its interior resonances, takes a quarter more at 50, half as
  many again at 30, and has not converged in 1000 at 10. And with no
  preconditioner on a mesh graded down to a slot (the half cylinder of
  `validate_detail.py`) a cycle of 50 does not converge in 1500 where
  full GMRES takes 422 and 638. That is SuperPEEC's experience of short cycles. It is why the
  default is 50 and not 30, and it is the case for carrying something
  across a restart, which is not built.
* **It buys memory, not time** (prototype 10): 235 s for 257 at 64
  wavelengths.

**Checks.** `validate_krylov.py`, eight gates: a cycle longer than the
solve changes nothing, to the bit; restarted solves converge to the
solution and report the true residual; the residual never rises; the
residual a cycle hands to the next is the true one (1e-12); `maxit`
counts all cycles; preconditioned and flexible; a cycle of `k` holds
`k + 1` vectors and a handful; and `Operator.solve(restart=10)` on the
half cylinder. Baseline with the kernels 23 passed (one,
`validate_detail`, after its unpreconditioned solves were told to use
full GMRES); in NumPy 19 passed, 4 skipped (device, kernels, matvec,
setup), none failed.

**Why the near inverse does not reach far enough**
(`studies/reach.py`). Column j of the near inverse M is a current on
the group of j (its leaf box and the boxes touching it) that gives the
tested field 1 at function j and 0 at the other functions of the group.
Outside the group nothing is asked of it; what it radiates there is
column j of Z M - I, and that is all GMRES has left to do.

* **Column by column M is very nearly the inverse.** 98 % of the square
  of an exact column of the inverse lies within a quarter wavelength of
  its function. M's column differs from it by 2.3 % of that square: 0.4
  within a quarter wavelength, 0.9 at the edge of the group, and 1.0
  beyond half a wavelength, which is everything the exact column has
  there: 0.2 to 0.3 % in each octave of distance, a tail falling as
  1/distance.
* **What a column leaves undone is small and does not grow with the
  body.** The mean of |Z M e_j - e_j|^2 is 0.111, 0.115, 0.123 at 8, 16
  and 32 wavelengths, two thirds of it within a wavelength and 0.007 to
  0.010 in each octave beyond, while the count goes 48, 71, 108.
* **For a wave it is large.** Applied once to the field of a plane wave
  on a flat plate, M is wrong by 0.7 of the field at normal incidence
  and by 1 to 3.3 towards grazing, where a single column is wrong by
  0.34. Small leaks add in phase under a field that is coherent across
  the body. Towards grazing the error grows with the plate (2.2 at 8
  wavelengths, 3.3 at 16) and so does the count (54 at the normal, 76
  at grazing, at 16 wavelengths).
* **Reach sets the count.** Half cylinder, iterations by leaf size (the
  group reaches one box beyond a function's own):

  | Across | Leaf 0.25 | 0.5 | 1 wavelength |
  |---|---|---|---|
  | 4 wavelengths | 32 | 18 | |
  | 8 | 48 | 26 | 14 |
  | 16 | 71 | 40 | 18 |
  | 32 | 108 | 68 | |
  | Held, an unknown | 6.3 kB | 18.9 kB | 70.8 kB |
  | Leak of a column | 0.115 | 0.057 | 0.026 |

  At one size, twice the reach nearly halves the count, as it halves
  the leak. At one reach the count grows as the size to the power of
  about 0.6. Twice the reach helps a wave near the normal (0.69 wrong
  to 0.46) and hardly one at grazing (3.3 to 3.0).
* **As sparse entries reach is too dear.** Three to four times the
  memory for each doubling, and the sparse products of every iteration
  grow with it, so the time saved is less than the count saved (the
  time was not measured). What would pay is the reach without the
  entries: the far part of the inverse is weak and smooth, as the far
  part of the matrix is. No design for that is proposed here.

**The pole, and the FFT again.** The 160-wavelength pole takes a second
an iteration at 48 000 unknowns. Its far pass is 0.97 s, 0.94 s of it
the passes up and down and nearly all of that the two steps at the top,
to orders 375 and 730 (`scale.py steps pole 160`), where resampling by
parity costs as the cube of the order. A long thin body has the top
levels of a body of tens of millions of unknowns: the FFT for the top
of the tree (prototype 8, not done) is worth having for these now.
(Built: prototype 12.)

**Not done.**

* Anything carried across a restart (SuperPEEC's augmentation,
  deflation); a basis held in single precision; a basis on disk.
* A preconditioner with more reach. What is measured here is what reach
  is worth and what it costs as sparse entries, not a design.
* The leak and the columns on a body other than the half cylinder and
  the plate.

### 12. An FFT for the upper levels

Added 2026-12-13. Prototype 8 left the top of a deep tree to the
resampling by parity and said what that would come to. Prototype 11 met
the case: on the 160-wavelength pole the two steps at the top were nine
tenths of the far pass.

* **Build:** the steps up and down between the upper levels with an FFT
  round the rings, in the kernels; the lower levels as they were.
* **Measure:** one step on both routes, by order and by threads; the
  pole, the half cylinder at 64 wavelengths and the sphere at 48.
* **Depends on:** prototype 8.

**What is built** (`glint_fft_up_*`, `glint_fft_down_*` in
`src/matvec.inc`; `Resampler.fft_tables`, `smooth_order` and
`FFT_ORDER` in `src/mlfmm.py`). It is the linear map `Resampler.up` is,
done as the white paper's three steps, with four things added:

* **The count.** By parity a child of `ts` rings taken to a parent of
  `td` costs 2 ts td (ts + td) multiply-adds for each component. With
  the rings transformed, the matrix in theta is applied to the modes,
  of which there are 2 ts: 2 ts^2 td.
* **Mirrored rings.** The rings of a Gauss-Legendre rule lie in pairs
  mirrored in the equator, and the matrix in theta takes a mirrored
  pair to a mirrored pair. Applied to the sum and to the difference of
  each pair it is two matrices of half the size each way: ts^2 td, a
  sixth of the count by parity where the parent's order is twice the
  child's. Exact, like the rest.
* **A transform of the kernels' own.** The kernels are built with
  gfortran and nothing else, and the transform had to be called from
  their threads, so it is written there: mixed radix, passes for 4, 2,
  3, 5 and 7 and one for any other odd prime, sixteen rings at once
  (eight in double precision) so that the compiler makes vector
  instructions of each butterfly. A
  prime such as 197 (the rings of order 196 have 394 samples) costs as
  its square, so the levels an FFT step is between have their orders
  raised to the next whose rings factor into 2, 3, 5 and 7: 196 to 199,
  375 to 377, 730 to 734; 1.3 % on average from order 200 to 1000, 6 %
  at most. The operator does this whether or not the kernels are
  there, so it does not depend on how it is applied.
* **Threads inside a box.** The parity kernels share the boxes of a
  level among the threads. At the top of a tree there are fewer boxes
  than threads, so these share the rings and modes of one box.

The matrix in theta is applied as a tuned matrix product is, on blocks
that stay in the nearest cache. A first version without the blocks ran
at half the speed at the top, and one written with array expressions,
which the compiler made nothing of, at a tenth.

**Held to NumPy.** `validate_matvec.py`, five new gates: the two
kernels against `Resampler.up` and `.down` on random patterns, 24 pairs
of rules and precisions with odd and even numbers of rings and ring
lengths that factor and that do not (9e-16 in double, 2.9e-7 in
single); `smooth_order`; the operator with every step by FFT, level by
level (1.2e-15), the far part (6e-14) and the product (4e-15), and in
single precision no further from double than NumPy is; orders raised
only where an FFT step is, and the product no further from the oracle
for it (2.6e-4 both); one thread and twelve bit for bit, and a solve
that is NumPy's. Baseline with the kernels 23 passed, none skipped; in
NumPy 19 passed, 4 skipped (device, kernels, matvec, setup), none
failed.

**One step** (`studies/topfft.py threads`), seconds for one child box
going up; coming down is the same within a tenth. Random patterns,
four children to a parent, enough boxes to keep every thread busy on
the parity route except in the last row (8 children, 2 parents). The
parity kernels are those of the time; prototype 13 made them faster and
has these ratios again.

| Orders (parity) | Orders (FFT) | Parity, 1 thread | FFT, 1 | Parity, 12 threads | FFT, 12 | Parity / FFT, 12 |
|---|---|---|---|---|---|---|
| 20 to 33 | 20 to 34 | 1.5e-5 | 1.8e-5 | 2.9e-6 | 1.2e-5 | 0.25 |
| 33 to 57 | 34 to 59 | 5.0e-5 | 4.7e-5 | 1.3e-5 | 2.2e-5 | 0.56 |
| 57 to 104 | 59 to 104 | 3.0e-4 | 1.6e-4 | 6.7e-5 | 4.9e-5 | 1.35 |
| 104 to 196 | 104 to 199 | 1.8e-3 | 5.9e-4 | 5.4e-4 | 1.5e-4 | 3.5 |
| 196 to 375 | 199 to 377 | 1.4e-2 | 2.9e-3 | 4.2e-3 | 6.7e-4 | 6.2 |
| 375 to 730 | 377 to 734 | 9.7e-2 | 1.6e-2 | 5.4e-2 | 4.1e-3 | 12.9 |

* **From the order of an 8-wavelength box up the FFT route is the
  faster,** and more so at every level: a sixth of the time on one
  thread at the top, as the count says.
* **At the top the threads double that.** By parity the step from 375
  to 730 takes 97, 50, 51, 56 and 54 ms a box on 1, 2, 3, 6 and 12
  threads, since two parents are all there is to share; by FFT 16.2,
  8.4, 6.2, 3.6 and 4.1.
* **Below order 57 it loses on twelve threads,** where on one thread it
  is level from 33: a small box is not worth sharing among threads.
* **Where the line is.** A step from order 57 is 1.3 times faster by
  FFT, from 80 it is 2.3 times, from 104 3.5. On the sphere below, an
  FFT from order 57 made that step 0.010 s faster and the step across
  0.010 s slower, on the level whose order it raised from 57 to 59. So
  the FFT starts at order 80 (`FFT_ORDER`), where a step alone is
  twice as fast. No whole body was measured with a level between
  orders 59 and 104.

**The pole,** 160 wavelengths long, 48 060 unknowns, nine levels; the
FFT takes the three steps at the top.

| | Far pass | Up | Across | Down | Solve, 174 iterations | An iteration | 16 exact rows | Backscatter |
|---|---|---|---|---|---|---|---|---|
| By parity | 0.958 s | 0.317 | 0.018 | 0.616 | 168.7 s | 0.970 s | 1.2e-4 | -36.58 dBsm |
| FFT | 0.114 s | 0.045 | 0.017 | 0.045 | 29.1 s | 0.167 s | 1.2e-4 | -36.58 dBsm |

The step at the top, six boxes into three, went from 0.237 s up and
0.450 s down to 0.027 and 0.026. The two currents are 1.4e-5 apart.

**The two surfaces,** where only the top step is by FFT (from order
104; 112 and 128 boxes below it):

| | Unknowns | Far pass, parity | Far pass, FFT | Top step, parity | Top step, FFT |
|---|---|---|---|---|---|
| Half cylinder, 64 wavelengths | 1 927 955 | 0.845 s | 0.751 s | 0.061 s | 0.019 s |
| Sphere, 48 | 2 488 320 | 1.163 s | 1.062 s | 0.066 s | 0.020 s |

The half cylinder solved with it: 171 and 156 iterations for the
oblique wave and the wave at the bulge, as by parity; 250.6 s and 228.2
s where they took 258 and 232; -11.96 and +28.70 dBsm, as before, the
second +0.00 dB from physical optics; the product 3.6e-4 from 16 exact
rows.

* **The pole is what it was for:** the far pass 8.4 times faster, a
  solve 5.8 times, 29 s for 169.
* **On a surface of two million unknowns it is 9 to 11 % of the far
  pass and 2 to 3 % of a solve.** There is one step for it to take.
  Each further level would add a step that by parity is the dearest of
  the pass.
* **The raised orders change nothing that can be seen.** The far
  products of the two operators are 5e-6 to 6e-6 apart, which is single
  precision's rounding; the product is as far from exact rows; counts
  and returns are the same.
* **What is left in a box.** At the top the matrix in theta is half
  the time (8.6 ms of 16.4, at 49e9 multiply-adds a second on one
  core), the transforms under a fifth, and the rest is turning samples
  over between rings and lanes and the shift to the parent's centre,
  which at that size is held by memory. Six cores give four and a half
  times one, and the hardware threads nothing.

**Not done.**

* The mirrored rings in the parity kernels. Their matrices in theta
  would halve the same way at every level; not built, not measured.
  (Built: prototype 13.)
* The boxes shared among the threads where an FFT level has many, as
  the parity kernels do. On one thread the step from order 57 is 1.9
  times faster by FFT and on twelve 1.3.
* More samples round a ring in place of a higher order. It would leave
  the order, the rings in theta and the translator alone; the parity
  kernels assume rings of twice as many samples as there are rings.
* Modes that are nothing near the poles. A mode of high azimuthal
  number is negligible on the rings near the poles, so the matrix in
  theta could leave those out, about half of it; that would be exact
  to a tolerance and not to rounding.
* The shift to the parent's centre, which streams eight octants' worth
  of factors through memory (69 MB at order 734).
* A device.

### 13. Mirrored rings in the parity kernels

Added 2026-12-13. Prototype 12 took the rings of the grid in mirrored
pairs through the matrix in theta, in the FFT kernels, and left the
parity kernels as they were. Those take every step below a
16-wavelength parent box, which on a surface of two million unknowns
is all but one.

* **Build:** the same pairs in `glint_up_*` and `glint_down_*`.
* **Measure:** one step, the kernels before and after in turn; the far
  pass on the sphere at 48 wavelengths and the half cylinder at 64; a
  solve; the two routes against each other again.
* **Depends on:** prototypes 8 and 12.

**What is built** (`fold_theta`, `fold_pair` and `place` in
`src/matvec.inc`). Nothing the kernels are given has changed: they
fold the matrix in theta themselves, once a call, and
`Resampler.tables` now refuses rules whose rings are not mirrored.

* **The count.** A child of `ts` rings taken to a parent of `td` cost
  2 ts^2 td multiply-adds in phi and 2 ts td^2 in theta for each
  component. With the sum and the difference of each mirrored pair of
  rings carried separately the step in theta is ts td^2, and the step
  in phi is what it was: ts td (2 ts + td), a third less where the
  parent's order is twice the child's.
* **Where the rings are folded.** The kernel already turns its work
  arrays over between the two steps. It now puts each ring's image
  behind the first half of the rule as it does so, in the order of
  their rings, so that folding the rings before the step in theta, and
  taking sums and differences back to rings after it, is each one pass
  over two runs of memory.
* **The last columns of a sum.** The kernels' sums take four columns of
  a matrix at a time and took what was left one by one. The folded
  matrices have half the columns (5 and 4 for the 9 rings of a leaf
  box), so what is left is more of a call: the last one to three are now
  taken together. Alone that is 0 to 12 % of a step, most at the lift
  from the stored rule.

Two earlier versions were correct and are not kept. Folding as the
child is read and unfolding as the parent is written puts a ring and
its image in one loop with four streams to write; the compiler made
vectors of two numbers of it, and going up it was slower than no fold
at all below an 8-wavelength parent. Folding inside the loops that turn
the arrays over, with a sign for sum or difference, made the one going
down five times slower.

**Held to NumPy.** `validate_matvec.py`, two new gates: the two parity
kernels against `Resampler.up` and `.down` on boxes of random
patterns, shifted and not, added and set, 34 pairs of rules and
precisions with odd and even numbers of rings in every combination,
rules of one ring and of two, equal rules and a finer to a coarser
(4e-15 in double, 2.4e-7 in single); and rules that are not mirrored
are refused by both routes. The gates that were there hold the
operator through these kernels as before: every level 1.8e-15, the far
part 8e-14, one thread and twelve bit for bit. Baseline with the
kernels 23 passed, none skipped; in NumPy 19 passed, 4 skipped (device,
kernels, matvec, setup), none failed.

**One step** (`studies/mirror.py steps`), microseconds for one child
box, up and down. Random patterns, four children to a parent, the lift
one to one. "Before" is the library as it was built this morning, kept
beside the new one; the two were timed in turn in one process, the best
of 40, since the desktop was in use.

| Orders | Before, 1 thread | Folded, 1 thread | Ratio | Before, 12 threads | Folded, 12 threads | Ratio |
|---|---|---|---|---|---|---|
| lift 6 to 8 | 1.12, 0.87 | 0.88, 0.84 | 0.78, 0.96 | 0.184, 0.142 | 0.159, 0.139 | 0.86, 0.98 |
| 8 to 13 | 1.97, 1.76 | 1.78, 1.57 | 0.90, 0.89 | 0.327, 0.285 | 0.305, 0.256 | 0.93, 0.90 |
| 13 to 20 | 5.48, 4.12 | 4.49, 3.83 | 0.82, 0.93 | 1.02, 0.81 | 0.85, 0.73 | 0.83, 0.90 |
| 20 to 33 | 15.1, 13.3 | 12.5, 11.2 | 0.83, 0.84 | 2.53, 2.28 | 2.18, 1.94 | 0.86, 0.85 |
| 33 to 57 | 52.5, 53.8 | 43.7, 37.0 | 0.83, 0.69 | 11.2, 10.3 | 8.1, 8.0 | 0.73, 0.78 |
| 57 to 104 | 308, 310 | 221, 225 | 0.72, 0.73 | 58.9, 59.7 | 43.1, 41.3 | 0.73, 0.69 |

**Where a box's time goes,** one thread, microseconds for a child going
up, the two kernels with a clock round each part. The step in theta
has the folding in it.

| Orders | | Split | Phi | Turn | Theta | Join |
|---|---|---|---|---|---|---|
| 8 to 13 | before | 0.16 | 0.63 | 0.16 | 0.74 | 0.28 |
| | folded | 0.20 | 0.59 | 0.16 | 0.61 | 0.32 |
| 33 to 57 | before | 1.88 | 16.3 | 1.52 | 31.4 | 3.90 |
| | folded | 1.87 | 15.6 | 1.63 | 18.2 | 3.89 |
| 57 to 104 | before | 5.37 | 98.9 | 4.73 | 185.8 | 16.2 |
| | folded | 5.39 | 96.2 | 5.00 | 97.7 | 16.0 |

**The far pass,** the two libraries in turn on one operator
(twelve threads):

| | Unknowns | Far pass, before | Folded | Up and down by parity, before | Folded | Ratio |
|---|---|---|---|---|---|---|
| Sphere, 48 wavelengths | 2 488 320 | 1.084 s | 1.034 s | 0.212, 0.191 s | 0.179, 0.161 s | 0.84, 0.84 |
| Half cylinder, 64 | 1 927 955 | 0.807 s | 0.737 s | 0.169, 0.155 s | 0.145, 0.128 s | 0.86, 0.83 |

Step by step on the sphere the ratios are those of the table above:
0.95 and 0.99 at the lift, 0.94 and 0.90 from order 8, then 0.82 and
0.92, 0.87 and 0.84, 0.72 and 0.74, 0.73 and 0.69. The two far
products differ by 7e-6 and 9e-6, single precision's rounding, as the
two routes' do.

**A solve.** The half cylinder at 64 wavelengths: 171 and 156
iterations, -11.96 and +28.70 dBsm, the second +0.00 dB from physical
optics, the product 3.6e-4 from 16 exact rows, all as before. It took
265.7 and 229.8 s where this morning's took 250.6 and 228.2, which
measures the desktop and not the kernels: the near product, the
inverse and GMRES, none of them touched, were up to 6 % slower too.

**Against the FFT route again** (`studies/topfft.py steps` and
`between`, twelve threads, the best of three runs). One child box going
up:

| Orders | By parity | FFT | Parity / FFT | Was |
|---|---|---|---|---|
| 33 to 57 | 9.3e-6 s | 2.2e-5 s | 0.42 | 0.56 |
| 57 to 104 | 5.0e-5 | 5.3e-5 | 0.95 | 1.35 |
| 104 to 196 | 3.9e-4 | 1.7e-4 | 2.3 | 3.5 |
| 196 to 375 | 3.2e-3 | 7.0e-4 | 4.5 | 6.2 |
| 375 to 730 | 4.3e-2 | 4.1e-3 | 10 | 12.9 |

Between the orders of the 4- and the 8-wavelength boxes the ratio is
0.8 from order 57, 0.9 to 1.2 from 64 and from 71, 1.2 to 1.4 from 80,
1.5 to 1.7 from 90 and 1.9 to 2.4 from 104. `FFT_ORDER` stays at 80.
With every step by parity the far pass is now 1.062 s on the sphere
and 0.760 s on the half cylinder (1.163 and 0.845 before), and with
the FFT at the top 1.018 and 0.734; on the pole 0.524 s by parity
(0.958 before: its top step coming down went from 0.450 s to 0.150)
and 0.112 by FFT.

* **On twelve threads, a quarter to 30 % off a step to a 4- or
  8-wavelength parent and a tenth to a sixth off the steps below.**
  The passes up and down a surface of two million unknowns take 0.84
  of what they did.
* **That is 5 % of a far pass,** and less of a solve: too little for
  one solve on a desktop in use to show.
* **The count said a third.** The fold halves the step in theta where
  that is most of a box's time: 186 microseconds of 311 at the
  largest, 98 folded. Between the smallest boxes the step in theta was
  0.74 of 1.97 and takes 0.61 folded, not 0.37: a call there adds five
  or four columns of 56 numbers, and what a call costs beside its
  arithmetic does not halve. The step in phi is now about as large as
  the step in theta at every size.
* **The FFT route starts winning later.** The two routes are level
  from order 64 to 71 where they were at 57, and at the top of the
  pole the FFT is ten times faster where it was thirteen. On a surface
  of two million unknowns the FFT's one step is now 3 to 4 % of the
  far pass (it was 9 to 11).

**Not done.**

* The same pairs round the rings. A pattern's part that is even in phi
  and its part that is odd are carried separately by the matrix in
  phi as the sums and differences of mirrored rings are by the one in
  theta. That would halve the step in phi too: ts td (ts + td), half
  of what the parity route started with. Each azimuthal parity then
  splits in two parts of unequal size, with the samples at phi = 0 and
  at a quarter turn on their own; not built.
* The short sums of the lowest levels. Two fifths of the parity
  kernels' time on a surface is in the lift and the step above it,
  where the two matrix steps run at about half the rate they reach on
  large boxes: 15e9 multiply-adds a second in phi and 12e9 in theta on
  one core from order 8, 25e9 to 34e9 from orders 33 and 57. The FFT
  kernels apply their matrix in theta as a blocked matrix product; the
  parity kernels do not. (Built: prototype 14.)

### 14. The parity kernels' matrix steps in blocks

Added 2026-12-13. Prototype 13 left the two matrix steps of the parity
kernels as sums of columns, one call for each sum, and found that
between the smallest boxes half of a call was something other than
arithmetic.

* **Build:** both steps as matrix products taken in blocks, in
  `glint_up_*` and `glint_down_*`.
* **Measure:** one step, the kernels before and after in turn, in both
  precisions; where a box's time goes; the far pass on the sphere at 48
  wavelengths and the half cylinder at 64; a solve; the two routes
  against each other again, and where `FFT_ORDER` belongs.
* **Depends on:** prototypes 8, 12 and 13.

**What is built** (`wide`, `narrow`, `pack_phi` and `pack_theta` in
`src/matvec.inc`; the routine that added columns to one sum is gone).
Nothing the kernels are given has changed.

* **A block.** Four sums at once, each of 16 numbers in single
  precision and 8 in double: eight vectors of sums that stay in the
  processor's registers while the columns go through them. A column is
  read once for the four sums, and a sum is written once.
* **Which way the vectors run.** Both steps now run their vectors
  along the parent's half ring. In phi the columns are the matrix's,
  and what multiplies them is one ring of the child, four numbers at a
  time (real and imaginary parts of the two components). In theta the
  columns are the rings and what multiplies them is four rows of the
  matrix. What the step in phi writes is what the step in theta reads,
  and what that writes is laid out as the parent is. The kernels used
  to read the child into an array turned on its side and turn the work
  over again between the steps; both passes are gone. Coming down it
  is the same in reverse: theta along the parent's half ring, phi
  along the child's.
* **Where the rings are folded.** Going up, on the child as it is
  read: the step in phi does the same to every ring, so the sums and
  differences of mirrored rings can be taken before it, on the smaller
  array. Coming down, the child's rings are taken back after the step
  in phi for the same reason.
* **Padding.** A half ring is made up to a whole number of vectors (9
  samples to 16, 14 to 16, 21 to 24, 34 to 40, 58 to 64, 105 to 112 in
  single precision) and the rings to a whole number of fours. Going up
  the kernels do 1.1 to 1.8 times the multiply-adds the step in phi
  needs and 1.1 to 2.4 times in theta; the worst is the lift from the
  stored rule, a parent's half ring of 9.

**Two things about the compiler** decided how the block is written.
Both were found by timing the block alone and reading the machine
code.

* With the loop over a block's rows written as one loop, gfortran
  unrolls the loop over the columns into it (unroll-and-jam, which
  `-O3` turns on), runs out of its sixteen registers and keeps the
  sums in memory: half the speed. Written as two loops of one vector
  each, it does not.
* A loop of four, which is a vector of doubles, is unrolled away
  before the compiler looks for vectors, and it then finds them along
  the columns: a quarter to a seventh of the speed, in double
  precision only. The two loops are marked not to be unrolled.

The second was caught late. The first version agreed with NumPy on
every pair of rules in both precisions, and in double it took 2.1 to
3.6 times as long as the kernels it replaced. A check against NumPy's
numbers does not see that; it showed when double precision was timed.

**Held to NumPy.** `validate_matvec.py` as it stood: the two parity
kernels against `Resampler.up` and `.down` on 34 pairs of rules and
precisions (4.3e-15 in double, 2.4e-7 in single), every level 1.8e-15,
the far part 8e-14, one thread and twelve bit for bit. Baseline with
the kernels 23 passed, none skipped; in NumPy 19 passed, 4 skipped
(device, kernels, matvec, setup), none failed.

**One step** (`studies/blocks.py steps`), microseconds for one child
box, up and down, single precision. "Before" is the library of
prototype 13, kept beside the new one; the two were timed in turn in
one process, the best of 40.

| Orders | Before, 1 thread | In blocks, 1 thread | Ratio | Before, 12 threads | In blocks, 12 threads | Ratio |
|---|---|---|---|---|---|---|
| lift 6 to 8 | 0.83, 0.77 | 0.79, 0.61 | 0.95, 0.79 | 0.162, 0.142 | 0.157, 0.138 | 0.97, 0.97 |
| 8 to 13 | 1.70, 1.44 | 1.13, 1.13 | 0.66, 0.78 | 0.312, 0.257 | 0.215, 0.208 | 0.69, 0.81 |
| 13 to 20 | 4.44, 3.91 | 2.93, 2.48 | 0.66, 0.63 | 0.76, 0.65 | 0.56, 0.47 | 0.73, 0.72 |
| 20 to 33 | 11.4, 11.0 | 8.6, 8.2 | 0.76, 0.74 | 2.24, 1.91 | 1.66, 1.52 | 0.74, 0.80 |
| 33 to 57 | 44.4, 37.7 | 29.2, 30.0 | 0.66, 0.79 | 8.0, 7.9 | 5.7, 5.8 | 0.71, 0.74 |
| 57 to 104 | 238, 227 | 129, 137 | 0.54, 0.60 | 43.5, 41.7 | 23.9, 23.6 | 0.55, 0.56 |

In double precision the ratios are 0.99 and 0.85, 0.82 and 0.89, 0.72
and 0.75, 0.81 and 0.84, 0.63 and 0.63, 0.58 and 0.59 on one thread,
and 1.01 and 1.01, 0.78 and 0.98, 0.82 and 0.89, 0.78 and 0.77, 0.63
and 0.65, 0.61 and 0.56 on twelve.

**Where a box's time goes,** one thread, microseconds for a child
going up, the two sources with a clock round each part. The step in
theta has the folding in it.

| Orders | | Split | Phi | Turn | Theta | Join |
|---|---|---|---|---|---|---|
| lift 6 to 8 | in blocks | 0.11 | 0.18 | | 0.27 | 0.15 |
| 8 to 13 | before | 0.14 | 0.63 | 0.16 | 0.61 | 0.32 |
| | in blocks | 0.12 | 0.25 | | 0.47 | 0.40 |
| 33 to 57 | before | 1.88 | 17.8 | 1.55 | 15.7 | 3.85 |
| | in blocks | 1.44 | 10.5 | | 12.8 | 4.75 |
| 57 to 104 | before | 5.37 | 106.5 | 4.91 | 96.1 | 18.4 |
| | in blocks | 4.23 | 54.3 | | 57.9 | 18.2 |

From order 57 the two steps do 3.0e6 and 2.8e6 multiply-adds for a
box, padding and all, at 56e9 and 53e9 a second on one core; the old
ones did the 2.8e6 and 2.6e6 that are needed at 27e9. From order 8
they do 10 368 and 9 216 at 41e9 and 26e9, where the old did 9 072 and
7 056 at 14e9 and 12e9.

**The far pass,** the two libraries in turn on one operator
(twelve threads):

| | Unknowns | Far pass, before | In blocks | Up and down by parity, before | In blocks | Ratio |
|---|---|---|---|---|---|---|
| Sphere, 48 wavelengths | 2 488 320 | 1.066 s | 0.977 s | 0.182, 0.164 s | 0.136, 0.128 s | 0.75, 0.78 |
| Half cylinder, 64 | 1 927 955 | 0.763 s | 0.676 s | 0.141, 0.127 s | 0.105, 0.098 s | 0.74, 0.77 |

Step by step on the sphere: 0.99 and 0.99 at the lift, 0.71 and 0.83
from order 8, then 0.72 and 0.74, 0.78 and 0.79, 0.71 and 0.72, 0.56
and 0.56. The two far products differ by 5e-6, single precision's
rounding.

**A solve.** The half cylinder at 64 wavelengths: 171 and 156
iterations, -11.96 and +28.70 dBsm, the second +0.00 dB from physical
optics, the product 3.6e-4 from 16 exact rows, all as before.

| | Solve | Far part | Near | Inverse | GMRES |
|---|---|---|---|---|---|
| Oblique wave, prototype 13 | 265.7 s | 155.9 | 21.4 | 24.8 | 63.6 |
| Oblique wave, in blocks | 240.5 s | 129.3 | 21.9 | 25.4 | 63.9 |
| Wave at the bulge, prototype 13 | 229.8 s | 133.2 | 20.0 | 22.2 | 54.4 |
| Wave at the bulge, in blocks | 213.8 s | 117.8 | 20.0 | 22.2 | 53.8 |

**Against the FFT route again** (`studies/blocks.py routes`), the time
of a step by parity over its time by FFT, up and down. Twelve threads:
three runs. One thread: one run.

| Orders | Twelve threads | One thread | Twelve threads, prototype 13 |
|---|---|---|---|
| 57 to 104 | 0.35 to 0.38 | 0.93, 0.95 | 0.8 |
| 64 to 118 | 0.37 to 0.57 | 0.77, 0.87 | 0.9 to 1.1 |
| 80 to 146 | 0.50 to 0.62 | 1.13, 1.13 | 1.2 to 1.4 |
| 90 to 165 | 0.59 to 0.75 | 1.20, 1.05 | 1.5 to 1.7 |
| 104 to 196 | 0.83 to 1.09 | 1.13, 1.03 | 1.9 to 2.4 |
| 118 to 222 | 1.14 to 1.39 | 1.06, 1.06 | |
| 196 to 375 | 1.57 to 1.85 | 1.68, 1.73 | 4.5 |
| 375 to 730 | 2.26 to 4.82 | 1.94, 2.02 | 10 |

`FFT_ORDER` is now 104, where it was 80: on twelve threads the route
by parity is the faster one below that order and the two are level at
it. The FFT kernels were not touched and take what they took (the two
libraries in turn: 6.7e-5 and 6.6e-5 s for a box from order 57,
9.7e-4 and 8.9e-4 from 196). With the usual levels a body takes the
same routes as before, since none of those lies between orders 80 and
103. With every step by parity the far pass is 0.977 s on the sphere
and 0.679 s on the half cylinder, and as it is made by default, with
the FFT at the top, 0.959 and 0.699: the one step the FFT takes there
is level by either route. On the pole it is 0.263 s by parity (0.524
before) and 0.129 by FFT.

* **A step takes 0.55 to 0.8 of what it took** in single precision, on
  one thread and on twelve, and least at the largest boxes. The passes
  up and down a surface of two million unknowns take three quarters of
  what they did, the far pass 8 to 11 % less, and the far part of a
  solve 12 to 17 % less.
* **The lift does not gain on twelve threads.** On one it takes 0.95
  and 0.79; on twelve 0.88 and 0.83 with 1 024 boxes and 0.97 to 1.01
  with 16 384 and more. That points at memory (on the sphere the lift
  reads 250 MB and writes 413 MB in 0.030 s) and is not shown further.
  It is also where the padding is worst.
* **What the blocks buy depends on the box.** Between the largest, a
  block of columns stays in the nearest cache for every sum it goes
  into, where each sum used to read all the columns again, and the two
  steps run at twice the rate. Between the smallest there are about as
  many calls as before (50 for a box from order 8, where there were
  56), but a call takes half the time and does more: 14 ns for 576
  multiply-adds in phi where it was 22 ns for 324.
* **Not every part gained.** Coming down from order 33 the step in
  theta takes 14.1 microseconds where it took 11.8: the old sums were
  long there and ran at 39e9 multiply-adds a second already, and the
  blocks do 1.3 times the arithmetic needed. The step as a whole takes
  0.79. Writing the parent takes a quarter longer between the smallest
  boxes (0.32 to 0.40 microseconds), since it now puts complex numbers
  together from real and imaginary parts held apart.
* **The matrix steps are now little over half of a small box's time**
  (0.72 of 1.29 microseconds from order 8). The rest is reading the
  child and writing the parent.
* **The FFT route has less left to do.** On a surface of two million
  unknowns its one step gains nothing that can be measured. On the
  pole it halves the far pass, where it took a fifth of the time
  before.

**A first look at a device** (`studies/device_tree.py`; asked while
this was built). The six steps the parity kernels take on the sphere,
as plain matrix products through CuPy on the RTX 4070 SUPER, with
random numbers in arrays of the right shapes:

| | Six steps going up |
|---|---|
| Kernels, twelve threads | 0.136 s |
| Device, the two matrix products of each step | 0.036 s |
| Device, with the shift and the sum to the parents as array operations | 0.107 s |

The device's products are the full matrices, without parities or
mirrored rings: twice the multiply-adds, at 3e11 to 3e12 a second. The
leaf level, 250 MB, crosses to the device or back in 0.010 s from
page-locked memory and 0.018 to 0.019 s from ordinary memory. The
level arrays
come to about 1 GB each way at this size, so the tree would fit on the
device beside nothing else of the problem: the leaf patterns and the
near matrix, which are what filled its memory in prototype 8's
estimate, could stay on the host. Nothing of glint ran on the device
for this, and the step across, a third of the far pass, was not
tried.

**Not done.**

* The tree on a device: the steps up, across and down there, the leaf
  steps and the near matrix on the host. The look above says the
  products of the resampling would be about four times faster there,
  and that the shift and the sum to the parents need a kernel of their
  own to keep that; the step across is not measured. (Built:
  prototype 15.)
* The padding. A block of four rings with one ring in it is computed
  whole, and a half ring of 9 samples as 16. A block for a ring or two
  left over, and the last samples of a half ring taken some other way,
  would bring the lift and the steps from orders 20 and 33 nearer the
  count.
* The passes round the matrix steps, which are half of a small box's
  time: reading the child, folding, and writing the parent with its
  shift.
* The FFT kernels' matrix in theta. It is the older block (`micro`),
  written before either of the compiler's habits above was known, and
  runs at 49e9 multiply-adds a second where `wide` alone reaches 56e9.
  Not tried.
* The same pairs round the rings, as in prototype 13.

### 15. The tree of the far pass on a device

Added 2026-12-13, after prototype 14's first look. Ruled then: the
tree on the device, the leaf steps and the near matrix on the host.

* **Build:** the steps up, across and down on a CUDA device, between
  the two leaf steps, taking what fits in the device's memory.
* **Measure:** the step across first; the device's steps by part; a far
  pass on the sphere at 48 wavelengths, the half cylinder at 64 and the
  pole, host and device in turn; the device held to less memory; double
  precision; a solve.
* **Depends on:** prototypes 8 and 14.

**What is built** (`src/devtree.py`, used through
`mlfmm.Operator(device_tree=)`; nothing the kernels do has changed).

* **The step across** is one kernel: a thread for each direction of
  each box sums over the box's far pairs, the two components together.
* **The steps up and down** go by parity, as the kernels' do, with the
  two matrix steps given to the device's BLAS: for each parity one
  product with the matrix in phi and one with the matrix in theta. The
  level is laid out with the rings outermost and the samples round a
  ring innermost, which is the one layout both products take as they
  are, the first from the right and the second from the left, so
  nothing is turned over between them. A kernel before them takes the
  two halves of every ring to sum and difference; a kernel after them
  puts the parities together, shifts and sums a parent's children.
  The rings are not taken in mirrored pairs and there is no FFT route:
  on the device the passes over memory cost more than the arithmetic.
* **What crosses.** The host aggregates onto the stored rule, and that
  array, 250 MB for the sphere, goes to the device from page-locked
  memory; the lift to the leaf rule, the tree and the way back to the
  stored rule are done there, and what the leaf boxes received comes
  back the same way.
* **Memory.** The device holds the level arrays, the translators, the
  pair lists and one array to work in (the arena). It is given
  `megabytes`, or six tenths of what is free, and takes the tree from
  the lowest level that fits: the stored rule, the leaves, or a level
  above, with the kernels keeping what is below. The steps go through
  the arena in batches if a level does not fit in it at once.
* **When it is used.** When nothing is said and a device is there, in
  either precision; `GLINT_GPU=0` or `device_tree=False` keeps the
  tree on the host. It needs the kernels. The studies that measure the
  kernels, and `validate_matvec.py`, now say `device_tree=False`.

**Held to NumPy.** `validation/validate_devtree.py`, eight checks: the
three steps against the kernels' on random boxes (6e-16 in double,
4e-7 in single); what every box radiates and receives on three bodies
with the device taking the tree from every level it can, 21 trees
(1.8e-15, the far part 8e-14); single precision no further from double
than NumPy's; small trees; the device held to less memory (batches,
then fewer levels, then nothing); the whole product; a solve (the
same 20 iterations, the current 7e-14 apart). There are four
baselines now. As the suite runs by default, with the kernels and the
tree on the device, 24 passed and none skipped. With `GLINT_GPU=0`,
the kernels alone, 22 passed and 2 skipped (device, devtree). In NumPy
19 passed and 5 skipped (device, devtree, kernels, matvec, setup).
With `GLINT_KERNELS=0`, a device and no kernels, 20 passed and 4
skipped (devtree, kernels, matvec, setup). None failed.

**The step across,** which was measured first (`studies/device_far.py
across sphere 48`):

| Level, order | Boxes | Pairs | Kernels, 12 threads | Device | Ratio |
|---|---|---|---|---|---|
| 0, 8 | 159 308 | 6 960 060 | 0.0892 s | 0.0100 s | 8.9 |
| 1, 13 | 41 792 | 1 921 560 | 0.0678 | 0.0070 | 9.7 |
| 2, 20 | 10 640 | 501 696 | 0.0374 | 0.0041 | 9.0 |
| 3, 33 | 2 600 | 121 440 | 0.0303 | 0.0025 | 12 |
| 4, 57 | 632 | 28 176 | 0.0454 | 0.0018 | 26 |
| 5, 104 | 128 | 5 568 | 0.0430 | 0.0018 | 24 |
| 6, 199 | 26 | 386 | 0.0214 | 0.0006 | 38 |
| all | | | 0.335 | 0.028 | 12 |

The two results agree to 3e-8 to 6e-8.

**The steps up and down** on the device, all seven of the sphere's:
0.037 and 0.042 s, where the kernels take 0.162 and 0.153. From order
8, the largest: the kernel before the products 0.0020 s, the product
in phi 0.0024, in theta 0.0040, the kernel after 0.0029.

**One far pass,** the tree with the kernels and on the device, in turn
on one operator:

| | Unknowns | Host | Device | On the device |
|---|---|---|---|---|
| Sphere, 48 wavelengths | 2 488 320 | 0.960 s | 0.402 s | 4.51 GB |
| Half cylinder, 64 | 1 927 955 | 0.622 s | 0.275 s | 3.56 GB |
| Pole, 160 | 48 060 | 0.149 s | 0.015 s | 0.53 GB |

| Sphere, by step | Aggregate | Up | Across | Down | Test |
|---|---|---|---|---|---|
| Host | 0.158 s | 0.145 | 0.343 | 0.142 | 0.172 |
| Device | 0.126 s | 0.046 | 0.028 | 0.050 | 0.151 |

On the host "aggregate" and "test" have the lift from the stored rule
and back in them; on the device those are in "up" and "down", with
0.0105 s to send the leaf level and 0.0106 to bring it back. The far
products of the two are 7e-6 and 9e-6 apart on the surfaces and 2.5e-5
on the pole, where against the same operator in double precision the
host's is 3.0e-5 off and the device's 2.3e-5.

**Held to less memory,** the sphere. Left to itself the device is given
6.4 GB and uses 4.51, the arena 1.64 of it.

| Megabytes | The device takes the tree from | Far pass | Host, same run |
|---|---|---|---|
| 3 000 | the stored rule, arena 0.13 GB | 0.389 s | 0.946 s |
| 2 000 | level 1 (order 13) | 0.547 | 0.901 |
| 1 000 | level 2 (order 20) | 0.616 | 0.924 |
| 500 | level 4 (order 57) | 0.717 | 0.893 |
| 200 | the top level alone | 0.888 | 0.922 |

**Double precision.** This card's products take seven to forty times
as long in double as in single, and the seven steps up and down then
take 0.347 and 0.374 s on the device.

| | Unknowns | Host | Device | Up and down, host | Device | Across, host | Device |
|---|---|---|---|---|---|---|---|
| Sphere, 32 wavelengths | 1 105 920 | 0.827 s | 0.595 s | 0.108, 0.101 | 0.147, 0.160 | 0.345 | 0.073 |
| Pole, 160 | 48 060 | 0.233 s | 0.197 s | 0.093, 0.090 | 0.093, 0.092 | 0.037 | 0.001 |

**A solve.** The half cylinder at 64 wavelengths, the same operator
with its tree on the host and on the device:

| | Iterations | Solve | Far part | Near | Inverse | GMRES | Backscatter |
|---|---|---|---|---|---|---|---|
| Oblique wave, host | 171 | 240.7 s | 128.5 | 21.9 | 26.2 | 64.0 | -11.96 dBsm |
| Oblique wave, device | 171 | 161.9 s | 51.0 | 21.9 | 25.1 | 63.9 | -11.96 |
| Wave at the bulge, host | 156 | 242.1 s | 145.5 | 20.0 | 22.3 | 54.3 | +28.70 |
| Wave at the bulge, device | 156 | 140.9 s | 45.6 | 19.8 | 21.9 | 53.6 | +28.70 |

The currents of the two differ by 2e-5. The host's solve for the wave
at the bulge was disturbed: its steps up and down read half as long
again as in the solve before it, and the same solve took 213.8 s with
117.8 in the far part earlier the same day (prototype 14).

* **The step across is twelve times faster on the device,** and it was
  a third of the far pass: every box gathers the patterns of some
  forty-five others.
* **Up and down are four times faster.** Half of that time is the two
  products and most of the rest the two kernels round them.
* **A far pass takes 0.40 s for 0.96 on the sphere and 0.28 for 0.62
  on the half cylinder,** and a tenth on the pole. Two thirds of what
  is left on a surface is the two leaf steps on the host.
* **A solve of two million unknowns takes 162 s for 241.** The far
  part is 51 s of it. The orthogonalisation of GMRES is now the
  largest part, 64 s, with the near inverse 25 and the near matrix 22.
* **Three gigabytes hold the tree of 2.5 million unknowns** at full
  speed. Below that the gain goes down with the levels the device can
  take: three fifths of it at 2 GB, a third at 500 MB.
* **In double precision the step across carries it.** The steps up and
  down are slower on this card than on the host, and the far pass is
  still 0.60 s for 0.83 on the sphere and 0.20 for 0.23 on the pole.

**Not done.**

* The leaf steps on the device. They are two thirds of the far pass
  now, 0.28 s on the sphere, and read the patterns: 3.9 GB at 2.5
  million unknowns in single precision, and as much again for the
  patterns the CFIE rows receive with, which with the tree is more than
  this card has.
* Streaming the lower levels. With too little memory for a level the
  device leaves it to the host whole. It could take a level's step
  across in pieces, with what the level received kept on the host.
* The memory itself: both arrays of every level are kept on the device
  for the whole pass, where what a level radiates is not needed once
  its step across and its step up are done.
* The rings in mirrored pairs on the device, which would halve the
  product in theta: a sixth of the steps up and down in single
  precision and a quarter in double.
* The orthogonalisation of GMRES, on the host or on the device. It is
  the largest part of a long solve now.
* A device other than the one RTX 4070 SUPER, and any that is not
  NVIDIA's.

### 16. Junctions

Added 2026-12-14. Asked after prototype 15: what basis would let three
surfaces meet along an edge; then, to build it.

* **Build:** functions for a mesh edge shared by three or more
  triangles; what is closed, and which equation tests what, on a mesh
  that has such edges; in the oracle, the fast operator and the kernels.
* **Measure:** cases with a known answer in the oracle (a fin in a
  plane of symmetry, a wall inside a closed box); the fast operator
  against the oracle; ribbed plates and a box with a fin at size.
* **Depends on:** prototypes 1, 3, 6, 7 and 9.

**The basis.** An RWG function keeps the current's component across
its edge continuous, so that no charge gathers on the line. Where `c`
triangles share an edge the same condition is that what flows into the
edge from all of them sums to zero: `c` half functions, one condition,
`c - 1` unknowns. No new shape of function is needed: the edge gets
`c - 1` ordinary RWG functions, each on two of its triangles. The
triangles are put in a row and each neighbouring two are a function.
Any pairs that link all `c` span the same currents, and the EFIE's
answer does not depend on the choice (measured: 3.5e-15).

**What is built.**

* **The basis** (`surfmesh.RWG`). Junction edges are taken, with
  `c - 1` functions each, numbered together. The table from a
  triangle's edge to its function, which had one entry, is now a short
  list (`tri_fun`, `tri_sign`, shaped `(nt, 3, slots)` with `slots` 1,
  or 2 on a mesh with a junction): a triangle in the middle of a row is
  T- of one function and T+ of the next.
* **Closed and open** (`TriMesh.components`, `inward`, `orient`). With
  junctions "every edge has two triangles" no longer says what is
  closed. A triangle is closed when exactly one of its two sides faces
  an enclosed space. The sides of the triangles are followed round
  every edge, from each triangle to the next one round it, which sorts
  them into the surfaces that bound each region of space; one that
  encloses its region has negative volume seen from it. The skin of a
  body with a fin is closed and the fin is not; a wall inside a box is
  not either. The pieces of a mesh are its closed triangles joined
  through shared edges and its open ones joined likewise, so a body
  with two fins is three pieces. `orient()` turns every closed triangle
  away from the space behind it. On a mesh without junctions all of
  this is what it was.
* **The row at a junction is ordered by piece,** then by triangle
  number. Two triangles of one piece then have a function between them,
  which can take the piece's equation, and one function joins each
  piece to the next.
* **The equation** (`formulation.Formulation`). The CFIE is still asked
  for piece by piece. A function that joins a CFIE piece to another has
  a triangle on each and is an EFIE row: the MFIE is not valid on its
  open half, and the two halves of a row cannot be weighed differently,
  because the EFIE's charge term is tested with the divergence of the
  whole function. So the weight is each testing function's own, and a
  triangle of the body at the junction has rows of both kinds. The
  assemblies went by a weight for each test triangle; they go by
  function now (`Formulation.weight`).
* **The oracle** (`dense.assemble`, `dense.rows`, the Gram matrix, the
  plane wave, `RWG.current_at`) reads the list.
* **The fast operator.** Two kernels read the table and were rewritten
  for the list: `glint_fill`, which shares the blocks of the triangle
  pairs out to the near matrix, and the leaf patterns. Where a
  triangle's rows differ in kind `glint_fill` keeps the EFIE's and the
  MFIE's blocks apart and gives each row its own weight; everywhere
  else the blocks are combined before they are shared out, as before.
  The NumPy code does the same. The tree, the device's part and the
  preconditioner do not see the basis and are unchanged.
* **Meshes.** `surfmesh.weld` makes one surface of several meshes whose
  vertices coincide where they meet, and `surfmesh.placed` moves a mesh
  rigidly (a plate stood up as a fin). A conforming mesh from Gmsh needs
  neither: `BooleanFragments` gives the shared edges, and
  `read_msh(...).orient()` is taken as it comes.
* **The library says which form of arguments it has**
  (`glint_interface`). `kernels.py` leaves a library built from older
  sources alone, with a warning to run `make`.

**Meshes without junctions give what they gave.** The near matrix, the
leaf patterns and the product on a box with a plate over it (1321
unknowns; EFIE and CFIE, NumPy and the kernels, both precisions) are
the same to the last bit as before this prototype, and so are the
oracle's EFIE matrix and the right-hand side. The oracle's CFIE matrix
moved by 2e-16: its rows are now weighted after the columns are
combined. Finding what is closed costs a little: the basis of a sphere
of 1.2 million unknowns is built in 0.9 s where it took 0.5.

**Held to account.** `validation/validate_junction.py`, fourteen gates
on the NumPy code. The mesh and the basis: `weld`; what is closed on
seven shapes (a plate with a fin, two plates crossed, a box with a fin,
with a wall inside, with a baffle inside and with an open tube on it,
and two boxes with a face in common); `orient()` from meshes with half
their triangles flipped; that the functions are independent and no
charge gathers on any edge; which rows get which equation. The oracle:
the fin in a plane of symmetry, the same current with the triangles
renumbered, the far field against the right-hand side, power,
reciprocity, the wall inside a box, the CFIE through the box's cavity
resonance, single rows. The fast operator against the oracle, for the
EFIE on a plate with a fin and the CFIE on a box with one: the near
matrix (1e-16 and 3e-16), the product (4.2e-4 where the plate alone has
3.8e-4), a solve. `validate_junction_kernels.py`, six gates on five bodies: the
kernels' near matrix, patterns, near inverse and product against
NumPy's (1.5e-15, 3.5e-16, to the last bit, 5.1e-15), one thread
against twelve, and a solve with everything as it comes (the same 25
and 16 iterations, the currents 9e-14 apart). Two validators got a
gate each: `validate_msh_import.py` has Gmsh mesh a fin on a plate and
a fin on a box and takes them as they come (the pieces as they should
be, the backscatter within 0.22 dB of the structured mesh's under
three waves), and `validate_device.py` makes the near matrix of two
junction meshes through the device (8e-16 from the host's).
`validate_mesh.py` no longer expects a junction to be refused.

The four baselines: as the suite runs by default, the kernels with the
tree on the device, 26 passed and none skipped. With `GLINT_GPU=0` 24
passed and 2 skipped (device, devtree). In NumPy 20 passed and 6
skipped (device, devtree, junction_kernels, kernels, matvec, setup).
With `GLINT_KERNELS=0` 21 passed and 5 skipped (devtree,
junction_kernels, kernels, matvec, setup). None failed. The two gates
added last were run afterwards in all four, those two validators
alone, and passed wherever they run; the default baseline was then run
once more as a whole, and again 26 passed.

**In the oracle** (`studies/junction.py fin`, `wall`).

A plate one wavelength square with a fin half a wavelength high on its
centre line, 425 unknowns of which 20 are on the 10 junction edges.
"Not joined" is the same mesh without the functions that join fin and
plate.

| Wave | Fin's current, of the largest | Joined | Not joined | Plate alone |
|---|---|---|---|---|
| From above, E across the fin | 2.0e-9 | -20.16 dBsm | -20.16 | -20.16 |
| Oblique in the fin's plane, E across | 3.0e-9 | -32.70 | -32.70 | -32.70 |
| From above, E along the foot | 1.0 | -29.12 | -28.07 | -20.16 |
| Oblique, E partly up the fin | 1.0 | -29.03 | -28.25 | -26.16 |

For the first two waves the fin lies in a plane of symmetry: it should
carry nothing, and the plate's current is the plate's alone to 6e-10
and 7e-10. For the other two the currents joined and not joined are
39 % and 89 % apart.

A box 0.78 wavelengths on a side with a wall across its inside. The
box shields its inside, so the wall should carry nothing.

| Cells a side | Unknowns | Wall's rms current, of the outside's | Within a cell of the rim | The rest | Outside, against the box alone | Backscatter | Box alone |
|---|---|---|---|---|---|---|---|
| 8 | 1360 | 1.0e-2 | 1.3e-2 | 7.1e-3 | 3.6e-3 | -33.454 dBsm | -33.454 |
| 12 | 3048 | 7.6e-3 | 1.3e-2 | 1.8e-3 | 2.1e-3 | -33.463 | -33.463 |
| 16 | 5408 | 1.8e-3 | 3.2e-3 | 9.7e-4 | 6.7e-4 | -33.467 | -33.467 |

The CFIE on a box with a fin, 0.78 wavelengths and 8 cells a side: the
current is 3.9e-2 from the EFIE's, where the plain box's two are 4.1e-2
apart, and the backscatter 0.025 dB. Swept through the box's first
cavity resonance the EFIE's condition number runs from 34 to 315 and
the CFIE's from 32 to 37.

**In the fast solver** (`studies/junction.py ribs`, `rows`, `box`):
single precision, quarter-wavelength leaves, the kernels, the tree on
the device, solved to 1e-4 with the near inverse.

A flat plate with three ribs a wavelength high, against the plate
alone, under four waves:

| | 8 wavelengths, alone | With ribs | 16 wavelengths, alone | With ribs |
|---|---|---|---|---|
| Unknowns | 19 040 | 26 210 | 76 480 | 90 850 |
| On junction edges | | 480 | | 960 |
| Operator and near inverse | 1.5 s | 2.3 s | 5.7 s | 7.1 s |
| Memory an unknown | 5.6 kB | 6.3 | 5.7 | 6.1 |
| Iterations | 38 to 41 | 45 to 55 | 54 to 58 | 59 to 75 |
| A solve | 0.3 to 0.5 s | 0.5 to 0.7 | 1.6 | 2.0 to 2.5 |

The product's error row by row on the plate of 4 wavelengths with its
ribs (8290 unknowns, the whole exact matrix), as a fraction of the rms
row: 6.4e-4 for the 240 rows on the junction edges; for the others
3.8e-4 to 8.8e-4 by how far the row's edge is from a rib's foot;
4.9e-4 for all together.

A closed box with a fin a wavelength high on its lid, with the EFIE
everywhere and with the CFIE on the box, and the box alone:

| | 4 wavelengths, with the fin | Alone | 8 wavelengths, with the fin | Alone |
|---|---|---|---|---|
| Unknowns | 29 990 | 28 800 | 117 590 | 115 200 |
| On junction edges, and joining | 80, 40 | | 160, 80 | |
| EFIE: iterations, solve | 118, 1.8 s | 117, 1.3 s | 319, 14.2 s | 313, 13.3 s |
| CFIE on the box | 28, 0.4 s | 24, 0.3 s | 35, 1.5 s | 28, 1.1 s |
| The two currents apart | 2.3e-2 | 2.4e-2 | 1.8e-2 | 1.9e-2 |
| Their far fields round a circle | 2.6e-3 | 2.6e-3 | 2.0e-3 | 2.0e-3 |

* **A fin in a plane of symmetry carries nothing,** to nine digits, and
  leaves the plate's current as it was: the functions across the
  junction do not leak.
* **Joining matters.** Where the wave drives the fin, the backscatter
  is a decibel from that of the same fin standing on the plate not
  joined to it, and the current is 39 % to 89 % different.
* **A wall inside a closed box carries the mesh's error and no more:**
  a hundredth of the outside's current at 8 cells a side and under a
  fifth of that at 16, most of it within a cell of the rim. The outside
  does not know the wall is there.
* **The fast operator is as accurate on junction rows as on the rows
  round them.** The differences from row to row are the place's in its
  leaf box.
* **Ribs cost little:** 4 to 17 iterations more on 38 to 58, and about
  half a kilobyte an unknown.
* **The CFIE does its work on a body with a fin.** With the fin and the
  joining functions on the EFIE the box at 8 wavelengths solves in 35
  iterations for the EFIE's 319, seven more than the box alone, and the
  two equations agree as closely with the fin as without it.

**Not done.**

* A pairing the CFIE's answer does not depend on. The EFIE's does not;
  the CFIE's moves when another triangle of the body is paired with the
  fin, by 7.5e-3 on the box of 0.78 wavelengths, a fifth of the
  distance between the two equations there. A joining function that
  takes both of the body's triangles equally would not, and would have
  three triangles.
* The CFIE where both sides face an enclosed space: a wall between two
  cavities, or a closed body fastened inside another by a fin. They are
  left on the EFIE, which is valid there.
* Wires, and a wire meeting a surface.
* Junctions with the detail of prototype 5: a rib on a mesh graded down
  to a slot, or a mesh finer than lambda/10 at the foot. Only
  lambda/10 was run. (The dense solver has been since, down to
  lambda/200 along the foot: the result below. The fast solver has
  not.)
* Bodies with fins beyond 118 000 unknowns, and any whose answer is
  known at size.
* A port at a junction: `excitation.DeltaGap` takes the functions it is
  given and was not tried across one. (Built since: the result below.)

#### Result (2026-12-14): the patch coupon with sheets for walls, and ports at a junction

*Asked for (2026-12-14): the patch coupon redrawn.*
`examples/patch_coupon` was made before junctions: its walls were
solids, their two faces rising from a slot cut in the ground. They are
now sheets standing on the ground, 56 junction edges round their foot
and 7 032 unknowns for 8 558, and the solid walls are kept as the check.
It is the dense solver's work (the body is 0.6 wavelengths across, the
matrix the oracle's); the tables are in the example's README.

* **Solid walls run into the sheets as they thin.** The impedance at a
  feed at 1500 MHz is 50.8 - 0.4j ohm with walls 1 mm thick, 52.5 + 0.4j
  at 0.5 mm, 53.4 + 0.9j at 0.25 mm, and 54.3 + 1.7j with sheets. A
  straight line through the last two solid ones arrives at 54.2 + 1.3j
  at no thickness, a third of an ohm from the sheets; a finer mesh
  moves either model by 1.6 ohm.
* **A junction does not want a fine mesh.** The mesh along the foot of
  the walls taken from 8 mm to 2 mm and to 1 mm (lambda/25, lambda/100
  and lambda/200; 848 of 18 409 unknowns on junction edges at the last)
  moves the impedance by 0.15 ohm and then by 0.02.
* **Short junctions.** With the walls joined to the ground at their 39
  soldered feet only, each a tab 3 mm long (lambda/67) under a wall
  that stands 1 mm clear, the junction is 39 mesh edges. The model has
  9 427 unknowns where the solid one of the same had 18 212, and the
  match moves by under a megahertz, as it did there.
* **Against the FDTD solver.** With sheets for walls, as openEMS has
  them, the two solvers put the match 1 MHz apart on both plates (1503
  and 1504 MHz, 1423 and 1424 MHz). With solid walls 1 mm thick glint
  stood 4 MHz under; a millimetre of wall is worth 3 to 4 MHz.
* **Ports at a junction.** Where three surfaces meet, the mesh edges do
  not say where a voltage gap is, so `excitation.DeltaGap` takes the
  triangles beyond the gap (`beyond=`) in place of a direction; its
  functions are those with one triangle beyond and one not, and a
  function that crosses two gaps is in both ports. Gated in
  `validation/validate_port.py`, gate 4, on a strip dipole through a
  plate that lies in its plane of symmetry, an edge of four triangles
  and three functions: with half the voltage in a gap on either side
  of the plate, each gap carries the current of the dipole alone to
  2.7e-15 and the plate carries 1.8e-14 of the dipole's current
  density; the same to 1.2e-14 after the triangles are renumbered so
  that the ports are made of other functions; and the power the gaps
  deliver is the power radiated to 9.5e-11.
* **On the coupon the place of the gap is a capacitance.** With the
  ground kept under the feed screws their feet are junctions (80
  junction edges in all), and the gap can be in the screw or in the
  ground round it. Against the gap at the edge of a hole in the ground,
  the conductance at the feed is the same to 6e-5 and the coupling
  between the feeds to 6e-4, and the susceptance is that of 66 fF and
  of 32 fF more, the same at 1485 and at 1500 MHz.

The baseline with the kernels and the device, run whole after the
change to `excitation.py` and the new gate: 26 passed, none skipped,
none failed.

Not done: any of this in the fast solver, and the array the coupon is a
cell of (about 100 000 unknowns, with four sheets meeting where its
walls cross).

### 17. STL import

Added 2026-12-14. Asked after the coupon was redrawn: an STL import
function.

* **Build:** a reader for STL files, binary and ASCII, that makes one
  surface of a file's separate facets.
* **Measure:** files written and read back, corner for corner and by
  the solution on them; files written by Gmsh; the STL files already on
  this machine, against another reader.
* **Depends on:** prototype 1 (the mesh), and 16 where surfaces meet.

**What is built** (`surfmesh.read_stl(path, scale=1.0, tol=1e-6)`).

* **One surface from separate facets.** An STL file gives every
  triangle three corners of its own and does not say which triangles
  share one. Corners that are the same to the last bit become one
  vertex, and then those within `tol` of the size of the whole do, in
  chains (`weld` does the same for meshes and now shares the code).
  The default of a millionth is above what a binary file's single
  precision resolves and far below an edge a mesh can use; `tol=0`
  merges identical corners only. Vertices are numbered as the file
  first names them and triangles keep the file's order.
* **Binary or ASCII** is told by the file's length, which a binary
  file's count of facets fixes, and not by its first word: binary files
  whose heading begins "solid" exist.
* **Facets that are not triangles of the surface.** A facet with two
  corners in one point is dropped; its neighbours meet without it. A
  facet the file has twice is kept once. A facet with a corner on the
  line between its other two (or within the tolerance of it), which CAD
  programs write where a corner of one face lies along the edge of the
  next, is taken out, and every other triangle on that line is cut in
  two at the corner, so that the surface stays whole there. (The first
  version refused such a file. One of the 39 below has two such
  facets.)
* **Units.** An STL file names none; `scale` is what one of its units
  is in metres. The tolerance is relative and does not depend on it.
* **Orientation** is the file's order of corners, not its normal
  vectors, which are not read. `orient()` follows as for any import.
* **The shape of a triangle** (`TriMesh.quality`): twice the inscribed
  circle's radius over the circumscribed one's, 1 for equilateral. With
  `edge_lengths()` and `components()` it says whether a file is a mesh
  or a tessellation.

#### Result (2026-12-14)

`validation/validate_stl_import.py`, 63 checks, with a writer of its
own; nothing in it needs Gmsh.

* **Round trip.** A sphere, a plate, a box with a fin and two plates
  through each other: from ASCII with 17 digits every corner of every
  triangle comes back to the last bit, from binary the same rounded to
  single precision, with no vertex double and with the original's
  pieces, junction edges and number of functions.
* **The solution.** The EFIE's backscatter on the mesh read back is the
  original's to 1.5e-15 from ASCII and 7.1e-8 from binary on a sphere,
  and to 6.6e-16 and 2.9e-8 on a fin on a plate, where the vertex
  numbers decide which triangles each junction function gets.
* **Tolerance.** With every corner of every facet moved on its own by
  up to 2e-7 of the size, the default joins them into the original
  surface, in millimetres and in kilometres alike; `tol=0` leaves 320
  facets with 960 vertices and no function.
* **A corner on the next triangle's edge.** A plate with one triangle
  cut at the middle of an edge, its neighbour across that edge left
  whole, and a facet without area between them: read, it is the plate
  with both cut, one surface with the plate's area exactly and its
  orientation. The same with the corner 1e-8 off the line, with two
  such corners on one edge, and at a free edge, where the facet just
  goes; with `tol=0` and the corner off the line it stays, a sliver.
* **Refusals**, each naming the file: empty, not STL, binary cut short
  or padded (also under a heading that begins "solid"), a loop of four
  corners, a file that stops inside a facet, a coordinate that is not a
  number or not finite, no facet with an area.
* **The validator can fail.** Fifteen faults were put into the reader
  one at a time (no merging within the tolerance, an absolute
  tolerance, duplicates kept, vertices sorted, the normal read as a
  corner, the scale ignored, "solid" taken to mean ASCII, loops not
  counted, non-finite numbers let through, the last facet lost, the
  corners reversed, a wrong quality; and in the cutting at a low
  corner: nothing cut, the halves the wrong way round, cuts that meet
  in one triangle); each fails it. The first run of the first twelve
  caught eleven, and the check on the tolerance was rewritten for the
  twelfth.
* **Gmsh's STL** (`validate_msh_import.py`, gate 6). One mesh of a
  sphere, 620 triangles, saved as `.msh`, ASCII STL and binary STL:
  the ASCII file gives the `.msh` file's triangles exactly and the
  binary one to 1.5e-8, in the same order.
* **The STL files on this machine**, 39 of them (23 ASCII, 16 binary,
  297 455 facets; the examples and test shapes that came with other
  programs, and one model made for printing). All are read. Read with
  `tol=0` and compared with VTK's reader, all 39 have the same
  vertices, and 38 the same area: to 4.2e-7 on the ASCII files (VTK
  keeps single precision) and exactly on the binary ones. The 39th has
  24 facets twice, kept once here, and its area is less by 6.4e-4.
  With the default tolerance five files come out with a number of
  triangles other than the file's, 108 fewer in all. One file, the one
  with the facets given twice, has triangles lying on top of each other
  where surfaces meet; it is read, and `components()` and `orient()`
  refuse it, as they refuse any such mesh.
* **Time.** A sphere of 1.0 million triangles: 2.4 s from a binary
  file of 50 MB, 11 s and 2.3 GB of memory from an ASCII one of 232 MB.
* **What those files are.** 34 of the 39 are closed surfaces as read,
  so facets joined by their corners is enough for most. As meshes they
  are another matter: the worst triangle's shape is under 0.1 in 27 of
  them and under 0.01 in 15 (1.9e-7 at the least), and the longest edge
  is 62 times the shortest in the median file. Five have no triangle
  under 0.5.

An STL file is geometry, then, and the mesh has to be made on it: the
user's remark on these results (2026-12-14: "the intention behind the
STL import usually won't be that it's fully meshed for simulation, but
rather just geometry that still requires meshing"), and prototype 18.
Gmsh's own remeshing of an STL file was tried first (`ClassifySurfaces`
at 40 degrees, `CreateGeometry`, a mesh size of a thirtieth of the
part) on eight of the files: six came back as closed meshes, two of
them with no triangle's shape under 0.29, one with 0.10 and three with
triangles under 0.005 still in them; one file was refused by Gmsh, and
one was not done in five minutes.

### 18. A mesh on a given surface

Added 2026-12-14. Asked after prototype 17: an STL file is usually
geometry that still requires meshing.

* **Build:** a mesher that takes a surface given by triangles of any
  size and shape and puts a mesh of a set edge length on it, in glint's
  own code.
* **Measure:** surfaces drawn the way CAD programs write them, with
  known area, volume, edges and corners; the solution on the new mesh
  against Mie and against structured meshes; the STL files on this
  machine, with the distance to the given surface taken by another
  program; time at size.
* **Depends on:** prototype 17 (the surface), 16 (junctions are kept).

Not Gmsh: it is GPL, and its own remeshing of an STL file gave a mesh
fit to solve on for two or three of eight files (prototype 17).

**What is built** (`remesh.remesh(mesh, h, angle=40.0, sweeps=6)`,
`src/remesh.py`; NumPy and SciPy alone).

* **The method** is the isotropic remeshing of Botsch and Kobbelt
  (2004), which works on the surface as it lies in space and needs no
  map of it onto a plane. Six times over: every edge longer than
  4/3 h is cut in two; every edge shorter than 4/5 h is drawn together
  into one of its ends; an edge between two triangles is turned to join
  their other two corners where the angles facing it add up to more
  than a half turn; and every vertex is moved toward the middle of its
  neighbours and put back onto the given surface.
* **What stays.** An edge of the given surface that turns by more than
  `angle`, a free edge and a junction are sharp; sharp edges form
  curves, curves end or bend at corners, and the triangles within the
  curves round them are a patch. A mesh edge on a curve is never
  turned, a vertex on a curve moves along it and is drawn together only
  with its neighbour on it, a corner is never moved, and a vertex
  inside a patch is put back onto that patch. The default of 40 degrees
  is above the turn CAD programs leave between the facets of a round
  face (OpenCascade's default is 0.5 rad) and below a chamfer's 45; on
  three of five CAD files tried, 40 left fewer triangles of poor shape
  than 30 (1.3 % for 3.5 %, 7.8 % for 9.9 %, 0.4 % for 0.7 %), and on
  the other two as many.
* **Put back exactly.** The nearest point of the given triangles of the
  vertex's patch, or of the given edges of its curve, and not of
  samples of them. The triangles are found through points that cover
  each of them (rows along its longest edge, so that a long thin one
  gets a row of points and not a lattice) in a tree, with the patch as
  a fourth coordinate; every triangle is tried that has a covering
  point within the best distance so far plus the covering radius, so
  none that could hold a nearer point is left out. A triangle that
  faces the other way is not taken, so that a patch that folds back on
  itself does not catch the vertices of its other side.
* **Many at a time.** Each step is done in NumPy on all the edges it
  applies to at once: of the edges that could be drawn together, a set
  of ones that do not touch is taken (by lot, and then again among
  those left), changed, and the rest looked at anew.
* **Short edges first.** As given, a CAD surface has triangles many
  times h long. Cut first, each makes several times the pieces it has
  room for (one part: 220 000 triangles on the way to 27 000), so the
  short edges are drawn together before any long one is cut. Triangles
  that long can leave a curved surface as their corners move, so in
  that first step, and wherever an edge longer than 4/3 h is turned, a
  triangle that is changed has to stay within h/10 of the given
  surface.
* **A vertex that cannot be put on the surface** without leaving a
  triangle with no area stays where it is, is tried again each time
  round, and is reported at the end by a warning that says how many
  there are and how far off.

#### Result (2026-12-14)

`validation/validate_remesh.py`, 33 checks. Whether a vertex lies on the
given surface is asked there of the surface's planes, and on the files
below of VTK, not of the mesher.

* **Flat faces come back exactly.** A box of 12 triangles at h a tenth
  of its length: 1 054 triangles, closed and outward, area and volume to
  2.7e-15, its 8 corners among the vertices, its 12 edges covered from
  end to end by 96 mesh edges. Edges 0.56 to 1.33 h (mean 0.93), shape
  0.61 at worst and 0.94 in the median. An L-shaped plate keeps its
  area, its outline and its six corners; a plate with a fin, 6
  triangles, has the fin's foot in 16 edges of three triangles each.
* **Curved ones to rounding.** A cylinder of 48 strips and a sphere of
  96 by 24 facets: every vertex on the given surface to 1.1e-16 and
  1.7e-16, the cylinder's area and volume 0.9966 and 0.9957 of the
  given (the new facets are chords of it), its rims covered by mesh
  edges, and the needles gone: worst shape 0.009 given and 0.55
  remeshed, 0.126 and 0.66 on the sphere.
* **Thin.** A plate a fifth of h thick stays closed with its volume
  exact and every vertex on its own face; so does a tube whose wall is
  thinner than a chord of length h sags (192 vertices outside, 181
  inside, volume 1.000 of the given). Between the plate's two faces the
  triangles are as narrow as the plate is thick: shape 0.29.
* **Topology.** A hole a quarter of h across is still a hole, of three
  edges. An eight-sided column keeps its long edges at the default
  angle, with its area exact, and loses them at 60 degrees (area less
  by 1.1e-2).
* **The given triangles do not show.** A square as 2 triangles and as a
  fan of 400 needles (shape 4e-3): 1 024 and 1 088 triangles, worst
  shape 0.83 and 0.54.
* **The solution.** A sphere of 64 by 32 facets, remeshed at a tenth of
  a wavelength and solved with the CFIE: its RCS over the E plane is
  within 0.08 dB of an icosphere's with its vertices on the sphere, and
  within 0.31 dB of the Mie series (both meshes are inscribed, which is
  most of that). With the EFIE, backscatter under four waves against
  structured meshes: a box 0.05 dB, a fin on a plate 0.21 dB, a
  cylinder 0.11 dB.
* **From a file.** The cylinder written as a binary STL file in
  millimetres, read and remeshed: closed, on the given surface to
  1.3e-8 (single precision).
* **The validator can fail, with two exceptions.** Twenty faults were
  put into the mesher one at a time. Eighteen fail it: vertices not put
  back (on a patch, on a curve), curve edges turned, corners or curve
  vertices drawn away, common neighbours not counted, triangles turned
  over, a search that covers too little, patches not told apart,
  facets that face away taken, long edges left, nothing sharp, a bend
  in a curve not a corner, no relaxing, no turning, the two ways of
  cutting a triangle wrong, a flat triangle not taken back. Three of
  these passed at first and got checks of their own (the hole; the cut
  after the last turning; the flat triangle). The two that still pass
  are the rules that keep long triangles to the surface before they
  are cut: none of the made shapes needs them. Their measure is on the
  files.
* **Two faults of mine, found by the checks that do not ask the
  mesher.** The search missed the nearest triangle on long thin facets
  (I had the covering radius too small): the validator's cylinder was
  off the surface by 4.2e-4, and VTK saw the same on five files. Later
  a guard I added left vertices off the surface in five files, up to
  0.03 of the part's size, which VTK saw and the made shapes did not.
  The causes were long edges turned into chords through curved parts
  before they were cut, and the guard itself, which took back any
  vertex whose triangles turned far as it was put on the surface; it
  is now only for a triangle left with no area.
* **The STL files on this machine** (prototype 17), each at h a
  fortieth of its size. 38 of the 39 are remeshed; the one with
  triangles lying on top of each other is refused by `orient()`. The
  34 that are closed stay closed. Every vertex of all 38 is on the
  given surface to 4.0e-16 of the size by VTK, none had to be left off
  it, and no edge is longer than 1.3333 h. The mean edge is 0.93 h in
  the median file (0.73 to 1.03). 283 876 given triangles become
  407 430 in 62 s.
* **Shape on those files.** The worst triangle's shape is 0.48 in the
  median file, where it was 0.022 as given. 26 files have no triangle
  under 0.3; 7 have some, up to 1 % of their triangles; 5 have more
  (55 %, 22 %, 22 %, 8 %, 1.4 %). Those are where sharp edges run
  closer together than h, and one length cannot do better: of the
  triangles under 0.3, all three corners are on sharp curves for 160
  of 160 on one part, 116 of 120 on another and 23 of 24 on a third.
  On the propeller it is 54 of 138, with two corners on curves for 75
  more.
* **Against Gmsh on the same eight files** (prototype 17): four with no
  triangle under 0.3 (worst shape 0.54, 0.48, 0.56, 0.34) where Gmsh
  had two; one closed with 0.3 % under it where Gmsh failed; two with
  8 % and 55 %, the parts that are thin against h; and the file with
  overlapping triangles refused, where Gmsh did not finish.
* **What the two ungated rules are worth.** Without the one in the
  first drawing together, one CAD part of the 38 comes out with eleven
  times its area in 346 394 triangles, 80 125 of its vertices off the
  surface. Without the one in the turning of long edges, one vertex in
  one file is counted as off the surface.
* **Time.** 48 to 488 microseconds a triangle: a box to 24 826
  triangles in 1.2 s and to 250 872 in 95 s, a cylinder to 185 200 in
  90 s, a sphere to 347 566 in 26 s and to 991 216 in 229 s with 2.7 GB.
  The slowest, the box, is a case in which the first cut leaves a
  regular lattice of edges just under 4/5 h, which takes many rounds
  to thin. The first version took 80 s for a part it now does in 9 s:
  it cut before it drew together, searched a refined copy of the
  surface that had the same excess of pieces, and took the shortest
  edge first, which makes a row of edges go one a round.

The baseline with the kernels and the device, run whole at the end:
28 passed, none skipped, none failed.

Not done:

* One length for the whole surface. A size that follows the part
  (finer where sharp edges run close together, at small radii) is what
  the files with narrow triangles need; `h` is a number, not yet a
  function of place.
* Nothing is bridged. A rim, a chamfer or a slot narrower than h is
  kept as it is, in triangles as narrow as it.
* A curve with a radius well under h (a small hole, a thin rod) keeps
  three or four of its vertices: a rod of radius h/2 comes out with
  three or four sides and half its volume.
* Gaps in the given surface are kept as free edges, and a corner of one
  facet on the edge of the next is joined only where the file has a
  facet between them (prototype 17). A surface with triangles lying on
  top of each other is refused.
* Speed. It is NumPy throughout; a compiled kernel was not tried.
* The warning for vertices left off the surface was raised by none of
  the 38 files in the end, and by no made shape: its count and its
  distance are not gated.

### 19. Files for ParaView

Added 2026-12-14. Asked after prototype 18: a ParaView export feature.

* **Build:** meshes and solutions as files ParaView opens, written by
  glint itself.
* **Measure:** the files read back by a reader of the validator's own,
  by the VTK library and by ParaView; what is in them against the
  basis; faults planted in the writer; a real solution looked at.
* **Depends on:** prototype 1 (the mesh and the basis); 16 for the
  functions at a junction.

**What is built** (`src/export.py`; NumPy alone).

* **The file** is VTK's XML PolyData (`.vtp`) with its numbers as raw
  bytes after the text, little-endian, 8-byte lengths: the form that
  costs nothing to write and that ParaView reads fastest. A set of
  files is tied by a `.pvd` file, which ParaView shows on its time
  line. Nothing of VTK is needed to write them.
* **A mesh** (`write_mesh`) keeps its shared vertices, so that
  ParaView's own filters see how the triangles are joined. Each
  triangle carries its shape, its area, its piece, whether that is
  closed, and how many of its edges are free or junctions: what one
  wants to colour by after an import or a remeshing.
* **A current** (`write_current`) is written with three points to a
  triangle and the current at each. An RWG current is linear in each
  triangle and shares only its component across an edge with the next
  triangle, so a file with shared vertices could hold an average of it
  at best; with points of its own each triangle shows the basis's
  current exactly, breaks along the edges included. Each triangle also
  has the current at its centroid, its divergence and, given the
  wavenumber, its charge. Several solutions on one mesh go in by name.
* **A cycle** (`write_cycle`): the same at steps of the period, real,
  the current as it is at each instant, with a `.pvd` file to play it.
* **A pattern** (`write_pattern`): any quantity over directions as a
  surface round a point, its radius what the caller gives.
* **Complex numbers** go in as three arrays, `_re`, `_im` and `_abs`.
* **The coupon** (`examples/patch_coupon/sweep.py --paraview MHZ`)
  writes its currents at one frequency: both feeds, and the H feed
  driven from 50 ohms, with a cycle of the last.

#### Result (2026-12-14)

Three validators, because "ParaView opens it" is three questions.

* **What is in the files** (`validate_export.py`, 37 checks, needs
  nothing). Read back by a reader written in the validator from the
  format's description: points, triangles and arrays of every kind to
  the last bit, in single precision rounded to it; the text well-formed
  XML, the blocks of numbers end to end.
* **The current, from the file alone.** At both ends of every edge of
  every triangle, the current's component out across the edge is the
  sum of that edge's coefficients with their signs: to 9.0e-16 on a
  sphere, 6.8e-16 on a fin on a plate (12 functions at the junction)
  and 6.3e-16 on a box with a fin. With the current lying in its
  triangle (to 6.8e-16) that fixes it at every corner. The value at the
  centroid is the functions' there to 2.2e-15, the divergence times the
  area what leaves across the edges to 1.1e-16, and the charge adds up
  to nothing over the mesh to 2.9e-17.
* **The cycle.** The step at 0 is `_re` and the one at 90 degrees
  `-_im`; the mean square over the steps is half of `_abs` squared to
  2.4e-8 (single precision); and from the step before one to the step
  after it the charge of each triangle changes by what flows into it,
  to 4.8e-8,
  which is the time convention and the sign of the charge seen from the
  files.
* **VTK reads them** (`validate_export_vtk.py`, 9 checks, needs the
  `vtk` package): its reader finds every point, cell and array, by
  name and to the last bit, without a complaint. Its Feature Edges
  filter, which goes by the shared points, counts the mesh's own free
  and junction edges: 14 and 0 on a plate, 36 and 6 on a fin on a
  plate, 8 and 4 on a box with a fin, none on a closed box; and 324 on
  a current of 108 triangles, each on its own points.
* **ParaView opens them** (`validate_export_paraview.py`, 7 checks,
  needs `pvpython`; ParaView 6.0.1 here): the arrays by name with
  their components and their least and greatest, the cycle's steps on
  the time line at their angles with the current of each, the mesh's
  free and junction edges by ParaView's filter.
* **The validators can fail.** 23 faults were put into the writer one
  at a time: lengths and offsets of the blocks wrong, the byte order,
  the cells' ends, a name not escaped, the size of a complex vector,
  single precision, the sign of the charge, the cycle turned the other
  way, the divergence without its signs or its area, the corners in
  another order, the centroid's value at the corners, the frequency,
  the edge counts, closed and open exchanged, the steps' file names and
  angles, the pattern's angles, facing and centre, a number that is not
  finite. All 23 fail the first validator; the VTK one catches 9 of
  them and the ParaView one 9, the faults in the form of the file.
* **A name.** The module was `paraview.py` at first. ParaView's own
  package for Python has that name, and with glint's `src` on the path
  `pvpython` found glint's module in place of its own and stopped. It
  is `export.py`.
* **Looked at.** A sphere a wavelength across under a plane wave: the
  current is largest on the lit side at 5.5e-3 A/m, where twice the
  incident H is 5.3e-3. The coupon at 1420.4 MHz on the plate of 89 mm
  (4 944 triangles, a file of 4.8 MB with three solutions, and 24
  steps of 1 MB): at the step 90 degrees into the cycle the plate
  carries charge of one sign along one of its edges and of the other
  along the edge across from it, which is the half-wave mode the feed
  excites.
* **Time and size.** 1.0 million triangles: the mesh in 0.3 s and
  85 MB; a current in 1.3 s and 418 MB, 274 MB in single precision,
  190 MB without the three points a triangle (0.8 s).
* **A mistake.** Trying the coupon's script after the change, I ran a
  sweep of one point, which wrote over `results/coupon_coarse.npz`,
  that morning's sweep of nine. It was run again (five minutes) and is
  the table in the example's README row for row.

The baseline with the kernels and the device, run whole at the end:
31 passed, none skipped, none failed.

Not done:

* Fields off the surface. glint has no near field yet; a plane or a
  volume of E and H would be another kind of file (`.vti`, `.vts`).
* The far field is the caller's to compute (`farfield.far_field`);
  `write_pattern` only draws what it is given.
* A sweep as one thing. `write_series` ties files by frequency or by
  angle, and nothing calls it but the cycle.
* The numbers are not compressed.
* Ports and incident waves are not drawn.

### 20. The README, and a first installation

Added 2026-12-14. Asked after prototype 19: the README written again
for someone new to glint, short, with pictures, how to install it and
how to use it.

* **Build:** the README, and its pictures from runs of glint.
* **Measure:** the README followed to the letter in an environment
  that has never had glint in it.
* **Depends on:** everything a user touches.

**What is built.**

* **The README:** what glint is in a paragraph, installation, a quick
  start that prints a number to compare, and a manual in five steps
  (mesh, equation, source, solve, results). No account of the project's
  state and none of how it was developed; those stay here.
* **Seven pictures** (`docs/images/`), each from a run:
  the working example with a slot every wavelength, 8 wavelengths
  across (84 slots, 100 246 unknowns); the quick start's sphere against
  the Mie series; an STL file of the NASA almond, the mesh made on it
  and its current at 6 GHz; the patch coupon's charge and its match
  against openEMS. The rendered ones have no background, so that they
  sit on a light page and on a dark one. The scripts that make them
  are `studies/readme_figures/` (`make.sh` runs them all).

#### Result (2026-12-14)

* **The top picture's run:** 1.4 s to mesh, 12.4 s to set up and 11.9 s
  to solve (42 iterations), 1.83 GB, with the kernels on six cores and
  no device; 27.7 s with the device, which is no faster at this size.
* **The almond:** 3 744 facets read, 4 336 triangles at a tenth of a
  wavelength in 0.6 to 0.8 s (worst shape 0.63, no vertex off the given
  surface by VTK's measure), 6 504 unknowns, 20 iterations; 2.2 to 3.0 s
  from file to current. The tip comes out 0.5 mm short, a tenth of the
  mesh edge: it is a point and not the end of a sharp edge, so nothing
  holds a vertex on it.
* **The quick start** prints a backscatter of 0.5920 m2 against the
  series' 0.5941 (0.015 dB), and is within 0.08 dB of the series at
  every angle, with 1 080 unknowns.
* **A first installation.** A fresh clone, a new virtual environment
  with `pip install numpy scipy` and nothing else (NumPy 2.5.5, SciPy
  1.18.1, Python 3.14.4; the development environment has the system's
  NumPy 2.3.5 and SciPy 1.16.3), `make` in the clone. Every Python
  block of the README was taken out of it by a script and run there,
  the manual's blocks one after another as a reader would, before
  `make` and after: all run, and the quick start prints the line the
  README shows.
* **It found a fault no baseline here had shown.** With the kernels
  built, the near inverse of a box of 2 304 unknowns took 12.9 s to
  build where NumPy alone takes 0.4, and the solve after it 14.0 s
  where 1.1. `threads.blas(1)` was doing nothing: NumPy and SciPy as
  `pip` installs them bring an OpenBLAS each, whose functions are named
  `scipy_openblas_...`, and `threads.py` looked for one library with
  the plain names, which is what a distribution's packages have and
  what every run on this machine had used. So the BLAS kept its twelve
  threads under the kernel's own. `threads` now sets every OpenBLAS the process has loaded, under either
  spelling (and looks again when SciPy's linear algebra has been
  imported since): 0.1 s for the near inverse and 0.1 s for the solve.
* **The check that should have caught it** skipped without a word when
  no library was found. `validate_precond.py` now finds the loaded
  libraries by its own reading of the process's map, fails if
  `threads` finds none of them, and asks each one for its count inside
  the block. On the old `threads.py` in the new environment it fails
  three checks; with only the first of the two libraries set (a planted
  fault) it fails one.
* **The baseline in the new environment,** in the fresh clone with the
  kernels built there: 28 passed, 3 skipped, none failed. The three
  need CuPy (two) and the `vtk` package, which that environment does
  not have. In the development environment, after the change to
  `threads`: 31 passed, none skipped, none failed.

**Not done.**

* Python 3.12 has not been run: only 3.14 is on this machine. The
  sources parse as 3.12.
* Any system but Linux, and any BLAS but OpenBLAS: with MKL or
  Accelerate `threads.blas` still does nothing.
* A package: glint is still used from its `src` folder by way of
  `PYTHONPATH`.

### 21. A layered medium: the kernel

Added 2026-12-15. Asked: whether glint could become a solver for
multi-layer printed boards, and then to start. This is the first of
the steps: the kernel by itself, with no solver round it.

* **Build:** the two Green's functions a flat current needs in a
  stack of dielectric layers, from a description of the stack.
* **Measure:** them against every case that has an exact answer.
* **Depends on:** nothing in glint; NumPy and SciPy.

**The steps of the board solver,** of which this is the first:

1. The kernel of the stack, alone (this prototype).
2. One metal layer on a slab over a ground plane, solved dense:
   `dense.assemble` given a kernel. Against a microstrip line's
   impedance and a patch in openEMS.
3. Loss: a surface impedance on the metal, and the dielectric's loss
   with a model in frequency.
4. Ports against a plane, with their own discontinuity removed;
   S-parameters, Touchstone files, a fitted sweep.
5. Several metal layers.
6. Vias: vertical currents, joined to the sheets by junction functions.
   Three more kernels.
7. Low frequency: a sweep from near DC.
8. A fast solver that works from matrix entries (an H-matrix), which a
   layered kernel does not hinder.
9. Layouts read from files.

**What is built** (`src/layered.py`).

* **A stack** (`Stack`): layers from the bottom up, each a permittivity,
  a thickness and a loss tangent, ending below and above in a ground
  plane or in a half-space.
* **The two kernels** (`Kernel`) at one frequency: `G_A` for the vector
  potential and `K_Phi` for the scalar one. With them the EFIE keeps
  the shape it has in `dense.py`, `G` giving way to `G_A` in its first
  term and to `K_Phi` in its second. They depend on the horizontal
  distance and on the two heights, which may be in any two layers.
* **How.** A plane wave sees the stack as a transmission line along
  `z`, one for each polarisation, and the transforms of the kernels
  are voltages on those lines; a kernel is the Sommerfeld integral of
  its transform. Before integrating, the source and its nearest images
  (nine by default) are taken out of the transform and added back in
  closed form: they are what the transform tends to for large
  wavenumbers, found by doing the transmission-line arithmetic on
  series of exponentials. What is left is smooth where the kernel is
  singular. The integral runs along half an ellipse above the real
  axis past every pole and branch point, and then along the axis in
  panels whose partial sums are extrapolated.
* **On an interface,** where the metal of a board is, the term at
  `R = rho` gets a wavenumber of its own for each kernel (the mean of
  the two permittivities for `G_A`, twice their product over their sum
  for `K_Phi`), which removes the next power of the transform as well
  and with it the term in `rho` to the first power: what is left then
  has no cusp at `rho = 0`.
* **A table** (`Kernel.table`): what is left, against `rho`, for one
  pair of heights, as a spline refined until it interpolates to a
  tolerance; and beside it the terms taken out, for a solver to
  integrate over a triangle in closed form as `potint` does `1 / R`.
  With metal at a few heights, a board needs a table for each pair of
  them at each frequency and nothing else.

#### Result (2026-12-15)

Differences are in units of the free-space kernel's size at the same
distance, `1 / (4 pi R)`.

* **The transforms** are the textbook ones for a slab on a ground
  plane to 9.8e-15, and for 300 stacks drawn at random they are the
  voltages found by solving every region's two waves at once, to
  9.9e-11.
* **Stacks with an exact answer.** Air cut into slices gives the
  free-space kernel to 3.3e-14, and to 3.0e-10 with nothing taken out,
  which is the integration by itself. A ground plane gives the source
  less its image to 1.3e-10. Two ground planes give the sum over the
  plates' modes to 5.3e-13, with a mode on the real axis or off it.
  Two half-spaces give the closed form `G_A` has on their interface to
  4.1e-10. A slab at a frequency low enough to be static gives the
  electrostatic image series to 2.6e-12.
* **Four layers with loss:** the integral done a second way, along the
  real axis in 4 400 panels with nothing taken out, agrees to 6.4e-9.
  The answer does not depend on how many terms are taken out (1, 3, 9
  or 25: 8.4e-9), nor on which height is the source's (4.2e-9), and is
  the same a nanometre either side of an interface (2.5e-7).
* **The surface wave.** On a slab without loss, far out, the scalar
  kernel is the wave of the slab's pole: to 0.19 % at 80 wavelengths,
  with the rest falling as `rho^-2` (to 2.2 % between 40 and 80
  wavelengths).
* **On an interface** the transform of what is left falls as
  `krho^-5` (0.0309 to 0.0314 a doubling, 2^-5 being 0.03125).
* **Tables at 10 GHz out to 100 mm** for a microstrip board, a
  four-layer board and a stripline: 431 to 541 points, 1.6 to 2.7 s
  each, the spline within 1.1e-7 of the largest value; at 1 GHz, 85 to
  135 points and 0.3 to 0.7 s. One integral takes 1 to 11 ms. No
  integral in any check failed to converge.
* **A fault found on the way:** a source exactly on a ground plane,
  where every image cancels the one before, sent the search for the
  nearest images looking ever farther. Both kernels are zero there and
  are now returned as that; the search is also bounded by the work it
  does.
* **The validator** (`validate_layered.py`, 26 checks, 20 s) passes
  with the system's NumPy 2.3.5 and SciPy 1.16.3 and with `pip`'s
  2.5.5 and 1.18.1, to the same figures. The whole baseline in the
  development environment: 32 passed, none skipped, none failed.
* **Eight faults planted** in a copy of the module, one at a time, all
  fail it, in 3 to 18 of its checks: a sign in a transform, the TM
  line's impedance without its permittivity, a factor dropped where a
  wave crosses a layer, the path taken below the axis, the tail without
  its extrapolation and the tail cut short, the sign of the static
  reflection, and one kernel's interface wavenumber given to the
  other. The last two leave every value of the kernels right and are
  caught by what is left after the extraction: its transform no longer
  falls as it should and its table does not stop refining. With a
  wrong kernel the validator took over five minutes, the tables
  refining to their limit, so it now holds them to 1 500 points.

**Not done.**

* Vertical currents. A via needs three more kernels (the vertical
  parts of the vector potential, and a correction to the scalar one).
* Nothing is solved with these kernels yet, so nothing here has been
  compared with openEMS or a measurement; that starts with step 2.
* The permittivity is the one given: there is no model of it against
  frequency, no anisotropy, and no magnetic material.
* Speed. The integrals are done one distance at a time in Python. A
  board of four metal layers has ten pairs of heights, which at 10 GHz
  is 15 to 30 s a frequency.
* Far from the source between two ground planes the kernel falls by
  many orders, and what is computed there is right against
  `1 / (4 pi R)` and not against the kernel itself.
* Whether nine terms are enough for a layer much thinner than a mesh
  cell is for step 2 to show.

### 22. Flat metal on a slab, solved dense

Added 2026-12-15. The second step of the board solver.

* **Build:** the EFIE matrix of flat metal in a stack, dense, with
  glint's own integration.
* **Measure:** it against free space and against image theory; a
  microstrip line against its formulas; a patch against openEMS.
* **Depends on:** 21 (the kernels), 1 (the integration and its rules),
  16 (junctions come with the basis), the ports of `excitation`.

**What is built** (`src/board.py`; `dense.py` is not touched, the new
module calls into it).

* **`board.assemble(rwg, kernel)`**: the matrix for metal at one or at
  several heights of the stack. A kernel of the stack is a few terms
  (the source and its nearest images) and a smooth rest in a table.
  For *near* pairs of triangles each term is integrated as `dense`
  integrates the free-space kernel: the odd powers of `R` over the
  source triangle in closed form, by `potint`, with the observation
  point lifted off the triangle's plane by an image's path length. The
  outer rule is the pair's own (against itself, across an edge, at a
  vertex, apart) for the images too. The smooth rest is integrated by
  the inner rule. *Far* pairs get the product rule on a spline of the
  whole kernels (`Table.whole`, added to `layered.py`).
* **`board.potential`**: the scalar potential of a solution on every
  triangle, which over a ground plane is the metal's voltage.
* A triangle that is not horizontal is refused, and so is metal on a
  ground plane.

#### Result (2026-12-15)

* **Air throughout:** the matrix is `dense.assemble`'s, to 2.5e-12 of
  its largest entry.
* **A ground plane under air:** the matrix is the plate's less its
  coupling to its mirror image, both from `dense.assemble` in free
  space: to 3.0e-10 with the plate three cells up and 1.2e-7 at half a
  cell. At a seventeenth of a cell the free-space matrix is the one
  that gives way, its two plates being pairs that do not touch: as its
  rule for them goes from degree 8 to 12, 16 and 20 it comes to within
  2.7e-4, 1.1e-5, 3.9e-7 and 1.1e-7 of this module's, which moves by
  4.2e-8 when its own rules are raised.
* **Metal at two heights** half a cell apart, one plate partly over the
  other: 5.6e-8 with both modules' rule for pairs apart at degree 20,
  and 1.8e-5 with this one's at its degree 8. Triangles of two sheets
  never touch, however close the sheets.
* **A slab with loss:** the mean of `K_Phi` over pairs of triangles is
  the product rule on the Sommerfeld integrals to 8.5e-8 for far pairs,
  and on the kernel's table by a rule of degree 20 to 6.8e-8 for near
  ones that do not touch. The matrix is symmetric to 5.5e-8.
* **A microstrip line,** 0.97 mm wide on 0.5 mm of permittivity 4.3 at
  2 GHz, 120 mm long, open at both ends, a gap at its middle. The
  current through each cross-section and the potential on the
  triangles fit a standing wave to a few parts in 10 000, which gives
  the wave's number and impedance without the port or the ends coming
  into it. Against Hammerstad and Jensen's formulas (3.267 and
  50.11 ohm; `studies/board/microstrip_line.py`):

  | cells across | unknowns | effective permittivity | impedance | assembly |
  |---|---|---|---|---|
  | 2 | 598 | 3.290 (+0.71 %) | 52.69 ohm (+5.1 %) | 11 s |
  | 4 | 1 316 | 3.271 (+0.13 %) | 51.38 ohm (+2.5 %) | 29 s |
  | 8 | 2 752 | 3.270 (+0.09 %) | 50.69 ohm (+1.2 %) | 84 s |

  The impedance comes down on the formula as an error of first order,
  which is what cells of one size across a strip give, the charge
  rising without bound at its edges: extrapolated from the last two,
  50.00 ohm (-0.2 %). The open end adds 0.30 to 0.34 of the slab's
  thickness to the line.
* **A patch against openEMS** (`studies/board/patch.py` and
  `openems_patch.py`): 30 by 38 mm on 1.5 mm of permittivity 4.3 with
  loss, over a ground plane, a line 4 mm wide to the middle of an edge,
  a port in the line. openEMS's substrate and ground run into its
  absorbing walls. Its answer was taken on two meshes (1 and 0.5 mm)
  and with three lengths of port. Between 1.5 and 3.5 GHz the
  impedance at the port has two series resonances (near 1.64 and
  2.50 GHz) and two parallel ones (near 2.15 and 3.1 GHz).
  * With openEMS's port taken to no length by a straight line through
    its 0.25 and 1 mm runs, the series resonances are at 1.6435 and
    2.4949 GHz (1.6453 and 2.4963 on its coarser mesh). glint with a
    gap of no length: 1.6456 and 2.5028 GHz (cells of 1 mm; 2.5069 with
    cells 2 mm along the line). 0.1 % and 0.3 %.
  * The parallel resonances depend on what the port is, in both
    programs: openEMS's upper one is at 3.114, 3.136 and 3.157 GHz for
    ports 0.25, 1 and 2 mm long. glint's gap of no length puts it at
    3.06 GHz, and refining the mesh across the strip moves it down,
    not toward anything: such a gap has a capacitance across it that
    is the mesh's.
  * With the same port in both, 2 mm long, the metal running on
    through it and a field impressed over it (which is what openEMS's
    lumped port is: a resistive sheet), and cells of 1 mm: the parallel
    resonances are at 2.168 and 3.161 GHz against openEMS's 2.156 and
    3.157 (3.173 on its finer mesh): 0.6 % and 0.1 to 0.4 %. With
    glint's cells 2 mm along the line, so that the port is one cell
    long, the upper one is 1.2 % low.
  * A port without metal, one unknown for a uniform current across it,
    is a different structure (the line is 2 mm shorter) and moves the
    resonances by 1 to 2 %.
* **The validator** (`validate_board.py`, 15 checks, about a minute)
  passes with the system's NumPy and SciPy and with `pip`'s, to the
  same figures; the whole baseline in the development environment is
  33 passed, none skipped, none failed. Six faults planted in a copy of `board.py` all fail it, in 1 to 11
  checks. One did not at first: the terms integrated in closed form
  given the real parts of their wavenumbers only, which nothing
  noticed because no check had loss in a near pair. The check on near
  pairs of the slab was added for it.

**Not done.**

* Ports. The gap of no length is not to be trusted where the impedance
  is high, and a port of some length has to be the same thing in two
  programs before their answers can be compared to better than a
  percent. The port of the study is not in `excitation`; ports, their
  reference planes and the removal of their own effect are step 4.
* Sheets closer than a cell (two layers of a board across a thin
  prepreg): their triangles get the rule for pairs apart, good to
  1.8e-5 at half a cell at its degree 8, and worse closer. For step 5.
* Speed: 84 s for 2 752 unknowns, in NumPy on one thread, and a table
  of Sommerfeld integrals for every frequency.
* Loss in the metal, an incident plane wave (the field of the stack
  without the metal), far fields.
* The cells across a strip are of one size; cells that narrow toward
  its edges would bring the impedance in faster.

## Deferred

Dielectrics and wires, GPU work beyond the pair integrals of
prototype 7 and the tree of prototype 15, and anything low-frequency.
(Junctions were here until prototype 16.) Loop-star / quasi-Helmholtz
machinery only returns for
multiscale cases such as a finely meshed feed on a large platform;
prototype 5 went to mesh edges of lambda/100 in single precision
without it. Leave room for leaf boxes to go sub-wavelength later, but
do not build it yet: prototype 5 measured what holding the near field
of a fine patch in two scales would save, and it is under a factor of
two.

## What would change the order

* If the targets are mostly open structures (reflectors, thin sheets,
  cavities), prototype 4 becomes the project's main risk and should be
  reached as fast as possible. With the working example now an open
  sheet, this is the case.
* If dielectrics are needed in the first version, the oracle has to
  carry a two-region formulation from the start.
