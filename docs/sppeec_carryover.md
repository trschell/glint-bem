# What carries over from SuperPEEC (2026-12-10)

Source: `~/Documents/sppeec` at commit `c61c703`. Paths below are
relative to that repository.

**Copied so far (2026-12-10):** the runtime BLAS thread setter of
`src/sppeec_threads.py`, as `src/threads.py` (see its row below).
Everything else on this page is still the list to work from.

## Keep as code

| Source | What | State |
|---|---|---|
| `src/krylov_stream.py` | Restarted GMRES with the Arnoldi basis streamed to disk | A free function taking matvec objects; lifts as-is. |
| `src/krylov_kernels.f90` | `block_dots`, `block_update` | The two helpers the streamed GMRES uses. The lattice routines in the same file (`forest_walk`, `lattice_bt`, `lattice_b`) stay behind. |
| `src/port_impedance.py`, `_gcrot` (line 2658) | GCROT with an exact Krylov-step budget and a true-residual monitor | A method on the LpPR solver, so it needs extracting. The scipy routine underneath is the flexible variant, which suits an inner-outer preconditioner. |
| `src/sppeec_status.py` | Status API (atomic JSON file, event log) | Imports no solver code; needs only its names and environment variables changed. |
| `src/memcensus.py` | Memory census of live solver state | Same. |
| `src/backend.py` | Device backend seam (CUDA / OpenCL / none) | Same. |
| `src/sppeec_threads.py` | Thread control | **Carried over in part** as `src/threads.py`: `enforce_blas`, which asks the loaded OpenBLAS directly, turned into a context manager (`with threads.blas(1):`) around the sections that make many small BLAS calls. The process-wide environment defaults were not copied: the dense oracle wants every BLAS thread for its factorisation. Measured here on a busy machine: 300 inversions of 170 x 170 matrices, 242 s on 12 threads and 0.45 s on one. |
| `src/blendout.py` | glTF writer, colour ramp, legend | Probably, with the voxel-face extraction replaced by the mesh's own triangles. Separability not checked. |

## Keep as concept

* **FMM bookkeeping.** Compressed group indexing, a far-neighbour table
  with per-offset translators, one output column per group so threaded
  results are bit-identical, and operator tables built in fp64 then
  stored in fp32.
* **Input doctrine.** The rules (SI only, one file is one problem,
  unknown keys are errors, the command line cannot change converged
  numbers), not the grammar.
* **Validation and tuning practice.** Gates on analytic identities and
  dense oracles; a calibrated cost model for the tree; a written log of
  directions closed by measurement.
* **Residual-corrected port readout.** For EFIE only, where the matrix
  is complex-symmetric: `Z_ij ~ b_i.x_j + x_i.r_j`. CFIE is not
  symmetric, so there the correction would need an adjoint solve.

## Dropped, and why

* **The FMM kernels** (`src/levels.py`, `src/tree.py`, the Fortran
  M2L). Every operator is built on spherical-harmonic coefficients;
  MLFMM uses far-field samples on the unit sphere, a diagonal
  translator, interpolation between levels and a stored pattern per
  basis function. The tree is built by scanning a voxel occupancy grid,
  which is not viable for a large surface. The Laplace expansions are
  only the static limit of a sub-wavelength full-wave FMM, so they
  would not serve a later multiscale extension either.
* **Top-level FFT M2L and the Toeplitz near field.** Both depend on the
  uniform lattice; a surface leaves most of the box grid empty.
* **Loop Gram, quasi-Helmholtz projectors, AMG.** Low-frequency
  devices. They return only with multiscale meshes.
* **The LpPR saddle system and the diagschur preconditioner.** Same
  reason.
* **HODLR.** Ranks grow with electrical size for the Helmholtz kernel.
* **Skin engine, section cuts, enrichment, fill fractions.** Artefacts
  of the voxel lattice and of modelling conductor interiors, neither of
  which exists here.

## Conclusions not to carry over

Several directions were closed in SuperPEEC by measurement on a 3-D
volume. They are open again here until measured on a surface: sparse
factor fill, hierarchical-matrix storage, and memory per unknown (which
will be much higher, on far fewer unknowns).
