# glint-bem

<p align="center">
  <img src="docs/images/slotted_sheet.png" width="460"
       alt="Surface current on half a cylinder of sheet metal with 84 narrow slots">
</p>
<p align="center"><em>
The current at one instant (red up, blue down) on half a cylinder of
sheet metal, eight wavelengths across, with 84 slots a twentieth of a
wavelength wide, lit by a plane wave.<br>100 246 unknowns; from mesh to
current in half a minute and 1.8 GB on a six-core desktop.
</em></p>

glint is a boundary-element (method of moments) solver for radiation and
scattering from metal surfaces. It takes a triangle mesh and a
frequency and returns the surface current, and from it far fields, radar
cross-sections and port impedances. Small problems are solved directly;
large ones with a multilevel fast multipole method (MLFMM), which has
taken a sphere 32 wavelengths across (1.1 million unknowns) in under
three minutes and 10 GB.

- **Bodies:** perfect conductors in free space. Open sheets, closed
  bodies, and surfaces that meet along a line (a fin on a body).
- **Meshes:** built-in shapes, Gmsh files, or STL files, which glint
  remeshes itself.
- **Sources:** plane waves and voltage ports.
- **Not included:** dielectrics, loss, infinite ground planes, near
  fields.

## Install

```sh
git clone https://github.com/trschell/glint-bem.git
cd glint-bem
pip install numpy scipy
make                          # optional, needs gfortran
export PYTHONPATH=$PWD/src
```

glint is not a package yet: its modules are imported from `src`, hence
`PYTHONPATH`. It needs Python 3.12 or newer and is developed on Linux
with Python 3.14.

| Optional | What for |
|---|---|
| `make` (gfortran) | compiled kernels on every core: about ten times faster. Without them glint runs on NumPy alone. |
| CuPy and a CUDA device | part of the fast solver runs on the GPU |
| the `gmsh` program | the example and `surfmesh.slotted_plate` |
| ParaView | looking at exported meshes and currents |
| matplotlib | the example's plots |

To check an installation: `python validation/validate_sphere.py`.

## Quick start

The radar cross-section of a conducting sphere one wavelength across,
against the exact series:

```python
import numpy as np
import surfmesh, formulation, dense, excitation, farfield, mie

k = 2 * np.pi                                         # wavelength 1 m
rwg = surfmesh.RWG(surfmesh.icosphere(radius=0.5, nu=6))
choice = formulation.Formulation(rwg, k, cfie='closed')

z = dense.assemble(rwg, k, formulation=choice)
v_e, v_m = excitation.plane_wave(rwg, k, direction=[0, 0, 1],
                                 polarization=[1, 0, 0])
current = np.linalg.solve(z, dense.combine(v_e, v_m, choice.weight))

theta = np.radians(np.arange(181))
rhat, theta_hat, phi_hat = farfield.directions(theta, 0.0)
f = farfield.far_field(rwg, current, k, rhat)
sigma = farfield.rcs(np.einsum('dk,dk->d', f, theta_hat))     # m^2
exact = mie.rcs(k, 0.5, theta, 0.0)[0]
print('backscatter: %.4f m^2, exact %.4f m^2' % (sigma[180], exact[180]))
```

```
backscatter: 0.5920 m^2, exact 0.5941 m^2
```

<p align="center">
  <img src="docs/images/sphere_rcs.png" width="480"
       alt="Radar cross-section of the sphere against angle: glint on the Mie series">
</p>

## Usage

A run has five steps: mesh, equation, source, solve, results. The
snippets follow on from one another. Units are SI.

```python
import numpy as np
import surfmesh, remesh, formulation, excitation, dense, mlfmm, farfield, export

wavelength = 1.0                                      # metres
k = 2 * np.pi / wavelength
```

### 1. Mesh

One of:

```python
mesh = surfmesh.box(1.0, 1.0, 1.0, 10)                # built in
mesh = surfmesh.read_msh('model.msh').orient()        # from Gmsh
part = surfmesh.read_stl('part.stl', scale=1e-3)      # an STL file in millimetres
mesh = remesh.remesh(part, h=wavelength / 10).orient()
```

and then

```python
rwg = surfmesh.RWG(mesh)                              # rwg.n unknowns
```

- Edges should be about a tenth of a wavelength, and finer at small
  detail such as slots, gaps and feeds.
- The built-in shapes are `icosphere`, `plate`, `box`, `cylinder` and
  `cylinder_arc`.
- An STL file is taken as geometry, not as a mesh. `remesh` puts
  triangles of edge `h` on its surface and keeps its sharp edges and
  corners. `mesh.quality().min()` shows the worst triangle (1 is
  equilateral).
- `surfmesh.weld([a, b]).orient()` joins meshes that share vertices
  where they meet.
- `orient()` turns the normals of closed parts outward.

| STL file | After `remesh` | Solved |
|:-:|:-:|:-:|
| <img src="docs/images/almond_stl.png" width="250" alt="The facets of the STL file"> | <img src="docs/images/almond_mesh.png" width="250" alt="The mesh made on them"> | <img src="docs/images/almond_current.png" width="250" alt="The current on that mesh"> |
| 3&nbsp;744 facets | 4&nbsp;336 triangles | 6&nbsp;504 unknowns |

*The NASA almond at 6 GHz, five wavelengths long, meshed at a tenth of
a wavelength: about 3 s from file to current.*

### 2. Equation

```python
choice = formulation.Formulation(rwg, k)                  # EFIE everywhere
choice = formulation.Formulation(rwg, k, cfie='closed')   # CFIE on closed bodies
print(choice)
```

The EFIE is valid on every surface and is the default. Closed bodies
more than about half a wavelength thick should get the CFIE, or the
solve is slow and can fail. `print(choice)` lists the pieces of the mesh
and says where the CFIE is advised.

### 3. Source

A plane wave:

```python
v_e, v_m = excitation.plane_wave(rwg, k, direction=[0, 0, 1],
                                 polarization=[1, 0, 0])
b = dense.combine(v_e, v_m, choice.weight)
```

A port is a voltage across a chain of mesh edges, used with the EFIE.
A half-wave strip dipole fed at its middle:

```python
dipole = surfmesh.RWG(surfmesh.plate(0.5, 0.005, 100, 1))
port = excitation.DeltaGap(dipole, excitation.edges_on_plane(dipole, 0, 0.0),
                           direction=[1, 0, 0])
x = np.linalg.solve(dense.assemble(dipole, k), port.rhs(1.0))
print(1 / port.current(x))                            # 87 + 46j ohm
```

### 4. Solve

```python
# small: the full matrix, 16 n^2 bytes (1.6 GB at 10 000 unknowns)
z = dense.assemble(rwg, k, formulation=choice)
current = np.linalg.solve(z, b)

# large: MLFMM, roughly 10 kB an unknown
op = mlfmm.Operator(rwg, k, single=True, formulation=choice)
current, iterations, residuals = op.solve(b, tol=1e-4)
```

If `iterations` reaches 600 the solve has not converged.

### 5. Results

```python
theta, phi = np.radians(np.arange(181)), 0.0
rhat, theta_hat, phi_hat = farfield.directions(theta, phi)
f = farfield.far_field(rwg, current, k, rhat)   # E = f exp(-jkr) / r
sigma = farfield.rcs(f)                         # m^2, both polarisations

export.write_mesh('mesh', mesh)                         # mesh.vtp
export.write_current('result', rwg, current, k)         # result.vtp
export.write_cycle('result_cycle', rwg, current, k)     # an animation
```

The `.vtp` and `.pvd` files open in ParaView. Complex quantities are
stored as `_re`, `_im` and `_abs` arrays.

### Settings

| Environment variable | Effect |
|---|---|
| `OMP_NUM_THREADS` | threads of the compiled kernels (default: all cores) |
| `GLINT_KERNELS=0` | do not use the compiled kernels |
| `GLINT_GPU=0` | do not use the GPU |
| `GLINT_GPU_MEM` | megabytes of GPU memory glint may take |

### Conventions

- Time dependence `exp(+jωt)`.
- A plane wave of 1 V/m unless `e0` is given.
- A coefficient of the solution is the current density (A/m) crossing
  its mesh edge.

Every function has a docstring with the details:
`python -c "import mlfmm; help(mlfmm.Operator)"`.

## Example

[examples/patch_coupon](examples/patch_coupon/) is a cavity-backed patch
antenna for 1420 MHz with two feeds, compared with the FDTD solver
openEMS.

<p align="center">
  <img src="docs/images/patch_charge.png" width="38%"
       alt="Charge on the patch antenna: opposite signs on the two radiating edges of the plate">
  <img src="docs/images/patch_s11.png" width="50%"
       alt="Reflection at the feed against frequency, glint and openEMS">
</p>
<p align="center"><em>
Left: the charge at one instant, opposite on the plate's two radiating
edges. Right: the match at one feed, against openEMS.
</em></p>

## Validation

```sh
bash validation/run_baseline.sh
```

runs the 31 validation scripts, which check glint against exact
solutions, identities and brute-force integration. Each prints PASS,
FAIL or SKIP; a script skips when it needs something optional that is
not installed.

## More

- [docs/prototype_plan.md](docs/prototype_plan.md): how glint works and
  everything that has been measured on it.
- License: MIT, see [LICENSE](LICENSE).
