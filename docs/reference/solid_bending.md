# Solid bending and static vertex loads

## What to model

A linear static solid accepts a prescribed force **per mesh vertex**.
Use `model.nodal_force((0., -0.25, 0.), at=points)` for four vertices
sharing a total force of −1 along Y. The static step evaluates the load
at the end of its unit interval. The vertex term contributes point work
to the same weak form as tractions and body forces. It never spreads the
force over a face. Use `model.traction` for actual distributed loads.

This route requires continuous Cartesian Lagrange displacement. A quadratic
edge midpoint is a field node but not a vertex. Such a load fails before
assembly rather than disappearing. Explicit dynamics retains its separate
nodal vector assembly. Static axisymmetric and shell point loads are outside
this check.

## Abaqus end shear · published comparison

[Abaqus Benchmarks, linear bending, Table 1](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-linbending.htm)
reports normalized displacements. Inputs are the linked `linbending_*_cant_*.inp`
files, not the different 150 mm getting-started example. The values below
compare AgentFEM solves with published numbers, not local Abaqus jobs.
Sources checked 2026-12-17.

Use inches and lbf: length 6, depth 0.2, width 0.01, E = 100 million psi,
ν = 0, root clamped, tip force = 1. With I = width × depth³ / 12 the beam
prediction is PL³/(3EI) = 0.108 in. Sample the loaded nodes and use their
force-weighted displacement in the load direction, conjugate to total force.
The manual does not specify a unique postprocessing node. Require absolute
ratio error at most 0.0005 (half the last printed digit), and relative
energy and external-work errors at most 1e-7. These are project checks.

| Depth × length | Plane stress Q1 / CPS4 | Hex8 full control | Hex8 selective / C3D8 |
| --- | ---: | ---: | ---: |
| 1 × 4 | 0.034354 / 0.034 | 0.034354 | 0.034903 / 0.035 |
| 2 × 4 | 0.034354 / 0.034 | 0.034354 | 0.034458 / 0.034 |
| 4 × 4 | 0.034354 / 0.034 | 0.034354 | 0.034379 / 0.034 |
| 8 × 16 | 0.362821 / 0.363 | 0.362823 | 0.363526 / 0.364 |

- [CPS4](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_cps4_cant_8x16.inp):
  divide the nodal forces by thickness in the unit-thickness plane stress
  model. The 8 × 16 input loads every other node. The 2 × 4 and 4 × 4
  nodal weights were checked against the 2026 inputs.
- [C3D8](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_c3d8_cant_1x4.inp):
  one brick across the width. The 2 × 4 and 4 × 4 files split the load
  over three levels per face. For 8 × 16 interchange Y and Z as a consistent
  change of axes. Match the prescribed transverse constraint on one face
  except on 1 × 4. See [Abaqus solid elements](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-solidcont.htm)
  on selective volumetric integration. The operator projects divergence
  onto its cell mean, equal to the midpoint value on these affine bricks.
  **The public Hex8 default is unchanged.** Plain full integration
  misses the rounding gate on 1 × 4 and 8 × 16.
- [C3D10, 1 × 4](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_c3d10_cant_1x4.inp):
  five tetrahedra per brick, alternating diagonals. Constrain Z on the
  mid-width plane and apply equal shares to the four corners. AgentFEM
  **0.984944** versus **0.985**. The first LU solve missed the work gate
  (1.19e-7). LU-preconditioned GMRES at relative tolerance 1e-10 reduced
  the gap to 3.19e-8. The viewer reader checks 77 nodes, 20 quadratic cells,
  all displacement samples and stress retention after deformation.

Matching the table does not make the coarse first-order model accurate.
The ratio ought to be near one for a good beam approximation. These low
values expose parasitic shear stiffness. Compare with the independent
imposed-field check in `tests/test_hex_bending_resolution.py` and the
[elastic shell benchmarks](elastic_shell_foundation.md).

## Track B · distortions and locking (2026-12-18)

The experimental Hex8 matrix keeps the deviator at 2 × 2 × 2 points.
For each cell the bulk bilinear form is
`K_bulk (∫ div u)(∫ div v) / V`. The mean comes from the physical
gradients of the seven nonconstant Q1 monomials. Translating their
coefficients from the integration point to the reference centre reproduces
the same mean at every point. Both terms use one integration rule: a
development variant with two rules failed a scalar-work check even when
the matrix looked right. Rebuild for any geometry change.

On a warped cell, independently integrate the 24 divergence entries and
condense a constant pressure. Require matrix agreement (absolute 1e-9,
relative 1e-11), six rigid modes only and positive Jacobian. In the imposed
plane-strain bending test at ν = 0.4999, the ratio of discrete strain
energy to continuum strain energy is:

| Length × depth | Full Q1 | Cell-mean dilatation |
| --- | ---: | ---: |
| 4 × 4 | 79.343803 | 1.208387 |
| 8 × 8 | 20.585951 | 1.052097 |

Target 1. These are prescribed kinematics, not displacement errors.
The closed-form checks at ν = 0.3 and 0.4999 keep relative tolerance 1e-9.
Shear stiffness is still present. No claim of general pressure stability,
pointwise pressure recovery, finite strain or arbitrary material support.

### Quadratic cantilevers

[Abaqus Tables 1–3](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-linbending.htm)
use a unit end force split 1:4:1. Integrate a constant traction on the end
edge (−500 per unit area for unit thickness). Use 3 × 3 quadrature for both
interpolations. Source decks checked 2026-12-18:
[regular](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_cps8_cant_1x4.inp),
[parallel](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_cps8_paral_ang30.inp)
and [alternating](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/linbending_cps8_trap_ang15.inp).
For the latter at 15°, x15 and x815 **both** equal 5.276795; retain the
lower edge NGEN spacing and the straight middle row. A nominal alternating
15° mesh gives 0.996772 instead of the tabulated 0.959.

| Shape | Angle | Published CPS8 | Nodal S2 | Q2 control |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4 | 0° | .987 | .987289 | .987289 |
| 1 × 8 | 0° | .998 | .998273 | .998273 |
| Parallel | 15° | .998 | .997959 | .998030 |
| Parallel | 30° | .996 | .996246 | .997024 |
| Parallel | 45° | .988 | .988047 | .993740 |
| Alternating | 15° | .959 | .958552 | .994694 |
| Alternating | 30° | .985 | .984989 | .997159 |
| Alternating | 45° | .915 | .914503 | .993026 |

S2 has eight nodal displacement values per component on a Q2 coordinate
map. Its space is the Basix serendipity polynomial space with edge midpoint
values rather than moments. Compare with CPS8 to ±0.0005. Q2 has nine
nodes; compare with beam theory within 2%, not with CPS8. For visualization,
interpolate S2 exactly into Q2 on the reference cell. Both 45° trapezoid
outputs are read back, compared with the solved field at all display
points and warped with the original cell stresses retained.
Raw eight-node mesh import remains conditional.

## Reproduce

```sh
python -m pytest -q tests/test_quadratic_quad_bending.py tests/test_hex_bending_resolution.py
mpiexec -n 4 python -m pytest -q tests/test_hex_bending_resolution.py -k distributed_work
python -m pytest -q tests/test_static_vertex_load.py tests/test_uniform_hex_step.py tests/test_hex_bending_resolution.py tests/test_elastic_shell_project.py -o junit_family=legacy --junitxml=solid.xml
mpiexec -n 2 python -m pytest -q tests/test_static_vertex_load.py -k 'shared_nodes or mid_edge'
mpiexec -n 4 python -m pytest -q tests/test_uniform_hex_step.py -k limiting_cell
```

Local evidence, 2026-12-17: archive `bcc553f2`, macOS arm64, CPython 3.11,
FEniCSx, one OpenBLAS and OpenMP thread per rank. Built without dependency
downloads; development wheel SHA-256
`2245092e3f67412fdb82b1771c0207a1a90303ab8520cbd1e82c3601fa6c47eb`.
Installed to a fresh target, checked the package path outside the checkout,
disabled the repository pytest path injection, and ran the four suites above:
36 passed in 5.89 s with warm forms. The nine ratios and the limiting
time step matched source. Separate two- and four-process source checks
covered shared nodes, midpoint rejection and the
[Hex8 bulk limit](../hex8_uniform_strain.md#small-strain-elastic-workflow).
