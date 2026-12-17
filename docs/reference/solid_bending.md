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
  on selective volumetric integration. The test evaluates only the bulk
  term at the midpoint, where divergence equals the mean for these affine
  bricks. **The public Hex8 default is unchanged.** Plain full integration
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

## Reproduce

```sh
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
