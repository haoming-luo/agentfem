# L5 · NUMISHEET ’93 square cup drawing

**40 mm draw completed. The force and restart checks pass. Experimental
agreement is partial.** This is the square cup, independent of the
NUMISHEET strip springback case. The stage ends under load. No tool
release or cup springback is included.

![Square cup from accepted frames](../../docs/assets/images/release055/AgentFEM-04-NUMISHEET93-Square-cup.png)

[Model](../../examples/numisheet93_square_cup/case.py) ·
[inputs and reconstruction choices](../../examples/numisheet93_square_cup/README.md) ·
[audit procedure](../../validation/spatial_shell/README.md#l5-square-cup) ·
[measured values](square-cup-055.json)

## Measured draw-in at 40 mm

The independent reader measures inward material displacement from
the undeformed HDF5 coordinates. The published intervals are experimental
extrema, not a statistical confidence interval or code acceptance tolerance.
[Metals 12 (2022), §6.1 and Table 1](https://www.mdpi.com/2075-4701/12/1/52)
reports both these extrema and a separate adaptive solid-shell simulation.

| Direction | Experiment (mm) | Published adaptive simulation (mm) | AgentFEM (mm) | Outside range (mm) |
|---|---:|---:|---:|---:|
| Rolling, Dx | 26.75–29.60 | 27.93 | 29.412 | 0 |
| Transverse, Dy | 26.75–29.58 | 27.73 | 30.054 | +0.474 |
| Original diagonal projection, Dd | 14.60–16.31 | 15.20 | 17.816 | +1.506 |

## Independent controls

The implicit calculation uses one quadrant of the 150 mm square steel blank,
a translating punch, a stationary die and an independently equilibrated
holder. There is no vertical support on the blank. The holding force ramps
to 4150 N per quadrant before drawing. A single bordered Newton system
updates the shell and holder. Its tangent includes moving tool geometry
and tangential friction. The shell and force residuals must both pass.
A rejected trial restores section history and never publishes a tool pose.

The installed 28 × 28 run on macOS arm64, Python 3.11 and DOLFINx 0.11
uses one MPI rank, five section points, Hill48 and a friction coefficient
of 0.144. Of 239 frames, one is the initial state and 238 are accepted
increments. Full peak punch force is 59.894 kN. The final force is
50.216 kN. Both numbers are simulation outputs. The maximum quarter
force-control error and maximum absolute sum of the three Z forces
are each below 0.000007 N. Maximum sampled penetration is 0.0523 mm
rounded up, about 6.7% of sheet thickness. These diagnostics describe
discrete equilibrium at the chosen penalty stiffness.

The installed-wheel regression ran 152 tests. Another 95 checks covered
the documentation and CI selection rules. The separate experimental
command exits with a failure for Dy and Dd as expected from the table.

Restoring the 15 mm checkpoint in a fresh process reproduces all 142
later tool rows and every exported point and cell array exactly,
including rotations and five layers of equivalent plastic strain.
This compares accepted field values, independent of HDF5 metadata.

## Sensitivity runs

All rows use the same steel, geometry, normal penalty 12000 N/mm³,
maximum post-seating increment 0.18 mm and 40 mm stroke. The second
and third rows isolate mesh sensitivity at a common tangential penalty.
The first two isolate the tangential regularization on the same mesh.

| Quarter mesh | Tangential penalty (N/mm³) | Dx (mm) | Dy (mm) | Dd (mm) | Peak punch (kN) |
|---|---:|---:|---:|---:|---:|
| 28 × 28 | 2400 | 29.412 | 30.054 | 17.816 | 59.894 |
| 28 × 28 | 140 | 29.292 | 29.943 | 17.756 | 59.935 |
| 35 × 35 | 140 | 29.263 | 29.872 | 17.696 | 59.743 |

Neither perturbation explains the full diagonal discrepancy. Two meshes
do not establish convergence. Before experimental qualification, check
the actual holder opening and rolled edge, the material-point versus
deformed-edge convention on the diagonal, the reported initial yield
versus hardening curve and fixed nominal versus evolving face thickness.
The model assumes symmetry, so it cannot assess asymmetric wrinkling.

The [figure record](forming-media-055.md) documents symmetry, field
selection, rendering and what may be inferred from the preview.
