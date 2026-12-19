# L5 · NUMISHEET ’93 square cup drawing

This record and its figures describe the Hill48 baseline.
See the [separate Barlat–Lian assessment](barlat-lian-055.md) for the
new sheet model and independent tests.

**Two of three draw-in measurements are inside the experimental range.**
The transverse excess is resolved for this reconstruction. The diagonal
still exceeds the upper measurement by 1.278 mm. The strict experimental
check fails. The model ends at 40 mm under load, before tool release.

![Equivalent plastic strain from the accepted state](../../docs/assets/images/release055/AgentFEM-08-Strain.png)

[Model](../../examples/numisheet93_square_cup/case.py) ·
[inputs](../../examples/numisheet93_square_cup/README.md) ·
[audit](../../validation/spatial_shell/README.md#l5-square-cup) ·
[measurements and digests](square-cup-055.json) ·
[figure provenance](forming-media-055.md)

## Experimental comparison

[Metals 12 (2022), §6.1, Figs. 6–7 and Table 1](https://www.mdpi.com/2075-4701/12/1/52)
provides the tool drawing, input data and experimental extrema.
The separate adaptive solid-shell results in Table 1 are numerical predictions.
No tolerance has been added to the experimental extrema.

| Direction (mm) | Experiment | Published adaptive | Previous wheel | Current wheel |
|---|---:|---:|---:|---:|
| Rolling Dx | 26.75–29.60 | 27.93 | 29.412 | 29.137 |
| Transverse Dy | 26.75–29.58 | 27.73 | 30.054 | 29.216 |
| Diagonal Dd | 14.60–16.31 | 15.20 | 17.816 | 17.588 |

![Experimental intervals and three gauges](../../docs/assets/images/release055/AgentFEM-05-Draw-in.png)

## Why the transverse result changed

The old tool surfaces followed the director with a constant separation of
0.78 mm, even where the sheet thickened or thinned. For the new contact
model mass conservation at constant density gives t = t₀/J, where J is
the area stretch of the midsurface. At each trial point the two faces
follow x ± (t/2)d. The first variation includes both director rotation
and δt = −t δJ/J. The same expression is differentiated again for Newton
and used for the frozen release load. The pressure law still acts per
reference area. This is an approximation for nearly incompressible
forming. It ignores elastic volume change and through-thickness compression.

At 40 mm, the inverse-area estimate and the five-layer integral of actual
normal stretch differ by at most 0.0031 mm at the section integration
points in the offset-only control. That checks the approximation against
the computed material state. It does not validate the material law.

The following four runs share the same 28 × 28 quadrant, five section
points, rounded Hill ratios, steel hardening, friction 0.144, 16.6 kN
full holder force, penalties 12000 and 2400 N/mm³ and 0.18 mm maximum
draw increment. The original rolled opening also starts its flat at 42 mm.
The new 84 mm opening follows Fig. 6 with an assumed concentric 17 mm
plan radius and no lip fillet.

| Contact gauge | Holder | Dx | Dy | Dd | Peak punch (kN) |
|---|---|---:|---:|---:|---:|
| Fixed | Original | 29.412 | 30.054 | 17.816 | 59.894 |
| Fixed | 84 mm | 29.413 | 30.055 | 17.816 | 59.895 |
| Evolving | Original | 29.138 | 29.216 | 17.588 | 59.838 |
| Evolving | 84 mm | 29.137 | 29.216 | 17.588 | 59.838 |

Changing the holder alone moves Dy by less than 0.001 mm. Updating
the gauge alone reduces Dy by 0.838 mm. Repeating both changes together
confirms the attribution. Computing the yield ratios directly from the
three r-values changes all draw-in values by less than 0.0001 mm.

## Why the diagonal remains open

For the material line from the centre to the original corner, let L₀ be
its original length, L its deformed arc length and P its current span
projected onto the original diagonal. The identity

**Dd = L₀ − P = (L − P) − (L − L₀)**

separates the loss of projected span due to shape from length gained
by stretching. The reader evaluates the quadratic restriction of each
bilinear shell cell on its diagonal. Integrating with 12 and 24 Gauss
points agrees within 10⁻⁸ mm at full stroke.

| Path at 40 mm | Projection loss (mm) | Extension (mm) | Dd (mm) |
|---|---:|---:|---:|
| Fixed gauge | 33.247 | 15.431 | 17.816 |
| Evolving gauge | 33.268 | 15.681 | 17.588 |

At the computed shape, reaching 16.31 mm would require 16.958 mm of
extension. This is a kinematic shortfall, not an independently measured
experimental length. The corner drifts 0.688 mm sideways. Measuring the
intersection of the deformed boundary and fixed bisector gives 18.258 mm,
which increases the discrepancy.

![Local diagonal thickness comparison](../../docs/assets/images/release055/AgentFEM-09-Thinning.png)

[Ter Haar, Figs. 6.17 and 6.27](https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=133)
provides a second observable along OC. At about 50 and 54 mm from the
original centre the mean experiment reads roughly −0.13 and −0.11.
The computed cell-centre log thickness ratios interpolated at those
stations are −0.068 and −0.043. Near 66 mm the mean is about +0.06
versus a computed +0.145. These are approximate graph readings from a
separate study with its own test scatter. They locate a local mismatch
in thinning and thickening. They cannot uniquely separate material flow,
contact pressure and bending. No plotted reading is used for calibration.

## Discriminating checks

Each diagnostic below changes one item relative to the evolving-gauge,
original-holder control. All runs retain the same stroke and measurement
definition. The first four keep the Hill48 law.

| Control | Dx | Dy | Dd | Peak punch (kN) |
|---|---:|---:|---:|---:|
| 28 × 28 reference | 29.138 | 29.216 | 17.588 | 59.838 |
| 42 × 42 quadrant | 28.795 | 28.697 | 17.451 | 59.500 |
| 25 instead of 9 face samples per cell | 29.098 | 29.217 | 17.567 | 59.715 |
| Alternative published hardening curve | 29.193 | 29.266 | 17.624 | 60.066 |
| Isotropic control, all six yield ratios equal to one | 30.207 | 30.207 | 16.756 | 55.726 |

The alternative hardening input uses 565.3, 0.0103 and 0.2589 from
[ter Haar, Appendix F](https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=157).
It is only a sensitivity check. The 19.6 kN blank-holder force in
[Carleer, Table 6-1](https://ris.utwente.nl/ws/portalfiles/portal/6087790/phd_thesis_1997_carleer.pdf#page=104)
belongs to another setup. It was never substituted for 16.6 kN.

The isotropic negative control reduces Dd but loses both axial gauges.
The contrast points to sensitivity to directional plastic flow. A higher
contact integration order or the alternative hardening input alone does
not account for the remaining excess. The mesh comparison shows
discretization sensitivity. It does not establish convergence.
A defensible next material test requires independent biaxial or shear
measurements and a check against the full OC profile as well as all three
draw-in gauges. Keep the anisotropy, friction and holding force fixed
when changing the discretization.

## Numerical controls

The installed arm64 wheel uses Python 3.11, DOLFINx 0.11 and one rank.
A bordered Newton system balances the shell and the floating holder
while the punch moves and the die stays fixed. Each rejected trial
restores material and tool state. The sheet has no support in Z.

The 240 frames include the initial state. Peak full punch force is
59.837 kN and the terminal force is 50.581 kN. The maximum quarter-force
error and vertical imbalance are both below 0.6 µN. Peak sampled
penetration is 0.0514 mm rounded up, about 6.6% of nominal thickness.
Restart at 15 mm in a fresh process reproduced 140 subsequent tool
rows and all exported fields exactly, including five section layers.
The independent reader checks the installed result against the HDF5
fields and keeps the strict three-gauge command separate from CI.
