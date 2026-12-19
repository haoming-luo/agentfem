# NUMISHEET ’93 · square cup drawing

A 150 × 150 × 0.78 mm steel blank sits between a stationary die and a
force-controlled holder. A displacement-driven punch draws the cup 40 mm.
The mesh covers one quadrant. It has no supports in Z. The contact forces
on the two physical faces must balance. Run in serial with the compiled
sheet update for practical turnaround.

**Material comparison.** Keep the default `YIELD_MODEL = "Hill48"` to
reproduce the original baseline. In a fresh copy set `YIELD_MODEL = "Barlat89"`
to use the associated Barlat–Lian law with exponent 6. Both paths use the
same three measured strain ratios and hardening table. The mean Swift curve
stands in for rolling-direction hardening. Do not carry a checkpoint
between laws. For mesh checks change only `n` in `build` (28, 42, 70).
The [comparison record](../../evidence/contact/barlat-lian-055.md) reports
the three gauges separately.

```sh
agentfem run --name checked
agentfem verify outputs/001-checked/result.json
agentfem run --name continued -- --resume outputs/001-checked/restart/draw15.json
```

Use a fresh project directory. To stop after the first 15 mm, append
`-- --until 15` to the first run. Keep the checkpoint JSON together with
all five sibling archives. Open results.xdmf alongside results.h5. The
path coordinate runs from 0 to 1 for seating, then equals 1 + stroke in mm.
The punch moves down, and the holder can lift against the clamp load.
Tool records give signed quarter forces on the sheet. Multiply by four
for axial full-tool forces. Horizontal components cancel by symmetry.

**What to compare.** X follows rolling, Y is transverse. Measure the
inward movement at (75,0) and (0,75) and the projection of the original
corner displacement on the inward 45° diagonal. The third measure is a
material-point convention. Tracking an intersection with the deformed
edge may give a different value under anisotropy. Only the 40 mm state
is compared with the experimental ranges. This path ends under load.

**Sources and reconstruction.** [Metals 12 (2022), §6.1 and Table 1](https://www.mdpi.com/2075-4701/12/1/52)
gives the steel, dimensions, stroke, friction, holder force and ranges.
See also [Danckert, 1995](https://doi.org/10.1016/0924-0136%2894%2901399-L)
and [the tool sketch](https://www.nipponsteel.com/en/tech/report/nsc/pdf/6706.pdf#page=2).
The 70 mm punch and 74 mm opening have plan radii 10 and 12 mm, working
edge radii 8 and 5 mm. The holder has an 84 mm opening
with no edge fillet per Fig. 6. Its assumed 17 mm plan radius shares the
die corner centre and is not dimensioned in the drawing. The input curve uses the printed
Swift equation from zero plastic strain (about 157 MPa), without shifting
it to match the separately reported 173.1 MPa mean yield stress. The
Hill48 yield ratios follow from the reported r-values 1.79, 1.51, 2.27.
The two unmeasured transverse shear ratios default to one.
The penalties, time stepping and quarter mesh are numerical choices.

All three contacts use the same isochoric face offset, t₀/(2J), with J the
current midsurface area divided by reference area. This neglects elastic
volume changes. The section still integrates over reference layers.
The symmetry planes suppress asymmetric modes. This reconstructed
benchmark has a [separate experiment and numerical assessment](../../evidence/contact/square-cup-055.md).
See the [independent audit](../../validation/spatial_shell/README.md#l5-square-cup).
