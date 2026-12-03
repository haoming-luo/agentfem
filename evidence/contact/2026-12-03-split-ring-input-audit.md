# Steel mid-ring: unresolved 1.93 mm gap, input audit

Reproduce with `python tools/audit_nist_ring_inputs.py` in the solver
environment. It accepts no measured opening. Do not choose or combine the
following alternatives by their distance from Table 1.

| Input / observable | Evidence and limit |
|---|---|
| Pre-cut radius | [Steel study](https://doi.org/10.1016/j.msea.2005.02.017), §2.1: punch diameter 100 mm, die bore 110 mm. Fig 3a gives **relative** out-of-roundness on other rings, not absolute mid-ring radius. A nominal midradius of 51.4 mm is not a measurement. |
| Thickness | Original blank 3 mm. Fig 3b gives circumferential profiles of top and bottom rings, not the mid-ring. The eight depth settings in Fig 8 span 2.8 mm; the end gauge volumes were partially immersed. This supports the nominal input, not its precision as a specimen measurement. |
| Stress | §2.2 reports 0.5 mm depth resolution and a reversal correction for partial illumination. Correcting the diffraction shift does not provide pointwise surface stresses. Fig 8 is a half-circumference average; it is not a full circumferential and width-resolved stress field. |
| Opening | [Method cited as Ref 7](https://doi.org/10.1016/j.msea.2003.08.059), §3.3, Fig 12: straight chord, distinguished from missing arc length. Different **aluminum** specimen; its diameter and scanner precision cannot be transferred to the steel specimen. No verified steel inner/middle/outer lip, axial sampling or kerf convention located. |
| Independent procedure | [ASTM interlaboratory report RR:E28-1024](https://store.astm.org/rr-e28-1024.html) concerns Demeri tests. It does not document this specimen's geometry or establish that the steel paper followed a later protocol. |

Frozen nominal moment per unit width: **191.4267 N**. Integrating the
piecewise-linear intact stress times its lever arm gives **59.8733 N** from
the outer half and **131.5533 N** from the inner half. The outermost and
innermost 0.25 mm contribute 12.3047 and 64.2094 N, respectively. Net hoop
force is 1.400 N/mm; the cut-moment shell model assumes a self-equilibrated
closed ring and applies no hoop force. The numerical integration is exact
for the chosen interpolant; accuracy of the input profile is distinct.

| Single change, all others fixed | Computed gap (mm) |
|---|---:|
| Nominal shell, 128 circumferential subdivisions per half | 8.47073 |
| Classical linear free-ring solution with same moment and radius | 8.47348 |
| Same shell solution, width-averaged inner / outer lip | 8.24001 / 8.70145 |
| Truncated uniform 0.5 mm gauge response, inferred linear nodal profile | 8.72012 |
| Midradius 53.6 mm (hypothetical outer contact with die, not measured) | 9.21159 |
| Thickness 2.70 / 2.95 mm at fixed 51.4 mm midradius | 8.07401 / 8.80481 |

The gauge scenario is a sensitivity test, not a calibrated instrument model.
Thickness changes the integration domain as well as the stiffness; the
original depth coordinate remains fixed and constant continuation at the
last measured depth is unchanged. These scenarios are **not** additive
error allocations or statistical uncertainty bounds.

**Decision:** measured 10.4(2) mm remains outside the nominal prediction.
Mesh discretization and the choice among the modeled lip surfaces do not
explain it. The 11.8(4) mm published calculation uses the measured change
between intact and split stresses; it cannot supply the missing blind input.
No unique attribution is supported. To separate the remaining effects, obtain
the as-cut ID/OD and axial wall profile, calibrated gauge response and
pre-cut depth/angle/width stresses, and gap measurement landmarks/kerf
from the specimen record. Retain the failed physical gate; do not admit
two-sided die contact on this evidence.
