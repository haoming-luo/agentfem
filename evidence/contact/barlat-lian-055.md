# L5 · Barlat–Lian sheet plasticity

**Numerical return and forming accuracy are separate checks.** Both original
edge gauges pass. The diagonal is still high for the directional sheet. Changing the yield surface
reduces the excess from 1.278 to 0.582 mm on the same 28 × 28 quadrant.
The [Hill48 record](square-cup-055.md) remains the baseline.
See the [paired mesh study](cup-stations-055.md) for the separate normal-anisotropy results.

![Equal-travel comparison from two HDF5 histories](../../docs/assets/images/release055/AgentFEM-10-Yield-Laws.png)

[Material and scope](../../docs/reference/plastic_shell_development.md#barlatlian-sheet-plasticity) ·
[Reproduction](../../validation/spatial_shell/README.md#barlatlian-material-and-shell-checks) ·
[Measured quantities and file digests](barlat-lian-055.json)

## What changed in the material return

The earlier sensitivity implementation rejected three single increments.
Two crossed the small-step fast-path bound inherited from Hill48. The
strain-based iteration also stalled or oscillated. Raising a step limit
alone would leave a failed local solve.

For the [1989 plane-stress locus](https://doi.org/10.1016/0749-6419(89)90019-3),
the new finite-strain implementation solves for three normalized stresses and
the plastic increment. A line search reduces the local residual at fixed
final deformation. Near first yield, a projected starting point can have
zero plastic increment and already meet the residual tolerance. The first
plastic correction is mandatory. The resulting Jacobian gives the consistent
tangent. If needed, the portable implementation solves the inverse metric
equation with the same material data and committed state. A failed trial
never changes accepted history.

- All three original single increments now pass in the native kernel.
  The automated comparison covers exponents 6 and 8, an independent
  stress reconstruction, flow direction, plastic work, the portable solve
  and central-difference tangent (relative norm limit 10⁻⁶).
- Uniform biaxial extension and compression across multiple hardening
  knots and the final plateau recover the analytic state at Δγ = 0.25.
  A finite-element patch checks the axial resultant at Δγ = 0.06.
  Other checks exercise a fixed sheet angle, failed trials, reversal
  and two-rank rollback including checkpoint recovery.
- 8,000 synthetic endpoints passed. The four groups share 2,000 imposed
  gradients and the same tabulated hardening. Maximum Δγ was 0.3763.
  Maximum relative yield discrepancy was 2.17 × 10⁻¹² and maximum
  |det Fp − 1| was 6.67 × 10⁻¹⁶ or less. These check integration only.
- A separate synthetic loading path combines linear extension with
  quadratic shear. Relative to 1,024 increments, one jump gives 32.79%
  and 33.86% differences in the final nominal stress for the two laws
  (m = 6 and 8). At 64 increments the differences are 0.396% and 0.398%,
  at 256 increments 0.079% and 0.079%. A converged single jump does not
  resolve a changing loading direction.

## Independent tensile and bulge measurements

[Banabic et al., NUMISHEET 2008, Tables 4 and 6](https://users.utcluj.ro/~banabic/documents/researchfields/NUMISHEET%202008_1.pdf)
give Y₀ and r₀, r₄₅, r₉₀ for DC04 and Ac121-T4. Use these four
measurements for each material, m = 6 for steel and 8 for aluminium.
Hold out the other three stresses. Values below are MPa.

| Sheet | Loading | Experiment | Hill48 | Barlat89 | Barlat error |
|---|---|---:|---:|---:|---:|
| DC04 | 45° tension | 166 | 170.05 | 164.15 | −1.11% |
| DC04 | 90° tension | 163 | 154.67 | 154.67 | −5.11% |
| DC04 | Equibiaxial | 192 | 185.89 | 163.09 | −15.06% |
| Ac121-T4 | 45° tension | 122 | 142.45 | 138.04 | +13.14% |
| Ac121-T4 | 90° tension | 121 | 132.41 | 132.41 | +9.43% |
| Ac121-T4 | Equibiaxial | 137 | 119.18 | 126.32 | −7.80% |

With r-based identification both laws give Y₉₀/Y₀ = 1/h.
They need not predict the same biaxial strength. In particular, DC04
shows a larger biaxial error with Barlat89. Neither dataset identifies
the NUMISHEET ’93 steel. No value from either sheet enters the cup.

## Fixed-input square cup

The [benchmark](https://www.mdpi.com/2075-4701/12/1/52) specifies 40 mm
travel, 16.6 kN full holder force, friction 0.144 and r = (1.79, 1.51, 2.27).
Use the supplied mean Swift curve as the rolling reference for both laws.
Keep the same 0.78 mm sheet, five layers, evolving face positions and
tool geometry. Compare the original material corner under load.
All measurements are in mm except force. The strict gate tests the
published intervals directly.

| Law and quadrant | Dx | Dy | Dd | Peak punch (kN) | Max penetration |
|---|---:|---:|---:|---:|---:|
| Experiment | 26.75–29.60 | 26.75–29.58 | 14.60–16.31 | — | — |
| Hill48, 28 × 28 | 29.137 | 29.216 | 17.588 | 59.837 | 0.05139 |
| Barlat89, 28 × 28 | 29.217 | 29.273 | 16.892 | 57.189 | 0.05182 |
| Barlat89, 42 × 42 | 28.790 | 28.685 | 16.725 | 56.774 | 0.05533 |

On the matched 28 × 28 pair, Dd equals projection loss minus material-line
extension. The projection loss changes from 33.268 to 33.252 mm, while
extension increases from 15.681 to 16.360 mm. The extra 0.679 mm of
stretch accounts for most of the 0.696 mm change in draw-in. Moving
from 28 to 42 with Barlat89 changes the projection loss by −0.231 mm
and extension by −0.064 mm. This is a distinct discretization effect.

Along the original diagonal the estimated log gauge strain at 46, 50,
54 and 66 mm changes from (−0.102, −0.068, −0.043, +0.145) to
(−0.125, −0.064, −0.043, +0.146). The approximate experimental mean
in [ter Haar, §6.4.4.3, Fig. 6.27](https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=133)
is (−0.132, −0.130, −0.112, +0.063). The first station improves,
but thinning near 50–54 mm remains too small. These plot readings are
diagnostics only. The experiments used different equipment.

### Controls retained separately

- Restart at 15 mm reproduces all 141 subsequent tool records and
  exported fields exactly for the 239-frame Barlat89 baseline.
  Maximum quarter vertical imbalance is 2.54 × 10⁻⁷ N or less.
- Halving the maximum draw increment from 0.18 to 0.09 mm gives
  454 frames and 29.210 / 29.275 / 16.893 mm. The diagonal changes
  by 0.0011 mm.
- Doubling both penalty stiffnesses reduces peak penetration to 0.02907 mm
  but moves Dd only +0.0042 mm, to 16.896 mm.
- The distinct 19.6 kN setup appears in the
  [FEBio example](https://febio.org/knowledgebase/case-studies/structural-mechanics/reactive-plasticity-benchmark-problem/)
  and [Oudjene, §3.5.1](https://docnum.univ-lorraine.fr/public/INPL/2005_OUDJENE_M.pdf#page=92).
  Varying only holder force to this value gives 28.947 / 28.957 / 16.793.
  It cannot count against the original experimental gate.
- P2/CR1 triangles with 14 and 21 subdivisions per side completed the stroke
  but failed the unchanged 0.078 mm numerical penetration screen at 0.1354
  and 0.1007 mm respectively. No experimental pass is assigned.
