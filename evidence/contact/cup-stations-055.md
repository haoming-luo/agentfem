# NUMISHEET ’93 · what changed the diagonal draw-in?

**All three end gauges fall within the experimental ranges on two meshes
with normal anisotropy.** Retaining the three directional r-values gives two
of three on every mesh. Both use the associated Barlat–Lian law with m = 6.
The original three-direction calculation remains the reference.

![Three meshes and both material assumptions](../../docs/assets/images/release055/AgentFEM-11-Cup-Stations.png)

[Paired measurements and digests](cup-stations-055.json) ·
[Run and audit](../../validation/spatial_shell/README.md#compare-directional-and-normal-anisotropy) ·
[Material tests and original misses](barlat-lian-055.md)

## Independent basis

[Danckert (1995)](https://doi.org/10.1016/0924-0136%2894%2901399-L)
describes the international square-cup experiment. The three intervals
below are the reported experimental extrema in
[Metals 12 (2022), Table 1](https://www.mdpi.com/2075-4701/12/1/52).
The same table reports 29.22, 29.21 and 16.02 mm for a 70 × 70 solid-shell
calculation. That is a published prediction, separate from the measurements.
The intervals are a project acceptance test, not manufacturing tolerances.

[Hama et al., Table 1](https://www.jstage.jst.go.jp/article/matertrans/49/2/49_P-MRA2007885/_pdf#page=3)
report r = 1.77 for this steel benchmark. [Yao et al., §§3.3.1–2 and Fig. 5](https://ampl.mech.northwestern.edu/docs/hy_jc_ijmtm99.pdf#page=8)
use a transversely isotropic sheet and Barlat with exponent 6, and examine
diagonal thickness. These studies motivate the additional hypothesis.
We kept our friction and tooling instead of copying their complete setups.

We tested this hypothesis **after** observing a high diagonal draw-in.
The conventional mean (1.79 + 2 × 1.51 + 2.27)/4 = 1.77 follows directly
from the original tensile data. No fit to cup measurements was performed.
Setting all three r-values to this mean preserves normal anisotropy and
removes planar anisotropy. For symmetric tools Dx and Dy then coincide by
construction. Three interval checks do not supply three independent
validations of anisotropy. This model cannot predict directional earing.

## Full 40 mm stroke under load

| Material input | Quarter mesh | Dx (mm) | Dy (mm) | Dd (mm) | In range |
|---|---:|---:|---:|---:|---:|
| Experiment | — | 26.75–29.60 | 26.75–29.58 | 14.60–16.31 | — |
| Directional | 28 × 28 | 29.217 | 29.273 | 16.892 | 2/3 |
| Directional | 42 × 42 | 28.790 | 28.685 | 16.725 | 2/3 |
| Directional | 70 × 70 | 28.447 | 28.106 | 16.657 | 2/3 |
| Normal | 28 × 28 | 30.056 | 30.056 | 16.353 | 0/3 |
| Normal | 42 × 42 | 29.536 | 29.536 | 16.174 | 3/3 |
| Normal | 70 × 70 | 29.094 | 29.094 | 16.097 | 3/3 |

The six projects use identical tool geometry, friction 0.144, full holder
force 16.6 kN, Swift hardening, five section points and solver controls.
The two refined normal-anisotropy solutions differ by 0.442 mm on the edges
and 0.077 mm on the diagonal. Agreement with the intervals does not
establish mesh convergence. The finest normal run contains 315 frames.
Peak punch force was 53.019 kN, maximum sampled penetration 0.03646 mm
rounded up and maximum quarter vertical imbalance below 0.000016 N.
A new process restarted the 42 × 42 normal case at 15 mm and reproduced
all 145 remaining frames and tool rows exactly.

## Where the difference arises

On the 70 × 70 grid, diagonal projection loss changes from 32.927 to
32.926 mm. Extension of the same material line increases from 16.270 to
16.829 mm. Subtracting extension from projection loss accounts for the
0.561 mm decrease in Dd. The difference between radial and projected
measurements for the directional case is below 0.001 mm at 40 mm.

[Ter Haar, Table 6.3 and Fig. 6.27](https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=131)
report experiment averages for the change of radius. At 15 mm the mean
diagonal value is 3.24 mm. The fine-grid directional and normal solutions
give 3.536 and 3.312 mm. At 40 mm they give 16.656 and 16.097 mm against
a mean of 15.36 mm. These means are diagnostic. Only the original
40 mm projections enter the interval tests.

At 50 mm along the original diagonal the estimated log thickness strain
is about −0.048 and −0.053 respectively, versus approximately −0.13 from
the experimental curve. Both solutions concentrate thinning closer to
the punch. Local strain validation and the directional discrepancy remain
open. Independent shear and biaxial data for the same sheet would help
distinguish an inadequate yield surface from contact and shell errors.
