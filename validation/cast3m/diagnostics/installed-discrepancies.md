# Three installed checks: why reproducible results still fail

Current [mixed and cross-platform checks](../evidence/2026-12-30/mixed-plane-installed.json) · [baseline measurements](../evidence/2026-12-30/installed-patches.json).
The comparisons below use [pinned CEA inputs and sources](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39).
They do **not** substitute a Cast3M binary run. No current Cast3M result file was available for these problems.

| Check | Cause supported by the controls | Decision |
| --- | --- | --- |
| [ther3](../conduction/README.md) | One integration defect **and** incompatible face traces | Correct the former. Keep the three failed profile/power checks on the original connectivity. |
| [dyna8](dyna8/README.md) | Solid discretization, beam targets and frequency-window selection | Keep all six comparisons at <1%; only the first passes. |
| limitT3 | Near-incompressible displacement-only triangles; supplemental material setting | Keep signed peak rejection. Report the original material setting separately. |

## Heat: two independent errors

The [follow-up](../evidence/2026-12-30-traces/README.md) separates the
source moment, interface jump and point reading, and checks both modal
band indices and measured tip motions. No historical result is replaced.

The gradient of `T = x z` on a unit right prism is `(z, 0, x)`. Its squared
norm integrates to 1/6 + 1/12 = **1/4**. UFL 2026.1 discounted both
derivatives as if differentiation lowered the degree in both factors.
The automatically selected centroid gave 0.180556 and only 3 independent
scalar stiffness modes instead of 5. Repairing the default degree for
first-order prism geometry restores 5 scalar and 12 elastic modes.
Variable coefficients still contribute to the order. Keep custom rules,
explicit degrees and higher-order geometry unchanged. CEA's
[TPRI6A](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/tpri6a.eso#L60-L98)
likewise uses six Gauss points, not just the centroid.

| Same coordinates and loads | F4, convection °C | Base power W | Maximum profile error K |
| --- | ---: | ---: | ---: |
| Centroid on prisms (reproduces prior wheel) | 100.125738 | 4494.207 | 1.189912 |
| Corrected default | 100.114393 | 4494.719 | 0.995551 |
| Five-point PYR5 quadrature control | 100.125574 | 4494.475 | 1.038423 |
| Corrected plus common affine traces, diagnostic only | 100.000000 | 4500.000 | <1e−9 |

The [input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther3.dgibi#L101-L217)
meshes its top with SURF. The preceding controls use the documented explicit top facets
(one quad and two triangles). The five-point row reconstructs only the
[PYR5 rule](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/tpyr5a.eso#L38-L85);
it is not a complete reproduction of Cast3M meshing or quadrature.

On a split face uniform flux loads the quad corners in quarters. Two
triangles give thirds on the diagonal and sixths on the other corners.
The imbalance per corner is 1/12 of the face load: **187.5 W** with
convection or **2.5 W** with imposed flux on either horizontal interface.
The assembled heat balance closes against the *actual* boundary temperature;
the shortfall relative to 4500 W is not lost energy. Constraining the two
diagonal averages to agree on each of these three parallelograms removes
the residual of the exact linear field. The separate matching-mesh control
passes too. Neither control changes the verdict on the original mesh.
All three F4 readings pass the original 1.2% limit. The nodal source delivers
17.25 W, versus 12 W when restricted to whole cells.

### SURF reconstruction, not a native Cast3M run

Pinned 2019 source paths below are relative to `sources/`. The ordered
segments (`fuseli`, `avtrsf`) give A-B-E-C-D-F. Corner cutting
(`transf:94–139,362–411`) predicts FAB, FBE, FEC, FCD on both ends;
the quality 0.533 exceeds the 0.4 flip threshold in `amelio`. No interior
point is inferred. Only the six prescribed bottom temperatures matter.
At the top, convection uses MOD2. FLUX uses the MOD1 envelope filtered
by supported nodes (`flumas:78–148`, `extrel:527–603`), not the MOD2
triangles. In perimeter order the convection area weights are
(0.25, 0.5, 0.5, 0.5, 0.25, 1) m²; flux loads are
(7.5, 7.5, 12.5, 10, 5, 17.5) W.

For `ther3.surf` in `verify_mixed_patches.py`, F4 is 100.780805, 11.202947 and 10.258993 °C, all within
1.2%. The convection skin adds a fourth mismatched trace. Convection power
is 4488.752 W, maximum profile error 2.22050 K. Matching all four traces
in the independent diagnostic recovers 4500 W and the linear profile.
The imposed flux profile still fails by 0.013761 K. No checks were removed.
The other possible diagonal pairs BF/ED, AE/FC and AE/ED give 99.729200,
99.221606 and **97.926028** °C respectively. The last fails. Do not select
a triangulation by comparing its temperatures to the target.

The 17.25 W ordinary nodal source is not necessarily identical to SOUR.
In `chalvs:120–133`, `chame1:201–203` and `chame3:130–139`, the input
is evaluated on the thermal Gauss support. `chama3:98–144` appears to
multiply the local consistent matrix by these values indexed by local
node (capped at the number of samples). Reconstructing this **separate**
hypothesis in MANU order gives 12 + 3 + 2.177382 = 17.177382 W.
With the five-point pyramid rule this would give F4 = 10.256108 °C.
Neither this reconstruction nor the deck's full-height 10.36 °C reference
is a reason to change the general heat-source operator.

## Dynamics: compare the same poles before changing the eigensolver

The three windows contain 2, 3 and 2 poles. Taking two from each omits
the 90.116 Hz second strong-axis bend and compares a 130.489 Hz axial
mode to 105 Hz. The 129.6 Hz slot receives a third weak-axis bend.
[The detailed comparison](dyna8/README.md) keeps the selected indices
1, 2, 3, 4, 6 and 7. The beam-target assignments are interpretations,
not branch names supplied by the deck.

[Independent tensor-product Ritz assembly](dyna8/solid.py) uses neither
AgentFEM nor its shape function tables. It reproduces all nine roots in
the same serendipity space. Even the conforming upper estimates for
poles 2 and 3 are below the lower 1% limits. Enriching the 3D space
moves torsion from 65.702 to 60.879 Hz; allowing root warping in that
sector moves it to 59.630 Hz but **changes the support**. No mass
lumping, retuning of supports or target-based reordering is justified.

## Plane strain: changing the material changes the question

[CEA testICT3](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/testICT3.dgibi#L33-L55)
uses Poisson ratio 0.485. The limitT3 stress test uses 0.4999. The original
bands are strict: <30% for corner displacement, <20% for the **maximum
signed** mean stress, including the out-of-plane stress.

| 10 × 10 squares, uniform diagonal | Corner μm | Maximum kPa | Verdict |
| --- | ---: | ---: | --- |
| 0.485 | 10.7918 | −85.751 | Both pass |
| 0.4999 | 10.7001 | +241.181 | Stress fails against −100 |

The [independent CST assembly](../../portability/triangle_reference.py)
splits hydrostatic and deviatoric loads. At the peak they contribute
−100.616 and +341.797 kPa respectively. The deviatoric solution has
zero exact dilation. Its linear nodal interpolant has alternating
dilation ±pβh/(2μ); the spurious volumetric energy relative to the exact
deviatoric energy rises from 0.03094 to 4.68719. This ratio describes the
**interpolant**, not the final solved field. It identifies the locking
mechanism. The solved stress still oscillates at 40 × 40 (+406.382 kPa).

[CHANGS](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/changs.eso#L26-L44)
also motivates a separate alternating-diagonal test. Its peak changes
to +324.561 kPa; it does not resolve the failure. Actual DALL node ordering
is not asserted. Separately, pressure-projection P1/P1 and Taylor–Hood
P2/P1 controls give peak nodal mean stresses −98.885 and −99.970 kPa
at 0.4999. They are not substitutions for the original T3 check.

### Alternating columns: a second installed control

The 2019 DALL construction (`prdall → dallos → blocos → q4crgr →
q4crsp → changs`) indicates alternating columns, starting with the
lower-left to upper-right diagonal. For ten columns each row repeats.
Verified 121 nodes and 200 triangles per run using the saved connectivity.
This is a reconstruction, not a mesh exported by Cast3M.

| Alternating grid | Corner μm (error) | Signed peak kPa (error) | Strict result |
| --- | ---: | ---: | --- |
| Original 0.485 | 10.976026 (26.09%) | −84.2321 (15.77%) | Both pass |
| Extra 0.4999 | 2.813769 (81.24%) | +324.5606 (424.56%) | Both fail |

For this affine linear plane-strain triangle only, the ICT3 volumetric
B-bar correction is zero: the constant gradient equals its element mean
(`rigi2`, `sigma1`, `bbcal2`, `bmatst`, `bbar`, branch 691).
Changing diagonal orientation changes locking and oscillations, not the
target. The following comparison includes both grid orientations and
the reconstructed thermal surface on all three platforms.

## Mixed plane strain on the reconstructed grid

At ν = 0.4999 the corner and signed mean targets are 14.999 μm and −100 kPa.
Hold the alternating 10 × 10 grid, supports, traction, elastic constants
and both thresholds fixed. Change only the interpolation:

| Approximation | Corner μm (error) | Signed peak kPa (error) |
| --- | ---: | ---: |
| Displacement T3 | 2.813769 (81.24%) | +324.5606 (424.56%) |
| P1/P1 with local pressure projection | 14.862889 (0.907%) | −99.0790 (0.921%) |
| Taylor–Hood P2/P1 | 14.980500 (0.123%) | −99.9711 (0.0289%) |

The mixed fields use compression-positive pressure, so the signed peak is
`max(-P)`, not an absolute maximum or a gradient recovered from displacement.
Both mixed runs pass. **Neither is a passing result for the original T3.**
See [how to select a mixed pair](../../../docs/reference/solid_verification_extensions.md#plane-strain-close-to-incompressibility)
and the [mixed elasticity formulation](https://ferrite-fem.github.io/Ferrite.jl/stable/tutorials/incompressible_elasticity/).

With only the deviatoric load, the exact field is
`u = (p β/G) ((y² − x²)/2, xy)`, with zero pressure. It satisfies both
restraints at finite bulk modulus. At ν = 0.485 and 0.4999 the quadratic
solution must match every displacement to 1e−13 m and pressure to 1e−4 Pa.
For the full load at ν = 0.4999 and 0.499999, refine 5 → 10 → 20 → 40:
P1/P1 must reduce both errors at each refinement and the last two P2/P1
readings must agree to 1e−6 relative. These are extra tests, not CEA gates.

Two mechanisms matter. Independent constant-strain assembly reproduces
the locked displacement field. Separately, with SI units the pressure
block has tiny entries relative to the elastic block. Unscaled direct
solves could reject a well-posed mixed system. Default mixed LU now solves
`D A D y = D b`, `x = D y`, with `Dᵢ = 1/√|Aᵢᵢ|`. Both original and scaled
relative residuals are checked at 1e−9. No pressure pin, fitted bulk
modulus or automatic element substitution.

**Additional cancellation regression.** For a unit right triangle with
prescribed displacement and no external force, the free mechanical RHS
cancels while its internal terms are of order 10⁵. For imposed vertical
strain −2a, zero horizontal stress requires pressure `2a E / (3 (1 − ν))`.
A residual divided by the tiny lifted load alone can reject this solution.
PETSc first reuses the existing factors for one correction. If the physical
load-relative check still fails, both backends require every row to fit
the [LAPACK roundoff bound](https://www.netlib.org/lapack/double/dgerfs.f)
`(row entries + 1) ε (|A| |x| + |b|)`. The scaled check remains mandatory.
This additional control postdates the 60397fe1 receipts.

## Installed comparison at fefdbea7

The [Windows build](https://github.com/haoming-luo/agentfem/actions/runs/52690409694)
and both PETSc wheels use the same revision. The two Windows installs
(conda-forge and TUNA) returned identical operator, thermal/plane-strain,
modal and nodal-field files. The Windows pack matches all 633 keys in the
Mac pack from 60397fe1; no form or compiler input changed between these
runs. All five installed reports pass the 68 operator checks and agree
on all nine poles. Only one of the six beam targets passes.

The prescribed-displacement test above covers three Poisson ratios on
each route. Maximum absolute errors are 1.28e−21 m and 4.37e−10 Pa
(rounded up). A separate Mac check imposed shear, distorted the interior
mesh, switched SI to N–mm–MPa and translated the supports. The 24 combinations
per route passed on PETSc (one and two ranks) and serial without JIT.
Explicit MUMPS selection was verified on Mac PETSc for all six field pairs.
See `follow_up` in the [installed receipts](../evidence/2026-12-30/mixed-plane-installed.json)
for the package hashes, full-field errors and separate archived case verdicts.

## Earlier comparison at 60397fe1

The [native Windows workflow](https://github.com/haoming-luo/agentfem/actions/runs/52686961512)
used one candidate with two dependency channels. Both ordinary installs ran
seven templates and the same operator, thermal, modal and plane-strain probes
as the two PETSc wheels on macOS and Linux. macOS additionally ran without JIT.
The [receipts](../evidence/2026-12-30/mixed-plane-installed.json) record the
package identities, controls and the scope of this comparison. The largest
spread over the five reports was 1.99e−15 m for corner displacement and
7.85e−6 Pa for the signed stress readings (rounded up). All nine solid
frequencies agree within 5.89e−11 Hz; the six theoretical verdicts are unchanged.

The [earlier Windows failure](https://github.com/haoming-luo/agentfem/actions/runs/52685036118)
reported an element mismatch without its key. A separate Linux replay varied
OpenBLAS dispatch and reproduced the mismatch for nodal Hex20. Tiny differences
in the custom basis straddle a [Basix hash truncation boundary](https://github.com/FEniCS/basix/blob/v0.11.0/cpp/basix/finite-element.cpp#L1668-L1707).
Keep the [DOLFINx identity check](https://github.com/FEniCS/dolfinx/blob/v0.11.0/cpp/dolfinx/fem/utils.h#L461-L475).
For this specific mismatch on coefficient-free bilinear forms, assemble
in the same serendipity space with edge moments, then transform the full
matrix back to nodal coordinates before imposing any constraints. The
new Windows runs matched the nodal hashes directly; only the separate
Linux replay exercised this recovery. It does not prove which element
failed in the original job.

## Earlier comparison at 888f2f02

The [Windows candidate job](https://github.com/haoming-luo/agentfem/actions/runs/52666006265)
installed the native Python 3.13 Conda build. macOS arm64 and Linux x86-64
(container) installed Python 3.11 wheels from one source archive at the
same revision. These checks use the same three physical controls on each
system, not a replay of all downloadable projects.

| Compared quantity | Largest spread across three platforms |
| --- | ---: |
| F4 across the three loads | 1.28e−13 K |
| Nine frequencies | 5.14e−11 Hz |
| Signed peak at ν = 0.4999 | 3.63e−7 Pa |

The **full archived projects** additionally ran on macOS and Linux. Their
three temperature tables (28 points each) differ by at most 1.57e−13 K;
200 triangle means by 4.99e−7 Pa. The minimum sign-independent MAC over
nine saved modes is 0.9999999999999986. Both systems reject the same nine
checks. The original and split runs remain distinct.

A later macOS installed replay (`fefdbea7`) separates two controls. Doubling
the applied flux from 20 to 40 W/m² also changes its analytical reference.
On the matched mesh, base power doubles from 60 to 120 W and the top
temperature goes from 11.2 to 12.4 °C. Both runs pass. On the original
connectivity the profile error doubles from 0.01376 to 0.02752 K; the same
three checks fail at **both** loads. Thus a nonzero exit alone does not prove
that doubling the load was detected. Omitting the heat source, with its
reference unchanged, independently fails source temperature, power and
first moment even on the matched mesh.

The native Windows and Mac control packs contain the same 626 unique
keys in 32 groups. The installed 68-value operator checks match on all
three platforms. On Mac, the full pack was also compared with separately
compiled JIT forms (346,226 scalar comparisons, maximum difference zero).
This last comparison is not a bitwise claim about different systems.

## Recheck the installed package

Run from the same checkout as the package, using a Python environment
with an installed wheel or Conda package. Replace `petsc` with `windows`
on native Windows. The guard rejects a runtime compiler or JIT.
Each environment writes its own receipts. Inspect the physical verdicts
even when the comparison itself succeeds.

```sh
python -E -s validation/portability/verify_mixed_patches.py petsc mixed_patches.json
python -E -s validation/portability/verify_brick_modes.py petsc brick_modes.json
python -I validation/cast3m/diagnostics/dyna8/solid.py brick_modes.json --enrich
```

Use `verify_brick_modes.py --compare` with two or more modal reports.
Pass the paths of the mixed reports to `validation/portability/compare_mixed_patches.py`
to check all pairs in physical units, including the expected T3 failures.
The triangle control checks each displacement to 1e−13 m and each
signed cell stress to 0.01 Pa against a separate solve. The thermal
control compares every temperature to 1e−9 K and the actual signed
power to 1e−9 W. The brick control checks each pole to 1e−9 relative,
the band order, end displacement direction and density scaling.
These are numerical parity tolerances, **not** new physical gates.

For a separate full-field comparison, write the baseline once. Copy its NPZ
to the comparison machine. Use a new output path per run.

```sh
python -E -s validation/portability/check_mixed_fields.py petsc reference.npz
mpiexec -n 2 python -E -s validation/portability/check_mixed_fields.py petsc two.npz --reference reference.npz
```

At fefdbea7, compare the exported Windows `mixed-fields.npz` with the same
`check_mixed_fields.compare` function. Match by coordinates rather than by
storage order. Six field pairs (P1/P1 and P2/P1 at ν = 0.485, 0.4999 and
0.499999) give 4,098 scalar readings per route. Relative to macOS single
rank, macOS and Linux (1/2/4 ranks), macOS without JIT and both native
Windows installs agree within 1.78e−15 m and 5.22e−5 Pa. The absolute
limits are 1e−13 m and 0.01 Pa. This tests field agreement, not restart
portability.
