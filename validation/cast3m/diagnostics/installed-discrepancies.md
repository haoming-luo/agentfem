# Three installed checks: why reproducible results still fail

Numerical revision `888f2f0256a1290a48ed955f838b262869bedd8a` · [machine-readable measurements](../evidence/2026-12-30/installed-patches.json).
The comparisons below use [pinned CEA inputs and sources](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39).
They do **not** substitute a Cast3M binary run. No current Cast3M result file was available for these problems.

| Check | Cause supported by the controls | Decision |
| --- | --- | --- |
| [ther3](../conduction/README.md) | One integration defect **and** incompatible face traces | Correct the former. Keep the three failed profile/power checks on the original connectivity. |
| [dyna8](dyna8/README.md) | Solid discretization, beam targets and frequency-window selection | Keep all six comparisons at <1%; only the first passes. |
| limitT3 | Near-incompressible displacement-only triangles; supplemental material setting | Keep signed peak rejection. Report the original material setting separately. |

## Heat: two independent errors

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
meshes its top with SURF. We use the documented explicit top facets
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

## What ran on each system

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
checks. The original and split runs remain distinct; doubling the prescribed
flux or dropping the source still makes verification fail.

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

Use `verify_brick_modes.py --compare` with two or more such reports.
The triangle control checks each displacement to 1e−13 m and each
signed cell stress to 0.01 Pa against a separate solve. The thermal
control compares every temperature to 1e−9 K and the actual signed
power to 1e−9 W. The brick control checks each pole to 1e−9 relative,
the band order, end displacement direction and density scaling.
These are numerical parity tolerances, **not** new physical gates.
