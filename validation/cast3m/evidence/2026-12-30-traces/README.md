# Split thermal faces and frequency bands

[Installed results](installed.json) · [Review delta](review.tsv) · [Original checks](../2026-12-30-observations/README.md)

6cf18ce1, installed CPython 3.11 wheel, macOS arm64. Fourteen independent
conduction runs include the eleven previous inputs and three new controls.
All earlier verdicts, including each failed check, are unchanged. Neither
the controls nor the review score replace a failed measurement.

## ther3: what accounts for the 0.101 K?

The [input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther3.dgibi#L178-L304)
names a source region, applies SOUR to the full model and computes the
reference for uniform generation throughout the height. The
[SOUR warning](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/notice/sour.notice#L109-L111)
matters here. At fixed conductivity and base temperature, the mean rise
at a conforming insulated-sided top is the first moment of source power
about the base divided by kA, not simply a function of total watts.
Test the conduction equation with height z and integrate in z.

| Source definition | Power (W) | First moment (W m) | Mean rise on a continuous field (K) |
| --- | ---: | ---: | ---: |
| Full height, analytic target | 36 | 108 | 0.360000 |
| Upper cells only, separate control | 12 | 60 | 0.200000 |
| Upper nodes on the full volume, AgentFEM | 17.25 | 77.75 | 0.259167 |

For the original AgentFEM reconstruction, the [independent audit](../../diagnostics/ther3/moment.py)
gives F4 = 10 + 77.75/300 + 0.00065850 − 0.00083243 = **10.258993 °C**.
The last two terms are the integrated horizontal trace jumps and the
difference between F4 and the top mean. The moment accounts for 0.100833 K
of the 0.101007 K difference. This attribution applies to our nodal source,
not to an unobserved Cast3M executable. See the [Gauss-support alternative
and SURF reconstruction](../../diagnostics/installed-discrepancies.md).

The three original F4 readings pass the ≤1.2% limits. With vertex sharing
alone, convection power and both linear profiles fail: **10/13** in all.
The general solver now also rejects a split **load skin** by default.
A unit cube under uniform flux can otherwise give top values of 2/3 and
4/3 instead of 1 despite a small algebraic residual.

The opt-in affine trace keeps the cells and adds one equality per unique
planar split face. Equality of the two diagonal interpolants at their
physical intersection removes the non-affine corner mode. This is a
restriction, not the [enriched hybrid element construction](https://arxiv.org/abs/1605.02626).
The matching split mesh and constrained trace are separate controls:
both give 4500 W and 60 W, with maximum linear profile error below
4e−13 K. Doubling the flux gives 120 W and 12.4 °C; removing the source
fails exactly its three checks. Do not infer accuracy for curved or
general nonmatching meshes.

## dyna8: what did the interval select?

The [cantilever](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/dyna8.dgibi#L28-L127) uses CU20, not a
one-dimensional beam. [ELQUOI](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/elquoi.eso#L660-L666)
assigns 27 points; see [DONRED](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/donred.eso#L636-L669)
and the consistent [mass integration](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/masse2.eso#L159-L213).
The [VIBR notice](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/notice/vibr.notice#L170-L182)
and [CRTBAS](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/crtbas.eso#L226-L244) support taking the
lowest two poles per band. The first seven measured tip families are
Y, Z, Y, torsion, Z, axial, Y. The deck gives numbers, not mode labels.

| Band (Hz) | Selected global indices | Selected (Hz) | Omitted (Hz) | Errors vs original pair |
| --- | --- | --- | --- | --- |
| (0, 50] | 1, 2 | 8.471963, 16.516788 | — | 0.965%, 1.569% |
| (50, 100] | 3, 4 | 51.028662, 65.702124 | 90.116122 | 2.840%, 9.962% |
| (100, 150] | 6, 7 | 130.488518, 135.240089 | — | 24.275%, 4.352% |

The fifth comparison uses the axial mode, not the second Z bending mode.
Even that bending mode is far below the slender-beam estimate of 105 Hz.
The [beam controls](../../diagnostics/dyna8/README.md) distinguish shear
and rotary inertia. The [independent solid calculation](../../diagnostics/dyna8/solid.py)
matches all nine discrete poles within 3.16e−11 relative error. Enriching
the clamped solid lowers the second Z bending estimate to 88.249929 Hz.
Freeing end warping changes the problem. **1/6** passes at strictly <1%.
Keep the stiffness, mass, support and comparison order. New interval
metadata exposes selected positions and incomplete eigenvalue clusters;
the cantilever tip classifier stays in the verifier.

## Replay

From the repository root, in an installed environment, use fresh output
paths. In the [conduction project](../../conduction/README.md) replay
the arguments in `runs` with `agentfem run --local-runtime --run-id ID
--require-verified -- ARGS`. For `film` change only FILM from 15 to 30
in a separate copy. Expect exit 3 for nonempty failed lists, zero otherwise.

```sh
python -m validation.cast3m.diagnostics.ther3.moment validation/cast3m/conduction/outputs/conduction/baseline
python -E -s validation/portability/verify_brick_modes.py petsc brick_modes.json
python -I validation/cast3m/diagnostics/dyna8/solid.py brick_modes.json --enrich
python -E -s validation/portability/verify_mixed_patches.py petsc mixed_patches.json
```

With a matching precompiled pack, repeat both probes using `emulate`
instead of `petsc` and fresh paths. Run `verify_brick_modes.py --compare`
and `compare_mixed_patches.py` on the respective pairs. The two local
paths agreed on all F4 readings and powers. Five earlier reports were
rechecked for the spectrum and intervals only. This is not a new native
Windows or Linux run or a Cast3M execution.
