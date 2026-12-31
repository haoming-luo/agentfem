# 0.6.3 · Installed verification, 31 December 2026

**Initial decision: hold for review.** [6153f720](https://github.com/haoming-luo/agentfem/commit/6153f7207a09f0a17ba3498d5b35c8ac74f4337e)
is the tested development build. See the [subsequent review](#review-disposition).
Intake stops at the [164 input decks](../../ledger.tsv).
A passing model check does not certify identical fields or prove agreement
with a new Cast3M run. No paired Cast3M 2026 executable results were used.

The ledger has **161 scoped checks and three rejections**: ther3, dyna8
and equ_chaleurVF2_dirneummixte. Nine of the 161 are reconstructed-grid
controls. The additional limitT3 rejection belongs to a stress test, not
a fourth original input. Do not report a pass rate for 164 reproductions.

## What ran

macOS arm64 and Linux x86-64 (an isolated translated container, not
bare-metal timing) installed separate CPython 3.11 wheels built from the
same Git archive. Both verified 983 installed files and four native modules.
[Builds, failed checks and controls](installed.json) · [Platform reports](platforms.json).

| Scope | Result on each host | Limit |
| --- | --- | --- |
| Original nine batches | 78 decks, 80 runs, 234/234 checks including 34 strict | Historical migration rejected on both hosts. |
| Installed library | 133/136 projects; 143/146 runs; 662/671 scientific and 20/20 runtime checks | Includes the 75 downloads, all 266 checks passed. |
| Batches 15–16 | 14 projects for 13 inputs, 45/45 at `nominalbase` | Not the subsequent negative run. 141 quantities, 217 components and 19 attachments compared. |
| Regular Q2 control | 14/14 including runtime | Separate `ther4` grid, not a replacement for `ther3`. |
| Finite-volume controls | 9/10 on reconstructed grids | No claim about original grid files. |

These rows overlap. Join [replay.tsv](replay.tsv) to the
[input and verdict index](../2026-12-30-observations/installed.tsv) on
**project and variant**. Each result digest and embedded run ID was checked.
Both hosts used the same scripts, project manifests and arguments. All 691
claim decisions matched, including the same nine rejections. Ten computed
reference values or absolute limits differed in their last digits; their
keys are retained. The late batches have three different input fingerprints
and 19 non-identical attachment byte streams across hosts. The maximum
frequency difference was 5.18e−8 Hz or less; the largest subspace angle
was 3.96e−9 rad. These are numerical comparisons, not byte identity.

## Native Windows and output

[Windows](https://github.com/haoming-luo/agentfem/actions/runs/52899298182)
passed package build, both ordinary installs and both fresh-user checks
without WSL or a compiler. The optional exchange job was not run.
Each ordinary install verified seven templates
and 673 forms in 85 modules. The four installed reports (macOS, Linux,
Windows conda-forge and Windows TUNA) agree on motion, brick modes, shell
patches, mixed elements and ten cell-heat decisions, including failed
references. This does **not** extend the [Windows project coverage](../2026-12-30-joint/README.md#platform-boundary)
to the full inventory.

Display geometry uses displacement even when U is omitted, reordered or
scaled. No unrequested U or UMAG is written. The no-JIT control read back
36 frames in 12 configurations, retained six distinct joint nodes and
rejected two invalid velocity inputs. A separate reader checked 24
nonuniform frames (maximum geometry error 2.78e−17 m). The first candidate
incorrectly rejected discontinuous linear displacement. The fixed build
recovered both `joi41` paths; the four signed openings match p/k =
2.38095238e−11 m and reversing the faces fails the independent check.

[Targeted Linux CI](https://github.com/haoming-luo/agentfem/actions/runs/52899303684)
passed, including documentation, lint and FEniCSx. Local Mac: 458 tests
passed, six conditional checks skipped in that invocation. The distributed
case ran in the 18-test two-rank suite and five recipe renders ran separately.
Portable shell restart passed 2→4 and 4→2 ranks. The distribution audit and
100 checks from the unpacked sdist passed. These are targeted checks, not
a full release CI. [Two first-use trials](../2026-12-30-joint/README.md#first-use)
on the earlier workflow remain separate from this reader exercise.

## Exceptions and stop rule

| Owner | Required disposition before sign-off |
| --- | --- |
| Numerical review | Keep [ther3 and dyna8](../2026-12-30-traces/README.md) out of unqualified agreement claims. All three F4 readings pass; convection power (4494.719 vs 4500 W) and two profiles fail. All nine poles agree across hosts, but only 1/6 beam targets passes in the prescribed band order. |
| Numerical review | Original testICT3 passes at ν = 0.485. The extra limitT3 at 0.4999 fails signed mean stress (+241.18 vs −100 kPa); alternating triangles miss both stress and displacement. Neither is an extra deck. The rebuilt mixed-boundary FV case misses both error (0.014196 vs 0.004) and order (1.352). Retain the failures and missing original mesh evidence. |
| Test engineering | Review the historical and cross-host differences below. Fix reproducibility or explicitly exclude the disputed comparison; do not change the physical limits or replace a failed artifact with a diagnostic. |
| Integration | Check the intended distribution and supported-platform scope, required full integration CI and exception decisions. Block on any unexplained regression on a supported path. Only retest affected paths after a fix. No new decks, methods or teaching projects this cycle. |

The 75 downloads match the earlier Mac build on Mac. Among the other 71
paths only ther3 exceeds the previous Mac comparison threshold, following
the PRI6 integration correction. Original checks have not been changed.
The downloads' strict Mac/Linux comparison **fails**.
The diagnostic screen uses the original
inventories and reports numeric changes over the 1e−9 scaled threshold,
changed axes, integer data or manifests separately from contract and
identity differences. This is a triage list, not a new acceptance gate.

- **rupt8:** 669 matched nodes, but 166 flipped diagonals changed 332 of
  1,242 triangles. Comparing piecewise constant membrane forces over common
  areas gave 1.20125% relative L2 difference. A diagnostic copy on each
  host read identical nominal points and connectivity. After a bijective
  node match and exact triangle matching (no interpolation), the relative
  L2 difference fell to 3.50e−15 and the K7 difference from 662.33 to
  1.30e−8 Pa√m. The Mac HDF5 reproduced the original bytes. Raw numbering
  still differed between hosts. Preserve the input mesh for portable replay.
- **Other downloads:** changing signs explains one dyna9 mode. Matching
  unordered roots of vibr6 bounds the difference by 2.75e−9 Hz, but does
  not establish mode tracking. comp2 and elas13 retain field differences.
  Restart digests in plas11 are not interchangeable.
- **Nine-batch archive:** a tied diagonal changed two rupt9 triangles after
  f8104d43, before this output fix. Both fracture checks still pass. The
  archived dyna7 and vibr6 differences also remain visible. All 204 Mac
  integration-point datasets match; Linux has five rule identity mismatches
  despite maximum scaled array error of 1.09e−12. Metadata rejection stands.

The [release rules](../../../../docs/product_roadmap.md) distinguish a
documented exclusion from a passed check. No merge or release is implied.

## Review disposition

The following decisions apply to the measured development builds, not
to CI or distribution approval. [Independent numerical checks](independent.json)
use the original data; no stored acceptance decision was overwritten.

* **Scientific scope.** Exclude all three rejected decks from reproducibility
  claims. Retain the ther3 point readings, not a claim of continuous heat
  flux across a nonmatching interface. The CU20 spectrum is independently
  supported; the beam targets are not six verified solid modes. Keep the
  [mixed-boundary FV discrepancy](../2026-12-30-joint/mixed-boundary.md)
  open: without the original mesh a solver attribution is unproven.
  Exclude claims of locking-free displacement-only T3 near incompressibility.
  [Mixed approximations](../../diagnostics/installed-discrepancies.md)
  have separate reference tests, not a waiver for T3.
* **Mechanics.** A 65-digit separated Q1 recurrence for dyna7 confirms the
  two reported low roots within 1.1e−13 Hz. For elas13 the independent
  eight-element calculation bounds the shear difference by 0.000151 N
  against a 10,034 N peak. Both moment balances meet 1e−7. In comp2 a weakly
  restrained in-plane rotation accounts for over 99.9999% of the squared
  displacement difference; the strain difference is at most 1.50e−15.
  Do not remove that rotation from the original comparison.
* **History.** plas8 and plas11 retain the accepted times and iteration
  sequence. Both residual peaks meet 0.001. Each checkpoint digest verifies
  locally. Five different integration-rule identities trace to floating-point
  weights, not reference locations. Recomputed raw hashes are correct;
  tensor moments through degree five per coordinate agree within 8.89e−16.
  Keep different identities incompatible.
* **Portability.** Support the stated observables on their tested routes.
  Exclude strict archive migration, identical unconstrained triangulations,
  identical eigensolver signs/order and transfer of unequal restart identities.
  No global tolerance, mesh, mode order or reference value was changed.
  Any new error on the same inputs and layout blocks the candidate.
