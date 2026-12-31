# 0.6.3 engineering verification · 28 December 2026

Installed macOS arm64 CPython 3.11.15 wheel from `3083cca3`, model snapshot
`a1ab6179`. SHA-256
`b1123f4bf0240a83d0daa5274dcca8ac53c8c84f9e25299123bfce9158a53381`.
The first-party inventory is [here](../../inputs.csv). This is a development
checkpoint. No new Cast3M execution, Windows host, Linux installation or
release qualification is represented by these results.

**Follow-up, separate wheel:** [six observations investigated](../../diagnostics/README.md)
and [13 of the remaining 71 inputs exercised](extension.md). The figures
below describe the earlier snapshot and are not cumulative. See
[mixed elements, fracture readback and batch 11](mixed-fracture.md) for the next wheel.

| Scope | Installed observations | Open issues |
| --- | --- | --- |
| [Batches 1–9](batches-1-9.json) | 78 projects, 80 fresh runs, 234/234 original criteria including 34 strict bounds, 80 verified seals. 83 XDMF files, 4,923 HDF references, 245 physical histories and 204 integration-point arrays unchanged from AgentFEM b8c04b5a. | 74 projects have archived comparisons. Six differences over 1% remain; four projects have no matched archive. |
| [Tester 001 batch 10](batch-10.json) | Same 33 verdicts as tester r10b. 10 completed, 9 accepted within their declared scope: four equivalent FE models and five restricted paths. 31/33 checks passed. | Two cyclic stress checks failed. The dy_devo8 either-endpoint check also does not certify the implicit endpoint. |
| [Batch 10 revisions](batch-10-recheck.json) | Reran the three changed projects on the same wheel. All 23 checks passed and matched tester r10c. The 17 existing checks retain their targets and tolerances; six were added. | Fixed-step and case-local results, not new general solver capabilities. See below. |
| [Conduction](thermal.json) | ther1 passed, including the changed-flux control. ther3 passed the original three point checks but failed three additional checks. Only the split-interface control passed all its checks. | ther4 is a regular Q2 comparison, not the original mixed high-order mesh. Separate cell-source controls do not stand in for Cast3M nodal loads. |
| [Rotated heat patches](thermal.json) | equ_chaleur3Dtet P1/P2 and 30 comparable equ_chaleur2D paths passed. Both shifted runs passed. Omitting xy failed QUAF only. The saved LU fields were independently read back with [check_patch.py](../../check_patch.py). | Alternative meshes and solver implementations. 36 additional preconditioner combinations unqualified. |

Batch 10 and the five thermal inputs are 15 distinct additions in the
86-deck extension, not extra entries above the inventory. Runs, controls
and solver variants are not independent physical problems. **71 additional
decks have no run in this checkpoint.** The count does not imply that the
other 15 are complete.

## What the checks caught

- Reusing an old run directory without publishing a new result could pass.
  Both strict modes now reject it before running the case. An isolated
  test confirmed all 82 files were unchanged. Duplicate claims, missing
  artifacts and paused or failed results also fail the strict gate.
- The thermal patch has no missing energy source when the upper nodes
  load their neighbouring cells. Integrated power is 90 W (ther1) and
  17.25 W (ther3), versus 60 and 12 W for cell-only loads. Even a
  source coefficient defined on the nominal interface can miss nodes if
  its selector drops mapped points a few ulps below the cut.
- In ther3 a quad distributes constant normal flux equally to four nodes;
  the adjacent triangle pair distributes it in sixths and thirds. The
  original opposing traces share corners but disagree across the face.
  Subdividing three pyramids to match those diagonals changes the maximum
  convection profile error from 1.18991 K to 7.11e−14 K. This is a mesh
  control, not a change to the original tolerances.
- chaboche2 is not one history: the monotone deck passed its reaction
  check. A distinct archived ONERA cycle missed 200 s and 400 s by
  0.03048% and 0.03785% (limit 0.01%). Match the cyclic input, time
  integration and internal state before attributing the difference to
  material code. Keep both failed probes.

## Batch 10 follow-up

The two input manifests differ only in the three case scripts and one
new linkage helper. The seven unchanged projects account for 16 checks.
Together with the reruns that gives 39/39 **scoped checks**, not ten
new full reproductions. The previous-value column refers to tester
r10b; the first receipt records the independent rerun and its deltas.

- For [chaboche2](https://www-cast3m.cea.fr/index.php?exemple=chaboche2&page=exemples),
  enforcing lateral equilibrium at the end of each 10 s strain increment
  gives a maximum relative error of 0.001072% at five ONERA probes
  (limit 0.01%). These five points do not verify the CEA full-history
  norm. The continuous uniaxial control remains separate.
- dy_devo4 tests the local linkage protocol separately from the platform
  integration methods. dy_devo8 now checks the implicit endpoint separately:
  13.202686 mm against 13.2027 mm. At 25, 12.5 and 6.25 µs the endpoint
  is 13.203, 11.298 and 11.167 mm. Agreement at the specified step does
  not establish time convergence.
- The archived dyna_nl3 peak reference is 1.1191. The
  [CEA example](https://www-cast3m.cea.fr/index.php?exemple=dyna_nl3&page=exemples)
  lists 5.8565 for that check. Do not transfer the archived verdict to
  a different revision.

## Archive review

The 1% level is a triage threshold, not an alternative acceptance limit.
The six outliers are unchanged from the earlier campaign. Values and units
are in the [baseline receipt](batches-1-9.json).

| Input | Difference vs archive | Original investigation plan |
| --- | --- | --- |
| elas4 | tip displacement 3.96% (supplement), axial stress 3.93% | Compare torsional work and stress recovery at fixed kinematics. Recovery alone cannot explain displacement. |
| rupt4 | KⅠ 1.33% | Compare crack-face work and an independent energy derivative. Refinement alone did not resolve it. |
| elas11 | axial stress 1.17% | Compare direct evaluation and nodal recovery on a common field. |
| endoaxi2 | final damage 1.08% | Replay the same material history. Preserve the original 72-step observation. |
| rupt9 | KⅠ 1.04% | Angular refinement reduced the difference; verify projection without replacing the original mesh. |

## Platform evidence

Targeted serial tests: 200 plus 31 in two disjoint selections. The
serial-only run skipped the distributed prism test; two ranks subsequently
passed it and a collective modal failure control. The static dependency
audit against `50e9e993` has no findings. No-JIT checks on macOS are
not Windows results. An earlier `8ba4d22d` wheel compared plas8 and dyna7
against their PETSc and serial precompiled paths on this Mac (267 HDF
datasets, 34,743 values identical). The native Windows operator bundle
and end-to-end cases still require installation testing on that platform.

## DKT support identity · follow-up to 53dc91ae

The membrane control gives −0.96 and +0.96. Before the fix, querying
another model's same-named support also gave −0.96, and a second label
on the same lower DOFs recorded the force twice. The step now rejects
foreign assets and both full and partial support overlaps. The three
negative controls failed before the change. All 81 targeted tests passed
after it, including the original moment, drilling and unloading checks.

Installed macOS wheel SHA-256
`85d0658c7c19f0730f6fc4f90593db6ae77ec7175dde89b809b908152416eb71`.
The unchanged plas8 project (`case.py` SHA-256
`5280b46e39f19c9088f13d9eaf534a916f6b13050034660451ae3c2e8c1bd247`)
passed `--run-id supportcheck --require-claim limit_force`. Compared
with the 3083cca3 run `same45`, all nine histories over 50 increments
and 33,681 values in 257 HDF datasets were identical. End force:
2,695,584.6027631657 N. This targeted rerun does not supersede the
original nine-batch receipt.
