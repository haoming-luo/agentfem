# Coupled acceptance and regression review

The bounded thermoelastic Procedure previously completed the field transaction
before copying old fields and committing reaction/external-work history. An
exception during that last commit left `completed_steps` ahead of the accepted
history. This was a state-management defect, not a changed thermal equation.

`2026-11-30-coupled-commit-initial-failure.xml` preserves both reproductions:
ordinary failure and KeyboardInterrupt after the work arrays were assigned.
The correction includes current fields, previous fields and both force-history
arrays in the existing field transaction. The step counter advances only after
successful joint commit. No new transaction framework was added.

Validation covers rollback of every array, history and counter, followed by
continuation to the same result as an uninterrupted run. A separate two-rank
run passes seven tests per rank, including failure on only rank zero. The
installed wheel passes 116 checks with one distinct-rank-only skip. That
source test remains a skip in serial, not an implied pass.

Installed wheel SHA-256:
`fbdb0432dafaac3d8e9e6602529e30895c1c153d3901e31b2e6e413446177193`.
Evidence: `evidence/creep/2026-11-30-coupled-reviewed-installed.xml`.

## Aggregate local regression

The earlier full local suite ran 8,052 tests in 1,404.42 s: 7,788 passed,
263 skipped and one failed. The failure was missing SPDX identity in two
new source files; both headers were corrected in ecd71270 and the attribution
test subsequently passed. Preserve the original full-suite XML rather than
rewriting it as an all-green run.

Skipped tests include distributed-only checks, unavailable optional native
extensions, explicitly unsupported facet combinations and external/extended
fixtures. Selected distributed creep, result and thermoelastic contracts were
run separately. This does not qualify every skipped test.

The full suite predates the fixed-size tensor optimization and this final
thermoelastic correction. Their impact gates are separate: 232 installed
material/structural checks for tensor validation, and the 116 installed checks
above for the final coupled correction. This is local acceptance; no remote CI,
PR, merge or release is inferred.

## Distributed creep publication

A second fault injection found that a late energy-record exception on rank
zero did not stop rank one from accepting the creep increment. The bounded
probe retained rank one's failed expectation and timed out after 20 seconds;
only its test process group was terminated. Evidence:
`2026-11-30-distributed-publication-initial.json`.

The creep acceptance boundary now exchanges completion errors before exposing
new counters. On a late failure, every rank restores displacement, material
state, time and the energy ledger. Serial execution does not perform an MPI
exchange. Seven creep tests per rank pass, including RuntimeError and
KeyboardInterrupt injected only on rank zero, then continuation against an
uninterrupted reference. A serial impact gate passes 136 tests.

This protects a completed assembly/publication phase. It cannot rescue a
process failure inside an unfinished backend collective. The distributed creep
route retains its existing experimental capability boundary.

## Final native installation, b6803195 runtime

Wheel SHA-256:
`00a2109189462a5e57bc6c626281db1760f46103d7572d2195d6f2d1bc275ce5`.
The isolated macOS/arm64 installation contains the native body-pipeline, Hex8
and Q1 modules. It does not replace the user's daily environment.

The full installed invocation reports 7,856 passed, 246 skipped and 11 failed
in 1,195.91 s. All eleven failures are source-checkout identity guards: ten in
`test_promotion_gate.py` and one in the Zhang benchmark driver. Those tests
require a runtime under this checkout's `src/agentfem`, whereas this invocation
deliberately imports the installed wheel. Their protection was not changed.
The two modules were then executed in the required source context: 47 passed,
one scientific-promotion skip. Keep both original reports, not an invented
all-green combined count.

Evidence: `2026-11-30-native-installed-regression.xml` and
`2026-11-30-checkout-bound-regression.xml` under `evidence/creep/`.
The latter was collected after the next activation increment began; its
checkout-identity checks are not a second full regression of that increment.

The same native installation separately passes 37 real offscreen rendering
checks and 14 coupled/creep MPI checks per rank on two ranks. Distributed-only,
extended and external-reference skips in the full serial invocation remain
visible. This is Mac acceptance, not Windows/Linux qualification or a release.
Subprocess-based repository harnesses may deliberately inspect/build source;
the isolated import assertion applies to the main installed test runtime.

## Final source closure after activation

`2026-11-30-final-source-regression.xml` records 8,160 collected tests:
7,895 passed, 265 skipped, zero failures/errors, 1,244.48 s. The warning is
the deliberately tested reduced-integration/no-hourglass choice. This closes
the full source gate on the final runtime, including the activation change.
The subsequently added regional-activation test is separately covered by the
installed two-rank gate (eight selected checks per rank); it is not included
in the 8,160 count. Real rendering and native-extension acceptance remain the
separate installed checks above, not implied by source-only skips.
