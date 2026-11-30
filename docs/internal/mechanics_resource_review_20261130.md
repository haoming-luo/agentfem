# Incremental mechanics resource and acceptance review

Scope: isolated lifecycle correction after candidate `44c415ef`, not a new
solver or changed material model. Keep that candidate frozen during its broad
installed acceptance. No release or environment replacement.

## Reproduced gaps

The creep cancellation audit led to inspection of existing J2, small-strain
user-material, viscoelastic and finite-strain user-material consumers.
J2, small-strain user material and viscoelasticity allocate a matrix/correction
and residual without exception-safe release at every ownership boundary.
J2 also leaves trial prescribed displacement after an exceptional increment.
The finite-strain implementation already protects the ordinary solve, but its
correction allocation precedes the matrix cleanup scope.

The first 24-case probe records 21 failures and three passes. These are not all
software defects: its finite-strain one-cell degree-one fixture has no free
interior correction and never invokes KSP; use degree two to exercise that
path. The generic small-strain route intentionally turns RuntimeError into an
increment rejection, so require the documented error type rather than an exact
message from the injected backend. Retain the original report unchanged.

## Required checks

- RuntimeError, KeyboardInterrupt and SystemExit during linear solve and
  residual lifting: all newly owned PETSc objects released, borrowed objects
  untouched, no change to accepted displacement/state/time/history.
- Remove the fault and solve; compare with an uninterrupted independent step.
- Cover failures after a prior accepted increment, rejected commit/publication,
  and reporter failures at accepted boundaries. Never lose prior accepted
  increment records or leave new counters paired with old energy records.
- Use existing state snapshots and Newton runtime. No second transaction or
  new public lifecycle abstraction. Exception cleanup always re-raises;
  recoverable numerical rejection retains existing cutback policy.
- Run existing material, output, checkpoint and parallel consumer gates before
  promotion. Resource correctness has no performance-benefit prerequisite.

The first isolated ownership correction passed all 24 targeted checks. The
subsequent accepted-boundary and state-history audit is recorded below.

The extended probes found additional real boundary gaps: J2 late energy
publication left advanced state/counters, and fixed/adaptive viscoelastic
publication left advanced branch history. Original failures are preserved in
`2026-11-30-j2-publication-first.xml` and
`2026-11-30-viscoelastic-publication-first.xml`. Existing snapshots now cover
the whole accept phase in the isolated prototype. J2 records accepted
increments immediately rather than retaining an unreported local list until
the entire solve returns. Rank-local callback/publication failure is exchanged
before proceeding into another collective phase.

The nested viscoelastic state comparison initially used an invalid flat-array
assertion; the corrected recursive comparison exposed a real unreverted trial
tangent after an exceptional solve. Preserve both reports. A separate
rate-independent user-material callback cancellation also failed because
response restoration had been conditional on declaring physical duration;
the prototype now snapshots response for both supported routes.

The serial lifecycle probe passes 44 checks. An earlier transitive gate passes
435 tests with one two-rank skip (before the last rate-independent response
snapshot correction, which requires its own follow-up). The two-rank J2 and
viscoelastic fault/restart gate plus existing distributed inelastic cases
passes 26 tests with one serial-only skip per rank. Failures inside unfinished
backend collectives or process termination are outside this event-boundary
coordination; do not imply general distributed fault tolerance.

Promoted into the work branch after candidate `44c415ef` completed its full
source/installed gates. The combined source impact selection passes 358 tests
with one MPI-conditional skip; it includes the final rate-independent response
snapshot fix. Combined two-rank creep/J2/viscoelastic event-boundary checks pass
32 tests per rank with one serial-only skip. Tests now live in
`tests/test_mechanics_resource_lifecycle.py`,
`tests/test_mechanics_collective_lifecycle.py`,
`tests/test_creep_reporter_collective.py` and `tests/test_creep_newton_reuse.py`.
The repaired lifecycle candidate `8383f430` subsequently passes its complete
source and installed gates; see the
[factor-recovery record](creep_factor_recovery_20261130.md). The later
`2c86c3c4` candidate also passes the combined installed two-rank selection:
40 checks per rank, one serial-only skip and one serial creep/heat
deselection. Its separate coupled-linear acceptance repair is documented in
the [participant protocol](coupled_linear_status_protocol_20261130.md).
