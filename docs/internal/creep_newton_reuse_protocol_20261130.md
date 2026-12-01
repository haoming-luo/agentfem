# Creep Newton evaluation reuse: bounded architecture gate

Status: promoted after the frozen `44c415ef` source and installed regression
completed; combined-source acceptance is recorded below.

## Existing architecture, missing connection

The shared `run_newton_attempt` already accepts `NewtonCorrection.next_evaluation`.
Small-strain plasticity and user materials use it. The creep line search instead
destroys an accepted residual and repeats the identical constitutive update and
assembly at the next Newton iteration. In the profiled 64-cell coupled fixture,
170 updates accompany 65 Newton corrections; 65 accepted line-search evaluations
are candidates for ownership transfer, not approximate caching.

Connect creep to the existing hand-off. A successful backtracking trial returns
its update summary, residual and norm. The Newton runtime owns and releases
that residual; rejected trials release theirs immediately. Basic/no line search
retains the normal next evaluation. No long-lived array cache or new option.
Temperature and committed history do not change between accepted line search
and the next Newton convergence decision within one mechanical attempt.

## Gates fixed before implementation

- Counting test proves the accepted response is not recalculated; all accepted
  stress, state, temperature, tangent and energy paths retain the previous
  independently justified parity gates. Newton counts and decisions agree.
- Cover basic and backtracking searches, failed constitutive trials, exhausted
  backtracking, linear solver failure and ordinary exceptions/cancellation.
- Every allocated residual/matrix is released exactly once, including an
  interrupt in a progress callback. The current shared runtime catches only
  Exception around that callback; test KeyboardInterrupt and SystemExit before
  changing cleanup to BaseException. Cancellation is re-raised, never swallowed.
- Existing J2 and finite/user-material consumers of the shared runtime pass
  their lifecycle tests; MPI rejection remains coordinated by the existing
  procedure rather than a new scheduler.
- Whole-solve A/B/B/A timing on the same quiet fixture: require at least 5%
  median reduction to promote the reuse optimization. Resource cleanup fixes
  are correctness changes and do not depend on a speedup. Do not add this
  percentage to the prior batching improvement.

Reuse the existing script and accepted-path comparison from
[thermal execution](thermal_creep_execution_20261130.md). This is an execution
change, not a different constitutive or integration algorithm.

Primary references checked 2026-11-30: PETSc's
[line-search vector contract](https://petsc.org/release/manualpages/SNES/SNESLineSearchGetVecs/)
retains the new solution and its evaluated function together, with explicit
ownership. AgentFEM keeps its existing runtime's ownership transfer; it does
not destroy borrowed PETSc SNES vectors or substitute a new nonlinear solver.
Python's [exception hierarchy](https://docs.python.org/3/library/exceptions.html#KeyboardInterrupt)
places KeyboardInterrupt and SystemExit outside Exception. Cleanup may handle
BaseException only to release owned resources and immediately re-raise.

The initial cancellation probe confirms the defect: ordinary reporter failure
releases both vectors, whereas KeyboardInterrupt/SystemExit omit the pending
accepted vector (two failures, four passes). The isolated correction passes
the same checks and existing shared-runtime/thermal-recovery tests. The original
record remains `evidence/creep/2026-11-30-newton-cancellation-first.xml`.

## Distributed callback boundary

A bounded two-rank probe (catch the callback error, then gather the outcomes
without entering another assembly) reproduced three failures: rank zero raised
RuntimeError/KeyboardInterrupt/SystemExit while rank one reported no failure.
This is separate from pending-vector ownership and must not be described as
already covered by material-update coordination.

The isolated creep emitter now gathers callback outcomes at the shared event
boundary. It preserves the original exception on the failing rank and raises a
diagnostic RuntimeError on peers before their next assembly. Serial execution
has no added communication. This does not coordinate arbitrary process kills
or interruptions inside an MPI collective. No new scheduler is introduced.

Real two-rank solves inject each failure during Newton after an accepted half
step, require exact displacement/material/energy rollback, remove the callback
and resume. All six new checks plus the existing distributed inelastic checks
pass: **20 passed, one serial-only skip per rank**. The independent prototype
consumer gate passed **318 tests**, with ten two-rank-only skips subsequently
covered by the separate distributed run. Exhausted and locally rejected line
search tests also pass (18 lifecycle probes total). At this earlier checkpoint
the prototype had not yet passed its performance admission.

## Performance and fresh-path admission

After full source regression completed, sequential A1/B1/B2/A2 fresh-state
solves (one warm-up plus three measured solves in each process) give six-run
medians **0.2652528125 s** versus **0.2123262085 s**, a **19.9533% reduction**.
The predeclared 5% gate passes. All blocks use eight accepted windows and 32
coupled outer iterations. Raw environment, hashes and samples are in
`2026-11-30-newton-reuse-timing.json`. Do not add this percentage to thermal
batching or extrapolate it to composite/contact runs.

A fresh 27-cell/12-window path has exactly zero differences in all captured
displacements, temperatures, stresses, tangents, creep states, heat and energy
histories, matching the earlier 64-cell/eight-window path. See
`2026-11-30-newton-reuse-fresh-path.json`. The frozen installed acceptance then
passed (8,150 tests), allowing promotion with the coordinated lifecycle batch.
The combined source impact gate passes 358 tests with one MPI-conditional
skip; the combined distributed boundary gate passes 32 tests per rank with
one serial-only skip. Final installed verification of this newer revision is
separate from the earlier frozen candidate.
