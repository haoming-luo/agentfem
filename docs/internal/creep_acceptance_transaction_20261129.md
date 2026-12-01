# Accepted creep state and recording failures

## Reproduced defect

After Newton convergence the old path committed material state, physical time
and point history before recording energy. An exception during energy recording
left the accepted time at 1.25 s while the preceding coherent state was at 1 s.
The injected failure reproduced for Norton, sinh and joint creep/plasticity;
all three initial tests failed. The original failed JUnit is retained as
`2026-11-29-creep-publication-initial.xml`.

## Generic correction

Material commit and energy recording now form one accepted-state transaction.
A recording exception restores displacement, committed/trial material state,
stress, tangent, plastic energy increments, physical time and the energy-ledger
length. The prepared point frame is appended only after this succeeds.

Accepted and attempted increment records are updated incrementally, rather
than accumulated in temporary lists until `solve()` returns. Thus an exception
from a progress callback cannot discard the bookkeeping for already accepted
increments. The diagnostic path snapshot is refreshed when a callback fails;
ordinary iterations do not copy the entire history on every step.

The original exception is propagated. These changes preserve valid accepted
states and make retry/checkpoint continuation possible; they do not conceal
solver or reporting failures. No constitutive equation or convergence tolerance
was changed.

## Evidence

- Initial corrected creep/constant-load/dissipation group: 26 passed.
- Checkpoint after recording failure, restore and retry for three material
  families: the seven-test prescribed-trial group passed.
- Added a failure after five earlier increments in the same solve call and
  a progress-callback failure after an accepted increment. The broader
  acceptance/precision/spatial-life group passes 91 tests (53.28 s).
- Final path-info checks, constant-load and declared static diagnostic units:
  28 passed (8.27 s).

The fault injection is serial and occurs after energy assembly. This evidence
does not claim recovery from an MPI rank disappearing inside a collective.
Distributed normal creep execution is checked separately.

The same audit fills static force/work result units from the declared Model
unit system. SI, N–mm–MPa and unspecified-unit fixtures pass; unspecified
physical units remain unspecified. Thermal algebraic-work names retain the
explicit physical/algebraic distinction from the spatial verification batch.

The isolated installed candidate (wheel SHA-256
`b24e34c6c352643f9a1b8a92efc27bb0500bf040bed99aeada2a9260b8f3a95b`)
passes 15 prescribed-trial, diagnostic-unit and nonuniform thermal/life tests
in 51.57 s, outside the checkout. Evidence:
`2026-11-29-transaction-installed.xml`.

A subsequent point-record fault injection exposed the same incomplete rollback
for the temporary plastic-work arrays (all eight points retained a rejected
increment instead of zero). Point-record and ordinary failed-trial rollback
now restore these arrays too. Initial failure is retained in
`2026-11-29-point-record-initial.xml`; the combined source regression passes
73 tests in 111.05 s (`2026-11-29-energy-reuse-final.xml`).

The energy recording implementation also reuses its scratch fields and compiled
forms. This is separate from transaction semantics; see the
[bounded performance evidence](creep_energy_reuse_20261129.md).
The reviewed wheel, including the point-record rollback correction and scratch
reuse, passes 95 installed checks (12.11 s). This also repeats the generic XDMF
reader/export rendering checks outside the source checkout.

## Cancellation and physical-time follow-up

Injected KeyboardInterrupt after a Newton trial and during energy recording
reproduced two additional incomplete rollbacks. The same restoration path now
handles ordinary errors and cancellation during loading, Newton, the accuracy
estimate, point preparation and energy recording. Cancellation is re-raised;
it is not swallowed. The four-phase tests preserve accepted fields, material
state, energy and point histories, then continue to the reference solution.
This is cooperative Python cancellation, not recovery from process termination
or a rank disappearing during an MPI collective.

Creep residual and increment diagnostic histories now consistently use
accepted physical time. Iteration/strain/normalized-increment quantities carry
dimensionless units; the equilibrium residual carries the declared force unit.

The new `examples/thermal_creep_life` traverses public modeling, solved heat,
creep, accepted histories, life assessment and standard field output. Its first
installed attempt incorrectly supplied the string MPa instead of the exact
recorded consistent-unit label; the corrected example reuses `stress.unit`.
Its initial shared re-export exposed coordinate zero despite accepted time 2 s.
The generic completion helper now defaults to an explicit Step.accepted_time;
explicit coordinates and static zero defaults remain unchanged. The example
uses the usual solve_result(output=...) path and exports once.

Final source group: 35 passed (20.19 s), covering the complete example,
actual VTK field reading, shared completion coordinates, cancellation and units.
See `2026-11-29-physical-time-completion-final.xml`. Initial unsuccessful
checks remain separately recorded rather than substituted for passing evidence.

The final isolated wheel (SHA-256
`2a5181b1b2f27f9f1ab9a103e47d88561c52062597ff89ffdd3319aeb80af5b8`)
passes 39 installed checks in 16.56 s, including that complete example and
current physical-time correction (`2026-11-29-final-time-installed.xml`).
Two-rank creep regressions pass five tests on each rank, with clean process exit.
The ordinary CLI project run `003-accepted-time-final` completed; verification
reported no issues and seal
`35cafe026354b84e2e688c711370dc1fd684e9626e308ea2c022e1229a8c9052`.
It retains two material-point histories with 128 physical-time samples and
one final field frame at 2 s. The user environment was not replaced by this
experimental candidate.

## Full impact group and checkpoint cancellation (2026-11-30)

The same installed candidate passes 755 heat/creep/life/result/XDMF checks
in 347.85 s. Fifteen distributed-result checks skipped under a single rank
then pass on each of two MPI ranks (1.85 s, clean exit).
Evidence: `2026-11-29-final-impact-installed.xml`.

Separately, fault injection during checkpoint restoration found that normal
exceptions rolled back correctly but KeyboardInterrupt did not. Both legacy
and portable checkpoint paths left the receiver at 1.5 s instead of its
previous 0.5 s. The existing restoration transaction now handles cancellation
as well as ordinary exceptions and re-raises it. No checkpoint schema changes.
The final source group passes 77 tests (88.61 s), including continuation after
the rejected read. Initial failures and corrected checks are retained as
`2026-11-30-checkpoint-interruption-initial.xml` and
`2026-11-30-checkpoint-interruption-final.xml`. The earlier installed wheel
does not include this last one-line correction.
