# Coupled linear participant acceptance

Review exposed a distinct gap from failed-factor reuse: with
`error_if_not_converged=False`, the prepared linear solve returns diagnostic
status instead of raising. Coupled outer field convergence must still require
successful thermal and mechanical subsolves. The diagnostic test injects a
negative KSP status after a completed backend call; the old creep-heat route
accepts it. Preserve this failed diagnostic rather than treating outer
stagnation as a substitute for linear convergence.

The bounded repair belongs in the existing private staggered execution module,
shared by creep heat and the thermoelastic procedure. Run the backend collective
first; inspect local failure/status after it returns; coordinate that local
acceptance across the mesh communicator. If rejected, reset failed KSP setup,
reattach the current matrix and rethrow. The existing outer transaction restores
fields, material history and accepted time. No new public solver, wrapper type
or parameter is introduced. This does not recover an MPI transport failure.

PETSc documents retained solver options across reset, and its implementation
resets the PC setup as well:
https://petsc.org/release/manualpages/KSP/KSPReset/
https://petsc.org/release/src/ksp/ksp/interface/itfunc.c.html

## Gates

- Negative returned status, runtime exception and cancellation cannot commit a
  new coupled window. Both thermal and mechanical participants are covered.
- Retry reaches the continuous-run displacement and temperature at relative
  1e-12 and absolute 1e-14; counters/history are unchanged at rejection.
- Two ranks: a failure on only the last rank reaches both ranks, restores both
  fields, and permits the same ordinary retry; no deadlock.
- Preserve existing creep heat/reversible work/thermoelastic references and
  checkpoint tests. Measure ordinary solve overhead after correctness freezes.

Initial isolated serial checks pass seven recovery probes and 31 impact checks.
The first MPI prototype incorrectly passed a PETSc communicator to a helper
requiring mpi4py; it failed before admission. Corrected coordination uses the
solution mesh communicator and checks after the backend returns. Six probes
then pass on each of two ranks. The extended isolated gate passes eight
recovery checks, including a real singular MUMPS matrix followed by successful
refresh/retry, plus 104 impact checks (one MPI-only skip). The final two-rank
selection passes seven checks on each rank, including the real backend
failure. The serial-only creep/heat test is deliberately excluded there.
Source promotion and final installed evidence are tracked separately.

The promoted source impact selection passes 120 checks with two MPI-only
skips. Its two-rank recovery selection passes eight checks per rank, with the
serial creep/heat check excluded. Both `error_if_not_converged` policies now
exercise a real MUMPS factorization failure and successful retry. No solver
failure is turned into an accepted coupled window.

## Final installed and whole-source closure

The `2c86c3c4` candidate wheel has SHA-256
`052dcd7ffed13d57adea150b2b6c46b4957f4cda10637c3bcc4a65786ee3330f`.
All packaged Python sources match the frozen checkout. The isolated installed
impact gate passes 120 checks; its two serial skips pass separately on each
of two ranks. Distributed participant/lifecycle checks pass 40 per rank,
with one serial-only skip and one serial creep/heat deselection. These tests
check coordinated rejection, not distributed creep-heat support.

Whole-source closure reports 8,259 passed, 285 conditionally skipped and zero
failures in 1,210.90 seconds, with a normal process exit. The native installed
full-regression baseline remains the earlier `8383f430` candidate; the final
wheel's own impact, ordinary-project and history/recovery reports retain their
separate identity. Evidence names start with `2026-11-30-final-` and
`2026-11-30-coupled-participant-installed` in `evidence/creep/`.
