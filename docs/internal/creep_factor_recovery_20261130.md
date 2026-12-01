# Failed-factor recovery gate

The frozen `f0f00eda` full source regression exposed a real regression in the
axisymmetric NAFEMS cylinder: a correction returned KSP reason `-11`, then a
later correction with the reused solver raised MUMPS `INFOG(1)=-3, INFO(2)=3`.
The same failure reproduced independently in the installed candidate. The
matrix was reassembled; the failed factorization context was still retained.

The MUMPS guide's error diagnostics explain that error -3 can indicate a solve
requested without a successful preceding factorization. PETSc documents how
factorization failure is reported through `KSP_DIVERGED_PC_FAILED`:

- https://mumps-solver.org/doc/userguide_5.8.2.pdf
- https://petsc.org/release/manualpages/Mat/MATSOLVERMUMPS/

The bounded repair destroys the owned KSP after a nonconverged correction.
The existing Newton/increment controller still decides rejection and cutback;
no tolerance, physics, increment policy or solver package changes. Successful
corrections retain ordinary reuse. PETSc exceptions still propagate through
the public solve's cleanup and state restoration.

## Evidence

- `2026-11-30-lifecycle-external-diagnostic.xml`: original reproduction,
  17 passed and the cylinder failed.
- `2026-11-30-factor-recovery-prototype.xml`: isolated repair, external
  inelastic benchmarks and reuse regressions, 26 passed.
- `2026-11-30-factor-recovery-injected.xml`: rejected linear contexts with
  reasons -3 and -11 destroyed before the next correction; both paths reach
  the original end time, 2 passed.

These are targeted repair evidence, not a substitute for the corrected frozen
candidate's source, installed-package and MPI acceptance.

Frozen `8383f430` subsequently passes the complete source gate (8,250 passed,
285 conditional skips, 1,209.86 s) and ordinary installed native-wheel gate
(8,222 passed, 265 conditional skips, 1,182.08 s). Two checkout-identity
modules are intentionally covered by the source gate, not the installed run.
The wheel SHA-256 is
`b2478887bec8e85dc561f3a312c1e5ba29a6c53b5a5c4a480a08e57e0aa2d7cc`.
The installed full-integration cylinder's final transient refinement pair has
0.1990% stored-energy change (gate 0.5%) and 2.17e-7 relative creep-work
change. These are self-refinement results, not an executed commercial run.
The later coupled-participant acceptance change retains its own gate.
