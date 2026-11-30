# Reuse linear preparation, never stale numerical factors

After thermal batching and accepted line-search reuse, a 512-Hex8/16-window
instrumented solve attributes 3.06 of 4.93 seconds to 118 linear solves.
Assembly takes 0.60 s; batched material update 0.55 s cumulatively. These
overlapping profiled times are attribution only (concurrent regression was
running), not a speed claim. The next experiment therefore targets repeated
linear preparation rather than further scalar Python tuning.

PETSc documents [factor ordering reuse](https://petsc.org/main/manualpages/PC/PCFactorSetReuseOrdering/)
and [fill estimate reuse](https://petsc.org/main/manualpages/PC/PCFactorSetReuseFill/).
Its [preconditioner reuse switch](https://petsc.org/main/manualpages/PC/PCSetReusePreconditioner/)
instead prevents recomputing the preconditioner after changed matrix values;
that is not the intended route. Reviewed 2026-11-30. Do not freeze numerical
factors or change Newton's tangent, residual, stopping criterion or material.

AgentFEM already permits a caller-owned KSP in `solve_matrix_system`. First
test keeping this context during one public creep solve, destroy it on normal
completion/failure/cancellation, and refresh operators each correction. No
resource survives a public solve or checkpoint. Initially retain fresh matrix
assembly to isolate the KSP effect; matrix pattern reuse is a separate gate.

Admission requires accepted-path comparisons on 64 and 512 cells, temperature
and energy histories, changed material/loading between independent steps,
failure/cancellation cleanup and existing distributed creep checks. A quiet
A/B/B/A fresh-state solve comparison must reduce median time by at least 5%
with unchanged convergence decisions. A failed performance gate retains the
experiment as evidence, not a new runtime option. Further operator reuse must
demonstrate numerical refactorization against changed values explicitly.

Context-only attribution does not show a promising reduction (linear solve
still approximately 3.05 s; not a quiet timing result). The second isolated
experiment preserves the same matrix allocation within the public solve:
zero entries and reassemble current coefficients on every correction, then
reset the KSP operator. The graph, space and BC dof set remain fixed within
that solve. Do not reuse a matrix across public calls or permit mutation of
the discretization inside a solve. Verify changing tangent values produce new
solutions and that the final original-state comparison still passes.

Quiet A/B/B/A confirmation (one warm-up and three fresh solves per block),
after the installed regression finished, compares the line-search-reuse
baseline against solve-local matrix/context reuse. On 512 Hex8 cells and 16
windows, the six-observation medians are 4.7203576665 s and 4.1075835625 s
(12.98% reduction). On 64 cells/eight windows they are 0.2146382705 s and
0.1937919375 s (9.71%). Both meet the predeclared 5% gate. These are bounded
fixture results, not composite full-run claims or additive speedup percentages.

The continuous 512-cell accepted path is exactly equal in displacement,
temperature, stress, tangent, creep strain and equivalent creep strain, with
matching heat/energy histories. The resource/line-search gate passes 23 tests;
the two-rank creep callback and existing inelastic gate passes 20 tests per
rank with one serial-only skip. Promotion retains a separate context per public
solve, rejects recursive solve callbacks, and recreates KSP if solver options
change. It uses the existing object-collective compatibility guard.

PETSc's [MatZeroEntries](https://petsc.org/release/manualpages/Mat/MatZeroEntries/)
preserves allocated sparsity while clearing values;
[KSPSetOperators](https://petsc.org/release/manualpages/KSP/KSPSetOperators/)
updates the operator and requires compatible dimensions. Both official pages
were reviewed 2026-11-30. The admitted route reassembles values every correction,
never enables stale-preconditioner reuse, and does not reuse resources across
public calls or mesh changes.

The added GMRES/ILU fixture initially failed both the frozen baseline and the
candidate at the same first-window line-search check. Its absolute linear
tolerance (1e-12) was applied to a preconditioned norm with displacement-like
scale, not the force residual used by Newton. With a stricter 1e-24 absolute
linear floor, unchanged relative tolerance and unchanged nonlinear/field
gates, the seven-test source gate passes. Both initial failures are retained.
This is fixture configuration, not evidence that the new cache caused failure
or a change to the default solver. Replacing solver options also invalidates
the existing heat preparation, not only the mechanical KSP.
