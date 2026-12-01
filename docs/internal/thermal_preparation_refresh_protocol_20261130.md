# Bounded heat preparation refresh

The frozen lifecycle candidate already closes prepared heat solves on public
return and invalidates them when solver options change. On a changed physical
increment it still destroys and rebuilds the entire prepared problem. The
existing `PreparedLinearProblem.refresh_matrix()` already supports changed
bilinear coefficients with fixed topology and BC locations, closes a failed
refresh, and keeps KSP ownership local. Reuse that API rather than inventing
another heat cache or rounding physical time increments.

Isolate this experiment from the running frozen regression. Keep every actual
dt unchanged, update its Constant, and reassemble current coefficients. Reuse
the object only when solver policy and thermal support are unchanged. Do not
reuse numerical factors across changed values. Same-dt RHS changes keep the
existing ordinary fast path.

Before promotion: compare accepted temperature/stress/state/energy paths for
seven and eleven nominal windows (nonbinary dt), verify preparation/refresh
counts, option replacement, rejected refresh, cutback and restart. Two-way
heat remains serial. An alternating fresh whole-solve timing comparison must
show a useful reduction beyond noise (target 3%); otherwise retain the bounded
finding without adding a user switch. Do not run performance measurements
concurrently with the full regression. No existing tolerance changes.

## Decision

Not promoted. After the frozen source regression stopped, four alternating
fresh-process timing blocks (A1/B1/B2/A2), each with warm-up plus three solves,
gave essentially identical whole-solve times on 64 Hex8 cells and eleven
windows. Both variants completed eleven accepted windows and 44 outer
iterations with the same maximum temperature. The proposed owner refresh did
not meet the predeclared 3% useful whole-solve improvement gate. Keep the
existing simpler lifecycle; do not add a switch or advertise this as speedup.
Targeted state/recovery tests passed, but correctness alone does not justify
another optimization branch. Raw timing blocks are retained with the evidence.

`evidence/creep/2026-11-30-thermal-refresh-prototype.patch` preserves the
research diff against `8383f430` (whose heat-owner file matches the tested
baseline). Reproduce only in an isolated copy with
`tools/test_thermal_preparation_refresh.py`; it is not a production change.
