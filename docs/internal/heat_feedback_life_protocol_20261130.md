# Creep heating to same-point damage: frozen workflow gate

This verifies data flow and integration, not an engineering rupture curve.
Reuse the existing insulated Arrhenius/Norton cube: sigma=100 MPa,
T(0)=400 K, rho*c=40000 J/(m3 K), beta=0.9, A=1e-3 /s,
Q=40000 J/mol and R=8.31446261815324 J/(mol K).

The independent continuum solution satisfies
`T_dot=beta*sigma*A*exp(Q/R*(1/400-1/T))/(rho*c)`.
For this test only, define a synthetic rupture time in seconds:
`tr(sigma,T)=1000*(1e8/abs(sigma))^3*exp(-Q/R*(1/400-1/T))`.
Thus increasing temperature changes both the mechanical rate and the
postprocessed damage; the damage does not feed back into stiffness.

Evaluate `Dc=integral(1/tr)dt` on the common recorded interval [0.25,2] s.
An independent DOP853 temperature solve with rtol=1e-12 and quadrature supplies
the reference. A second integral identity is
`Dc=(rho*c)/(beta*sigma*A*1000)*(T(2)-T(.25))`.
Require the two references to agree to relative 1e-10.

Use 64/128/256 accepted windows without changing material inputs. Require
decreasing damage error and final relative error below 1%. All stress,
temperature and creep-strain observations must refer to the same material
point, accepted times and declared units. Do not splice spatial extrema.

At 64 windows pause at t=1 s, restore and finish. Damage, accepted histories
and point identity must agree with uninterrupted execution to relative 1e-10,
absolute 1e-12. Archive/read-back must retain the same assessment. Use the
existing assessment and history APIs; no new lifetime solver or output format.

## Source result

Independent damage reference: 0.0018954725190727386. Relative errors at
64/128/256 windows are 9.29469e-5, 4.63161e-5 and 2.31188e-5: monotone
reduction and a final 0.002312% error, below the frozen 1% gate.
Interrupted/resumed histories and archive/read-back assessment also pass.
Evidence: `evidence/creep/2026-11-30-heat-feedback-life-v2.xml`, two passes.

The first run passed the numerical reference but the new archive test supplied
a directory where `write_manifest` requires a file. The test now supplies
`histories.json`; no implementation or scientific tolerance changed.
The original failure remains in `2026-11-30-heat-feedback-life-first.xml`.
These tests were added after the first tabulated-J2 full-regression collection
and are an explicitly separate source gate, not included in that historical
run's test count. Later whole-source coverage is recorded in the active
[version plan](../release_051_verification_plan.md).

## Installed candidate

Both gates also pass against the isolated wheel containing the J2 unit fix,
alongside the two native/portable checkpoint-unit tests (four passes total).
Evidence: `evidence/creep/2026-11-30-j2-units-heat-life-installed.xml`.
Candidate identity and the ordinary `check → run → verify` example are recorded
in `evidence/creep/2026-11-30-tabulated-j2-candidate.json`. The daily user
environment was not replaced. This independent synthetic gate establishes
the workflow, not P92 calibration or engineering life certification.
