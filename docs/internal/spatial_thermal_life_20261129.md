# Spatial thermal and life verification

Status: numerical references, isolated installed example and diagnostic
follow-up passed; output-registration check passed. No release or
PR is authorized by this record.

## Nonuniform temperature, creep and life

The [frozen protocol](nonuniform_thermal_life_protocol_20261129.md) uses a
solved linear temperature field, analytical series-shear equilibrium, and
independent time integration. It does not fit material parameters.

| Cells | Stress relative L2 | Creep strain relative L2 |
| ---: | ---: | ---: |
| 4 | 2.71506% | 4.91617% |
| 8 | 1.35456% | 2.47926% |
| 16 | 0.67691% | 1.24228% |

The 32/64/128-step continuous-reference stress errors decrease from 0.63659%
to 0.32467% to 0.16674%. Maximum pointwise fatigue and creep-damage errors are
2.29293% and 2.05879%, within the frozen 5% gates. Restart and NPZ rereading
preserve accepted histories and their point identities. Life coefficients are
synthetic verification inputs, not an engineering material qualification.

## Public thermal cylinder

The [cylinder protocol](thermal_cylinder_protocol_20261129.md) records the
solids4foam analytical reference, original failed grid, and independently
justified radial refinement. At 16 radial / 64 angular cells, relative L2
errors are 0.00003314% in temperature, 0.595397% in radial stress and 0.027126%
in hoop stress. All satisfy the unchanged 1% gates. Degree-8 integration
cross-checks the degree-6 error measure.

The isolated installed package ran `agentfem check` and `agentfem run` from
outside the checkout. Its standard output includes displacement, stress,
strain decomposition, Mises and solved temperature. Real VTK reading verifies
field association and finite values; no project-specific XML repair is used.

Candidate wheel SHA-256:
`027b92b96991a68addb57506df3828464c6a8a105ca6917db1cb7da683c41fcd`.
This pure-Python candidate tests these standard solver paths using the existing
scientific dependencies; it is not a native-accelerator packaging acceptance.
`2026-11-29-spatial-thermal-installed.xml`: 8 passed, 49.01 s.
`2026-11-29-thermal-cylinder-output.xml`: 7 passed, 14.66 s.

## Diagnostic follow-up found by the ordinary run

The thermal cylinder has almost zero net force despite substantial opposing
nodal loads. The original global force diagnostic divided a 1.5049e-5 N
residual by another nearly zero resultant, reporting 0.99726 relative error.
This is cancellation in the diagnostic denominator, not a 99% stress error.

The generic correction retains the absolute residual and uses
assembled load/reaction magnitudes before cancellation. It records the exact
normalization in result metadata. It does not change solver convergence,
reference stress errors or their thresholds. This global check cannot certify
local equilibrium by itself. The [Abaqus convergence documentation](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-convergcriteria.htm)
likewise uses force activity rather than a cancelling global resultant, but
its local/time-averaged convergence algorithm is not implemented or claimed here.

The existing static work ledger is algebraic (`u.K.u/2`, `u.F/2`). Thermal
eigenstrain Steps now name these `quadratic_system_energy` and
`equivalent_load_work`, with `algebraic_work_balance_error`, rather than
mislabeling them as physical stored energy and natural boundary work. The
physical stored-energy density remains `SENER`. Its missing plane-strain
out-of-plane thermal contribution was corrected and compared independently
against the full three-dimensional stress/strain contraction.

Reviewed installed candidate SHA-256:
`d8dc7e306588fdf793ffc86c689d752bbed57dae52242fc96873e97122902da4`.
`2026-11-29-spatial-reviewed-installed.xml`: 88 passed, 56.04 s.
The ordinary installed cylinder now reports a global relative balance error
1.19419e-14 with unchanged solved fields and unchanged absolute residual.
The source two-rank `test_parallel_results.py` run passes all 15 tests on both
ranks with normal exit (2.30 s each); these are 15 distributed tests, not 30
independent tests. The source force/constraint regression passes 86 tests;
four further normalization tests verify cancellation, unit scaling and zero
loading. The updated thermal result contract passes 85 source tests.

The broader thermal/creep/history/life regression batch passes 416 tests with
one serial skip (331.47 s). That skipped rank-local-policy rejection test was
subsequently run on two ranks and passed on both, with normal process exit.
Output registration now uses the shared completion boundary and declares one
saved frame; seven focused source checks pass (22.61 s). The old resultant-only
relative-error measure is also retained in metadata for before/after audits.

Final installed verification after output registration and provenance changes:
15 passed (75.40 s), including the dissipative-energy foundation. Candidate
SHA-256 `2290640beb1c92fcfd04a5ed231e219f6b8a59f43250574371217b2fdbd14778`.
The normal `003-final-acceptance` run declares its XDMF/HDF artifacts, reference
geometry and one saved frame. Evidence:
`2026-11-29-spatial-final-installed.xml`. The candidate was installed in an
isolated target; the user's normal environment was not replaced by this batch.

Initial failures are retained in the corresponding JUnit records, including
the coarse-cylinder stress failure and the initial missing architecture
allowlist entry. No material parameters or acceptance limits were relaxed.
