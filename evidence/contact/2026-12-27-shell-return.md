# Shell material return and contact preflight · local verification

Baseline: `5422fd0a`. Separate follow-up, not a test of a released package.
macOS arm64, Python 3.11, DOLFINx/PETSc. No customer model, material table
or experimental geometry is needed for these controls.

| Control | Observed |
| --- | --- |
| Seven-layer Q1 between two tools | Rejected the second material evaluation after contact was evaluated. Automatic cutback accepted only times 1 and 2. The fixed two-step control matched displacement, rotation, section state, sliding, dissipation and work. The tool applied (3, 4, −20) N to the sheet (absolute tolerance 1e−8 N). |
| Yielded sheet in tension | Rejected at 1 after yielding at 0.75. Trial history at 0.875 exactly matched the previously accepted input. Compared with fixed fractions 0.25, 0.5, 0.75, 0.875, 1: state differences within 1e−10, layer plastic work density within 1e−9 in model stress units. |
| Open tools | Flagged free Z translation only on the unsupported sheet. For a supported sheet with 0.01 clearance, observed zero load at fraction 0.2, compression at 0.3, then two-face contact and frictional dissipation. |
| Failures | Fixed increments, exhausted retries, invalid state and unrelated errors did not commit a frame. Mixed fatal/retryable rank failures stopped collectively. Native subset replay returned the original point index. |
| CLI | A synthetic second-increment failure returned exit 1 and `AF-SHELL-MATERIAL-RETURN`, last accepted time 1, attempted time 2, point 2, layer 4. Local diagnosis identified the rejected trial. Explicit shell capability query and construction returned the same restriction. |

Reproduce with a source checkout in the numerical environment. Use an isolated
wheel install with all native modules for the second command; the empty
pytest path override is intentional.

```sh
python -m pytest -q tests/test_surface_quadrature_candidate.py tests/test_plastic_shell_assembly.py
python -m pytest -q -o pythonpath= --import-mode=importlib tests/test_hill_surface_native.py tests/test_hill_lankford.py tests/test_spatial_shell_contact.py tests/test_shell_load_path.py tests/test_quad_shell_contact_handoff.py tests/test_surface_material_candidate.py tests/test_structured_step_errors.py tests/test_explicit_operator_contract.py
mpiexec -n 2 python -m pytest -q tests/test_surface_quadrature_candidate.py
mpiexec -n 4 python -m pytest -q tests/test_surface_quadrature_candidate.py -k "return_error or collective_failure"
```

The installed suite passed 126 tests. A subsequent change to diagnosis text
was checked on a rebuilt wheel (33 targeted tests and an actual failed CLI
run). The two- and four-rank checks covered seven and three tests respectively;
they check sections, not distributed spatial contact. The original source
regression passed 169 tests before the final preflight and diagnostic edits.
These sets overlap. Do not sum them.

No result here qualifies spatial explicit forming, inertia scaling, contact
model equivalence, or production tolerances. These require separate validation.
