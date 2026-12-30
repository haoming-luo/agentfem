# Batch 16: independent first use

Installed AgentFEM 0.6.3.dev0 (supplied build 058711e8), macOS, one process. Only the three supplied case files, manifests and CLI help informed the predictions. Each run started in a separate copy containing just case.py and agentfem.toml. No old outputs or platform sources consulted. Predictions were recorded before execution (predictions.md SHA-256: 19c1a1b40796e57912a123c9c3010a3fbe4de1bc567d9568d60db4086659d75a).

Used `agentfem run --local-runtime --require-verified --run-id ID`, then `agentfem show DIR --json --quantity NAME` and `agentfem verify DIR --json --evidence` with explicit `DIR=outputs/r16-CASE/ID`. Default controls: INPUT_SCALE=1, MESH_FACTOR=1, TIME_FACTOR=1, SHELL_INERTIA=hermite. All six solves completed and all six integrity checks passed. No reference or tolerance edits. Five accepted runs exited 0; one expected rejection exited 3.

## flam2: external pressure

Prediction: INPUT_SCALE 1 to 0.6 reduces preload magnitude from 1 to 0.6 MPa. Both multipliers should grow by 5/3 and critical pressures should stay fixed.

| Run | DKT follower | MITC4 follower | DKT dead | MITC4 dead | Claims |
|---|---:|---:|---:|---:|---|
| flambase16 | 6.884588 | 6.880605 | 9.186088 | 9.180774 | 2/2 passed |
| flamchange16 | 11.474314 | 11.467675 | 15.310147 | 15.301290 | 2/2 passed |

Critical pressure changed by less than 6e-14 relative across all four pairs. Follower errors versus 6.868132 MPa were +0.240% and +0.182%. Dead loads are controls only. Friction: the default summary omits the MITC4 dead factor, and pressure has to be reconstructed from the input and multiplier.

## formation_pasapas_4_solution: initial clearance

Prediction: changing gap0 from 0.010 to 0.012 m exceeds the free hot growth limit of 10.697 mm. Expect contact only in the original and about 1.303 mm final clearance in the variant.

- heatbase16: 4/4 passed. First contact at 115000 s versus 106247.51 s (11000 s tolerance); six closures, peak pressure 303.288 MPa.
- heatchange16: 4/4 passed. Final gap 1.302972 mm versus 1.302918 mm. All 101 CSV rows had positive clearance and zero flux and pressure. The two closed-state checks were vacuous, not evidence of contact accuracy.

Friction: the measured quantity changes from first_contact to final_gap. The history is a CSV artifact, not a named history; counting pressure transitions required opening it. The 80 competing trials in the variant are not contact events.

## vibr11: out-of-reference material

Prediction: changing E from 206 to 166.86 GPa at constant density scales frequencies by 0.9. The eigensolve should converge but the original strict 5% odd-mode tests should reject the new material.

- tubebase16: 3/3 passed. Modes 1, 3, 5: 549.250264, 595.833554, 604.132007 Hz.
- tubechange16: 0/3 passed, exit 3. Modes 1, 3, 5: 494.325238, 536.250198, 543.718807 Hz, errors -7.47%, -7.21%, -8.46%. Six accepted eigenmodes; maximum residual 2.05e-16. This was a reference rejection, not a solver failure.

All six frequency ratios were within 9e-12 of 0.9. Wave counts stayed 6, 6, 5, 5, 7, 7. Friction: INPUT_SCALE here changes density, not stiffness. File verification alone returns success even for the rejected material; use --require-verified for the engineering gate.

Runtime note: an initial restricted MPI startup failed before any run record existed. Retrying with local MPI permission required no model changes. This review covers these installed projects, not an independent Cast3M execution.
