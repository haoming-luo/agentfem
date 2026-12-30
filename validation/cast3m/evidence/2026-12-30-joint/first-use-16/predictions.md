# Batch 16: pre-run predictions

Basis: three supplied case files, project manifests and installed CLI help only. Installed version 0.6.3.dev0. No platform source or previous numerical records consulted. Keep all checks unchanged.

- flam2 (flambase16 -> flamchange16): INPUT_SCALE=1 -> 0.6. External pressure magnitude falls from 1 to 0.6 MPa. Targeting the same physical instability should increase the critical load multiplier by 5/3 for each shell; multiplier times absolute preload should stay fixed. Analytical follower pressure: 6.86813 MPa. Dead pressure omits pressure stiffness, so do not count it as a follower gate.
- formation_pasapas_4_solution (heatbase16 -> heatchange16): gap0=0.010 -> 0.012 m. The maximum free hot expansion is 0.01069714 m. Expect contact in the original and no contact in the wider-gap variant, zero flux and pressure there and about 1.303 mm of gap remaining. The case should switch from first_contact to final_gap automatically.
- vibr11 (tubebase16 -> tubechange16): E=206 -> 166.86 GPa (factor 0.81), unchanged density, mesh, constraints and references. Expect the same six modes near the target in both solves, with frequencies multiplied by sqrt(0.81)=0.9. The fixed odd-mode reference checks should reject the softened material even though the eigensolver succeeds. This is a deliberate out-of-reference test, not a new benchmark.
