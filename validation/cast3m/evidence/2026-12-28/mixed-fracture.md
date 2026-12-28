# Mixed quadratic elements, crack extraction and batch 11 · 28 December 2026

[Installed measurements, project and result hashes](mixed-fracture.json) ·
[Original input identities](../../inputs.csv) · [Previous platform checks](extension.md)

The [mixed-heat project](../../mixed_heat/README.md) adds **one** deck.
The two fracture projects were already in batches 3 and 5. Batch 11 is a
separate tester campaign. No new Cast3M executable, Windows or Linux run
is claimed here.

## Three independent checks

| Input | First comparison, unchanged gate | Independent control |
| --- | --- | --- |
| THER4M | D4 = 21.348699 °C vs 20.4 °C, 4.65% ≤ 5%. | Analytic element moments, 101 nodes, 12 fields. Largest nodal imbalance 2.29e−10 W or less. Heat removal 890 W. Restricting the source to whole cells matches the *printed* 20.432 °C but removes only 800 W. This control must fail. |
| RUPT4 | All three paths within 5% of 17.7245 daN/mm^1.5; mean 18.020367. | Reopen the Q9 displacement. Differentiate load work minus stored energy at fixed coefficients. At 0.5 µm perturbation, maximum relative difference in J between nodally interpolated and continuous weights falls from 1.06e−4 to 4.81e−6 on refinement. Omitting lip work destroys path agreement. |
| RUPT9 | Layer six, signed KI = 152.299959, KII = −72.720180 MPa√mm vs 150.37 and −71.4, both within 2%. | Reopen the mixed mesh. Six direct J values agree with independent energy differences to within 7.14e−10 relative on both meshes. On the original mesh layer four fails the KII band and layer six retains 1.94% direct vs modal energy mismatch. Do not infer mode accuracy from equilibrium. |

See [signed work, normalization and extraction commands](../../diagnostics/fracture/README.md).
On the original and refined fields the relative path span of J for RUPT4
is 0.01223% and 0.00077%. Preserve the [earlier archive differences](../../diagnostics/README.md):
passing the deck's own gate is not a claim of 1% agreement with an archive.

## Tester 001 · batch 11

The tester's separate installation at `5a82f680` recorded 12/13 cases,
60/65 checks (`r11c`), plus 13 changed-input controls (`r11d`). Five
contact checks use equivalent models. The SIF problem required refinement.
These are not 13 new same-version archive matches. 34 tester assignments
remain. This branch reran the **three affected projects**, not all 13:

* **TEST_PRES_CHAM**: replace the temporary live multiplier with `factor*p`
  for both CG1 and DG1. Pressure starts at zero. Both recover 0, 8 and 16 kN
  and the final moment −2133.3333 N·m. Tip displacement difference 2.17e−18 m.
* **ELAS17**: use the original user weak form. Default thermal expansion
  passes. At ΔT = 0 the thermal solution is identically zero and the model
  still solves. The unchanged heated reference must reject this control.
  Do not repair a nonzero scalar functional as a missing load vector.
* **[DYNA8](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/dyna8.dgibi#L79-L114)**:
  replace the local interpolation by `elements.hex20_displacement_element()`,
  use unscaled physical stiffness and mass with consistent normalization.
  Ten bricks, 3×3×3 integration. All nine frequencies agree with an independent
  polynomial assembly to 1.39e−11 relative. The physical residual is below
  2.56e−11. **Still fails five of six 1% checks.** The lowest two modes
  per band (0, 50], (50, 100], (100, 150] Hz are global modes 1, 2, 3,
  4, 6, 7. Slot five compares an axial 130.489 Hz with a bending reference
  of 105 Hz (+24.27%). Global mode five is strong-axis bending at 90.116 Hz
  (−14.18%). Relabelling modes cannot fix this. Keep the original order and
  limit pending an independent same-input Cast3M spectrum and mode shapes.

## Reproduce and interpret

Wheel built with required native extensions from the sources at `33244a6f`;
installed outside the checkout on macOS arm64, CPython 3.11.15. The
[receipt](mixed-fracture.json) records the wheel digest, inputs, rejected
claims and raw measurements. No user installation was changed.

1. Copy the project and inputs to a clean directory. Use `agentfem check`,
   then `agentfem run --local-runtime --run-id ID --require-verified --json`.
   Use the recorded configuration, replacing IDs for new runs. The two
   fracture model hashes match [the original projects](../../diagnostics/fracture/evidence.json).
   Their meshes and the tester's model collection are external to this branch.
2. `agentfem inspect RUN --json` and `agentfem verify RUN --json` on each
   output directory passed file checks. All 12 solves completed; 8 exited 0,
   4 exited 3 for the recorded claims (two heat controls, the changed
   thermal load, and the unresolved frequency comparison). The last is
   **not** a designed negative control.
3. Follow the two linked independent field readers above. The mixed block
   path is serial, straight-edged and scalar; only identical node IDs are
   tied. Reject split traces by default. Corner and quadrature checks are
   not a proof of validity everywhere for arbitrarily distorted bricks.
4. Installed `capabilities --task` (mixed-heat, crack-integrals, modal-band)
   and `--api` resolved all eight listed signatures. Related serial
   regression: 838 passed, 3 MPI-only skips. Two ranks: 51 passed per
   rank, one serial-only skip, including the three missing serial checks.
   These overlap. The no-JIT mixed patch is a local runtime test.
