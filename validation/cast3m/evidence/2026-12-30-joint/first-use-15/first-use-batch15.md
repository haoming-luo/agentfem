# Batch 15: independent first-use checks

Installed AgentFEM 0.6.3.dev0 (provided build 058711e8), macOS arm64, serial,
one OpenBLAS/OpenMP thread, MESH_FACTOR=1. Only project inputs and CLI help
were consulted. Each ID denotes a clean copy of case.py and agentfem.toml.
Predictions were written before any run. No changes to claims or tolerances.
This checks AgentFEM behavior, not agreement with an external solver.

Run from the parent directory with the indicated inputs:
`agentfem run --project ID --run-id ID --local-runtime --require-verified --json`.
Read the exact manifest `ID/outputs/r15-CASE/ID/result.json` with
`agentfem show MANIFEST --json --summary` and
`agentfem verify MANIFEST --json --evidence`, never latest.
All six runs completed and their files passed integrity checks. Exit 3 below
means a rejected numerical claim, not a failed calculation.

| Case | Run ID | Input | Prediction | Measured | Claims passed; exit |
|---|---|---|---|---|---|
| ortho-vari-coq4 | shellzero | SPIN=zero | No drilling work; pass | Zero drilling work in 24 states; both work gaps <=1.14e-13 J | 7/7; 0 |
| ortho-vari-coq4 | shellspin | SPIN=mismatch | Keep nodal rotations zero; spin penalty only in shear; reject energy12 and energy23 | Gaps 6.250055e-9 and 6.250048e-9 J vs 1e-10 J; energy34 passed | 5/7; 3 |
| elas14 | beam500 | INPUT_SCALE=1 (500 N per tip) | Mean error below 2% | RPP 0.674127% | 1/1; 0 |
| elas14 | beam375 | INPUT_SCALE=0.75 (375 N per tip) | Both tips and formulations scale to 75%; nominal RPP near 25%, reject | RPP 25.234096%; largest ratio error 3.56e-15 or less | 0/1; 3 |
| testIC20 | prism499 | nu=0.499 | Corner Uz -1e-7 and -9.52381e-7 m; pass | -9.99999999981e-8 and -9.52380952355e-7 m | 6/6; 0 |
| testIC20 | prism490 | nu=0.490 in case.py | Tenfold corner displacements; same pressure; pass | -1.00000000000e-6 and -9.52380952381e-6 m | 6/6; 0 |

Independent readback and first-use friction:

- **ortho-vari-coq4.** From energy.csv, each of 12 shear states in shellspin
  had 6.25e-9 J drilling work. In extension the largest was 1.84e-40 J or less.
  Full K work minus section work matched the drilling contribution to 1.14e-13 J.
  SPIN=mismatch changes the spring definition, not prescribed rotations.
  The summary hides energy34; read the full claim list and CSV.
- **elas14.** Recomputed RPP from sweep.csv using only P2/CR B1; checked all
  40 displacement ratios separately (10 thicknesses, 2 tips, P2/CR and DKT).
  INPUT_SCALE affects the forces, not the 1000 N total reference. DKT is
  diagnostic, and P2/CR is not DST.
- **testIC20.** Only the material literal changed. Existing displacement
  references follow nu. In hydrostatic.npz checked every component at 6061
  positions against U=-(1-2nu)p*x/E, and 54000 pressure values per stage.
  Across both runs and stages, max absolute displacement error was 2.051e-15 m
  or less; max relative pressure error was 2.062e-11 or less. NPZ pressure is
  positive while signed mean stress is -100 kPa or -1 MPa. Trial von Mises
  stayed below 3.56e-5 Pa: elastic only. Exact corner equality missed by
  1.42e-14 m; lookup with 1e-10 m absolute coordinate tolerance gave one node.
- A restricted launch stopped at MPI initialization before creating any result.
  The six reported runs used authorized local MPI. Integrity verification alone
  returned success even for both rejected controls; inspect the scientific claims.
