# Installed extension checks · 28 December 2026

[Run IDs, exact arguments, wheel and input-script hashes, rejected claims and measurements](extension.json)
· [Deck identities](../../inputs.csv) · [Assignments](../../extension.csv).

One **macOS arm64 CPython 3.11.15** installation, built with native extensions
from the 0.6.3 development branch. All seven changed package sources
matched `10698c2e` byte for byte. Ran the six projects outside the source
tree. All 45 reached a solution; 30 base or changed-input checks passed,
15 prescribed negative controls failed verification (exit 3). All 45
passed file-integrity verification and were inspected by run ID. The
119 claims include controls; they are **not** 119 problems. The original
78-project campaign, the local independent readers and these installed
runs are separate evidence.

| Inputs | Check and independent evidence | Scope |
| --- | --- | --- |
| [tran10/12/13/14](../../temperature_wave/README.md) | 36.021–37.338 °C at 32 s vs 36.6 ±5%. Fourier 36.6031 °C. 396 frames; omitting capacity violates the probe despite balance. | Same T3 physical problem, four discretizations. |
| [ther8](../../convective_plate/README.md) | 17.89493 K vs 18.3 ±5%. Series 18.25376 K. Without side cooling 81.29676 K as predicted in 1D. | All three Q8 fields checked. |
| [tran9/11](../../thermal_shock/README.md) | Both schedules and both schemes. Worst station mean 0.292% vs 1.5% or 1% as applicable. 648 frames × 84 nodes. | Same clad wall. Nonlinear heat capacity; staged energy, not enthalpy. |
| [thme3](../../gap/README.md) | Switch at 83 s. P9 error 4.214% vs 5%. All 47 stations vs separate 1D quadratic elements. | One-way thermal switch, not mechanical impact. |
| [Four Mooney inputs](../../rubber_paths/README.md) | 252 frames. Reconstructed stress differs by ≤0.000024 Pa. Independent postprocessing preserves each absolute or relative gate. | Three sheets and one slightly compressible solid, not one test per component. |
| [gdep5](../../gdep5/README.md) | Cauchy stress and curve area errors 0.140% and 0.111%, both ≤1%. Independent 101 × 24 material-point comparison per run. | Registered TRAC input, not the later ECRO variant. |

## Reproduce

Copy each project separately; put the two unmodified shock inputs in
that project for the relative paths in the receipt. Run `agentfem check`
and the indexed commands. Use `agentfem inspect RUN --json` and
`agentfem verify RUN --json` on each **named** run, then the readers in
the linked instructions. Verification checks artifact integrity; the
readers check physics. Earlier per-project wheel IDs in the linked
reports document the first runs. This follow-up reran every row on
the single wheel identified in the receipt.

New platform paths: scalar nodal Q8, signed implicit-Euler support rates
including storage, and serial Q8 field histories. Static displacement
export retains the established Q9 display sampling. A VTK reader checks
the new Q8 layout independently. The targeted serial suite passed 404
tests (one distributed-only skip); the two-rank suite passed 25 tests
(two serial-only skips). These counts overlap. Tests include checkpoint
continuation, ambiguous boundary ownership and a separately assembled
folded shell. No fresh Cast3M execution or Windows/Linux qualification.

## Outstanding

- Of the platform's 24 assigned inputs, 13 now have scoped installed
  checks. [Ten finite-volume inputs](../../finite_volume/README.md) specify
  four face reconstructions. A continuous FE solution of the same PDE
  does not exercise them.
- [ther4m](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther4m.dgibi)
  needs a compatible PY13/CU20/TE10/PR15 assembly. The upper-volume
  source is 100 W/m³. Its executable check is D4 against 20.4 °C
  within 5%, not the printed 20.432 °C or the F4 probe of ther4.
  The regular Q2 control in [conduction](../../conduction/README.md)
  cannot close it.
- The other 47 inputs are allocated to tester 001. Each needs its own
  pinned source, rerun and independent acceptance; they are not counted
  in the results above. The original 15 additions also retain their
  [limitations](README.md). No 164-input pass rate is implied.
