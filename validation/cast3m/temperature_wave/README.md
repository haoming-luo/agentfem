# T3 · heat storage and prescribed temperatures

A 100 × 10 mm insulated bar starts at 0 °C. The left end stays at 0 °C;
the right end follows 100 sin(πt/40) °C. Sample (80, 0) mm at 32 s.
All [four inputs](../inputs.csv) require 36.6 °C within 5%. Independent
Fourier solution: 36.603116 °C. These are FE comparisons at 1 s steps,
not identical Cast3M time integrators or triangulations.

| Input | Model | Run ID | Probe °C |
| --- | --- | --- | ---: |
| tran10 | 10 Q4, one capacity and conduction operator | full-quad10 | 36.893145 |
| tran12 | 20 T3, split operators | full-tri12 | 37.337969 |
| tran13 | 20 Q8, split operators | full-q813 | 36.108345 |
| tran14 | 20 T6, split operators | full-p214 | 36.020722 |

```bash
agentfem check
agentfem run --require-verified --run-id full-q813 -- --deck tran13
agentfem run --require-verified --run-id full-half13 -- --deck tran13 --peak 50
agentfem run --require-verified --run-id full-wrong13 -- --deck tran13 --omit-capacity
```

Use the [run index](../evidence/2026-12-28/extension.json) for all IDs.
The second reader predicted that halving amplitude halves all rises and
both signed rates. Omitting 200 J/(kg K) must **fail** the probe (exit 3)
despite balanced heat. The [reader](../check_thermal.py) checks the
33 stored fields per run, boundary values, probe, amplitude and heat balance.
From the repository root, pass the two installed-project output directories:
`python -m validation.cast3m.check_thermal BAR/outputs/temperature_wave PLATE/outputs/convective_plate`.

### Reuse

Select `elements.quad8_scalar_element()` in `fields.temperature` for nodal
S2 on a quadrilateral mesh. This does not enable importing curved Q8
geometry. Request `results.heat_reaction_history("right", on=hot, unit="W/m")`
on the actual constraint returned by `model.prescribed_temperature`.
In linear implicit Euler without MPC, inward rate is the sum of the support
rows of C ΔT/Δt + K T − Q. The first zero is a placeholder. The existing
energy residual includes strong reactions: compare it to Δt times the
sum of all such rates. Crossing supports cannot be counted twice.
