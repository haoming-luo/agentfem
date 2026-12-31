# Thermal shock in a clad cylinder · tran9 and tran11

Two time schemes, **one** heat-transfer problem. The inner fluid first
warms, then cools the wall. All other faces are insulated. The 41 axisymmetric
Q1 cells span 7.5 mm of cladding and 200 mm of base metal. Radius at the
fluid is 1.994 m, slice height 5 mm. Conductivity and volumetric heat
capacity depend on temperature; fluid temperature and film coefficient
depend on time. The SI model starts at 287 °C.

[tran11](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/tran11.dgibi)
uses the [implicit scheme](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/procedur/transnon.procedur)
throughout. [tran9](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/tran9.dgibi)
uses it to start [DUPONT2](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/procedur/dupont2.procedur#L415-L432).
From step two its fluid loads are taken at the midpoint; with old states
T₀, T₁ and unknown T₂ it evaluates properties at 1.5 T₁ − 0.5 T₀ and
conductive and film fluxes at 0.75 T₂ + 0.25 T₀. AgentFEM supplies the
nonlinear solve, acceptance and output. This tests fixed steps, not restart.

## Repeat from an installed PETSc environment

Copy this directory outside the checkout. Supply the unedited public inputs
above, not the private output of another run. The case checks each SHA-256
and reads numeric lists only. Example for the full tran9 run:

```bash
agentfem check
agentfem run --run-id n9f --require-verified --json -- --deck tran9.dgibi --full
agentfem run --run-id n9fhalf --require-verified --json -- --deck tran9.dgibi --full --half-swing
agentfem run --run-id n9fzero --require-verified --json -- --deck tran9.dgibi --full --insulated
```

The last command must **exit 3**. The readable, converged result is
scientifically wrong. Check its files separately, then reopen every frame:

```bash
agentfem verify outputs/thermal_shock/n9fzero
python readback.py tran9.dgibi outputs/thermal_shock/n9f outputs/thermal_shock/n9fhalf outputs/thermal_shock/n9fzero
```

Repeat with `tran11.dgibi` and `n11f`. For standard runs omit `--full`
and use `n9a`, `n11a` and the same suffixes.

## Acceptance and results

At each requested time compare 42 top-edge temperatures with the deck's
TRIO table. Use the mean of absolute relative errors **in °C**, strictly
below the indicated bound. No copied placeholder profiles beyond 700 s.
[Installed results](evidence.json) include the pointwise maxima as diagnostics.

| Run | Step × count | Limit | 300 s | 700 s | 1100 s | 2300 s |
|---|---|---:|---:|---:|---:|---:|
| n9a | 50 s × 14 | 1.5% | 0.0363% | 0.1865% | — | — |
| n11a | 50 s × 14 | 1.5% | 0.0568% | 0.1980% | — | — |
| n9f | 25 s × 92 | 1% | 0.0094% | 0.1418% | 0.1047% | 0.2915% |
| n11f | 25 s × 92 | 1% | 0.0273% | 0.0267% | 0.0788% | 0.1626% |

A separate radial quadrature checks each signed film heat increment
against staged capacity times temperature change, **not** an enthalpy
difference. The absolute error may not exceed 10⁻⁷ times the peak absolute
heat increment (scale floor 1 J). Maximum observed: 6.25 × 10⁻⁵ J or less.

Second-reader prediction: halving fluid excursions from 287 °C reduces
cooling without reversing heat flow. Temperature-dependent coefficients
prevent exact half scaling. Full runs retained 50.99% and 51.00% of net
heat loss. These changed runs check balance and direction, not TRIO.
Insulating the bore keeps every point at 287 °C. Energy still balances
but the mean error already reaches 1.6003% at 300 s in both schemes.
