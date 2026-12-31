# Six archive differences in five physical problems

[Baseline](../evidence/2026-12-28/batches-1-9.json) · [Deck hashes](../inputs.csv).
1% selected observations to investigate; it does **not** replace a deck's
physical criterion. All six original observations remain in the receipt.
The archive is a prior Cast3M run, not a new execution on the same mesh.

| Observation | Gap | Discriminating control | Finding |
| --- | ---: | --- | --- |
| elas4 · tip | 3.9602% | Change only membrane shear sampling: −30.443 → −31.684 mm. Add the alternate drilling stiffness: −31.698 mm. | Element formulation. Displacement is supplementary. |
| elas4 · axial stress | 3.9302% | Same switches: −108.297 → −112.682 → −112.727 MPa. | Same cause. Not just stress recovery. |
| [elas11 · axial stress](thermal_stress/README.md) | 1.1674% | Q9 → nodal Q8 moves stress by +1.2745 MPa. Align quadrature, temperature, geometry and recovery: −103.435923 MPa. | Interpolation and reported stress; both routes pass the −105 MPa check. |
| [endoaxi2 · damage](damage/README.md) | 1.0767% | 18 vs 72 vs 144 increments: +0.083%, −1.077%, −1.270% vs archive. | Time discretization dominates. Refinement approaches the rate solution, not the 18-step value. |
| [rupt4 · KI](fracture/README.md) | 1.3314% | Only change pressure work evaluation on the same field: 18.02062 → 17.78545 vs 17.78359. | Recovery accounts for most of the gap. Independent energy derivatives favour direct work; do not replace it. |
| [rupt9 · KI](fracture/README.md) | 1.0359% | Double inner angular resolution only: +1.036% → +0.206%. Change only the auxiliary field instead: 152.300 → 150.292 vs 150.738. | Sensitive to both. Exact 2026 mesh and extraction settings missing; attribution remains open. |

No evidence supports changing a default solver, optimizing against archived
values, or assigning the differences to a version bug. Request the exact
2026 mesh, load history and extraction instructions before any claim of
same-input parity for the two fracture tests.

## elas4 · folded shell under a torque

Run `python validation/cast3m/diagnostics/folded_shell.py` (NumPy only).
The [LE5 input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/elas4.dgibi)
prescribes a 1.2 MN·m end couple; check stress at A against −108 MPa
within 5%. The independent 96-facet assembly uses the same load, shared
rotations and root translation constraints in every row. Read stress
from the two adjacent axial traces at A. Hold transverse shear fixed.

| In-plane shear | Normal rotation | Tip (mm) | Stress (MPa) | Energy (J) |
| --- | --- | ---: | ---: | ---: |
| Full | spin | −30.44262 | −108.29655 | 18260.35 |
| Full | diagonal | −30.45503 | −108.33752 | 18267.80 |
| Centre | spin | −31.68445 | −112.68241 | 19004.99 |
| Centre | diagonal | −31.69793 | −112.72694 | 19013.08 |

See the public [strain interpolation](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/bcoq4.eso)
and [drilling stabilization](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/rigi3.eso#L763-L775).
The audit checks zero resultant, balancing root torque, twice the energy
against final load times displacement, and half-load scaling. The regression
compares the first and last rows to both original measurements. The
centre-sampled control is not a new production element.
