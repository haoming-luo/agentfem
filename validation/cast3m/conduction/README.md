# Distinguish a nodal heat source from a cell load

Run one input at a time, on one rank, from an installed package. The plate
has unit depth. SI units; temperatures in °C. Every run solves **three
separate problems**, not a single combined load.

```bash
agentfem check
agentfem run --require-claim source_power -- --input ther1
agentfem run --require-verified -- --input ther1 --source cells
agentfem run --require-verified -- --input ther3
agentfem run --require-verified -- --input ther3 --split
agentfem run --require-verified -- --input ther3 --affine
agentfem run --require-verified -- --input ther4
```

| [Pinned Cast3M input](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi) | Geometry, observation | Original max relative error in °C |
| --- | --- | --- |
| ther1 (71–148, 195–238) | TRI3 + QUA4, D2 | ≤5% |
| ther3 (101–314) | PYR5 + PRI6 + TET4 + CUB8, F4 at (0,1.5,6); volume faces or inferred SURF convection skin | ≤1.2% |
| ther4 (101–220, 229–331) | F4 at (0,2,6); regular Q2 control, **not** the original PY13/PR15/TE10/CU20 mesh | ≤1.5% |

The base is 10 °C; k = 100 W/(m K). Insulated sides give top temperatures
of 100 °C under convection and 11.2 °C under the 20 W/m² imposed flux.
Check the original source references too: 11 °C for ther1 and 10.36 °C for
both solids. These last two scripts use the full-height analytic formula.

## Load support

[CEA SOURCE notice](https://www-cast3m.cea.fr/index.php?notice=SOUR&page=notices)
and [CHALVS lines 84–133](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/chalvs.eso#L84):
SOURCE on the full model loads adjacent elements via shared nodes. Select
nodes at z ≥ 4 (y in 2D), including the interface. The diagonal test runs
with the *same* nodal coefficients. In contrast, `--source cells` integrates
only the layer 4 ≤ z ≤ 6. Neither setting is an adjustment to the reference.

| Check | ther1 | ther3 | ther4 Q2 control |
| --- | ---: | ---: | ---: |
| Restricted power (W) | 60 | 12 | 16 |
| Integrated nodal power (W) | 90 | 17.25 | 56/3 |
| First moment of nodal power (W m) | 400 | 77.75 | 80 + 32/3 |

On the plate the extra layer is a linear ramp. In ther3 it adds 3 W in the
brick and 2.25 W in the pyramids around J2 (each base function integrates
to 3/16 of the volume). Their first moments are 10 and 7.75 W m.
The Q2 layer uses the upper node shape t(2t−1), t=(z−2)/2.
For matching traces, testing with z/k gives mean top rise = first moment
divided by k times cross-sectional area. For the cell control the rise is
q(6²−4²)/(2k), only 0.2 K in the solids, so the original top check fails.

## Reconstructing the ther3 surface

From the repository root, with the installed PETSc build, run:

```bash
python -E -s validation/portability/verify_mixed_patches.py petsc mixed_patches.json
```

Compare `ther3.surf` (2019 source reconstruction) with `ther3.full`
(the original project using volume faces for both loads). In perimeter
order A B E C D F the two surfaces are inferred to contain FAB, FBE, FEC
and FCD. All six bottom nodes are fixed at 10 °C. The top convection model
uses these four TRI3s. Prescribed flux is applied to the **volume** model:
its supported Q4 and two TRI3s receive 60 W in total. At F4 the two
tributary areas differ (1 vs 0.875 m²). The verifier reuses the original
flux and source solutions. Neither comparison uses `--split`.

This reconstructs the surface, not an archived Cast3M result. The 17.25 W
check is for standard nodal interpolation, not a claim about a particular
Cast3M executable. See the [source and field checks](../diagnostics/installed-discrepancies.md).
Both unsplit configurations fail the same three extra checks. The verifier
expects those discrepancies; its success does not qualify the cases.

## Independent checks and controls

Check signed support power to 1e−9 relative, linear profiles to 1e−9 K,
and the nodal-source top mean on matching meshes to 1e−9 K. For the
cell-source control check plate and regular Q2 profiles at all nodes;
report the mixed linear discretization error separately.

The original ther3 volume connectivity is a **diagnostic**. Three quad faces
meet pairs of triangles. The model explicitly selects vertices-only coupling
to measure this mismatch. The original three point limits pass, but the
independent linear profile and convection power checks fail (CLI exit 3).
`--split` subdivides only the three affected pyramids on the matching
diagonals. Alternatively, `--affine` keeps the volume cells but restricts
the traces at the three interfaces to a common affine field. Neither
control replaces the original test. See the [installed field and source
audit](../evidence/2026-12-30-traces/README.md).
The [independent assembly](../diagnostics/installed-discrepancies.md) separates
this mismatch from the original underintegration of P1 prism gradients.

With `--flux 40` the imposed-flux rise and power double while the other
loads are unchanged. With `--omit-source` the temperature returns to 10 °C
and the source checks must fail. These are numerical comparisons, not an
execution of Cast3M or an experimental validation.
