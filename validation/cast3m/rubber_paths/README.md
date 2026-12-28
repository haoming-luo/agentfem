# Mooney–Rivlin · verify whole paths in four loading modes

Use the [pinned inputs](../inputs.csv), not a stress plot. Material:
C₁ = 183 kPa and C₂ = 3.4 kPa. All prescribed motions are linear in load
time 0–10. Compare the mean Cauchy stress to the incompressible analytical
solution at 21 equally spaced stations. No measured displacement is used
to set the reference. The default 3D input (ICALCUL 1) has a finite
20 GPa bulk modulus and therefore a small physical difference.

| `--load` | Source | Loading and interpolation | Error required in every component |
| --- | --- | --- | --- |
| solid | [Mooney_Traction3D](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/Mooney_Traction3D.dgibi) | CUB8, 2 × 2 × 2, axial stretch 4 | max error / peak analytical axial stress < 0.001 |
| tension | [Treloar tension](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/Mooney_LRGTreloar_Traction.dgibi) | T6 plane stress, axial stretch 4 | same relative test |
| biaxial | [Treloar biaxial](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/Mooney_LRGTreloar_Bitraction.dgibi) | Q8 plane stress, stretches 11 and 3 | max error < 0.001 **Pa** |
| shear | [Treloar shear](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/Mooney_LRGTreloar_Cisaillementsimple.dgibi) | Q4 plane stress, prescribed perimeter, shear 3 | max error < 0.001 **Pa** |

Copy this project outside the checkout. For each mode, run:

```bash
agentfem check
for mode in solid tension biaxial shear; do
  agentfem run --require-verified --run-id "$mode" -- --load "$mode"
  agentfem run --require-verified --run-id "$mode-half" -- --load "$mode" --scale 0.5
  agentfem run --require-verified --run-id "$mode-wrong" -- --load "$mode" --first-only
done
python check.py outputs/rubber_paths
```

Expect exit 3 for each wrong run. The material control holds initial shear
modulus fixed but omits I₂. In simple shear the shear stress remains
1,118,400 Pa; **both normal stresses** miss by 61,200 Pa. With half
travel, shear stress halves and the normal stresses drop to a quarter.

The [reader](check.py) uses all displacement nodes, checks affine motion,
fits F, then recovers principal stresses by singular values and a separate
volumetric or plane-stress calculation. A 0.001 Pa round-trip check is
additional to the deck checks. See [component errors and rejected claims](../evidence/2026-12-28/extension.json).
No assertion of solver-iteration parity or of other 3D options.
