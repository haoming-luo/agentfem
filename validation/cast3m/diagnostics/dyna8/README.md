# DYNA8: the fifth comparison is not the fifth pole

**Only 1 of 6 checks passes** in the saved AgentFEM run (`75f680c2`).
The [CEA input, lines 82–116](https://www-cast3m.cea.fr/index.php?exemple=dyna8&page=exemples)
defines six book targets and a strict 1% relative error limit. We check all
six. The [archived deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/dyna8.dgibi#L108-L127)
ends its loop with bare `FIN;` rather than `FIN BOUC;`. According to
[CEA's FIN notice](https://www-cast3m.cea.fr/index.php?notice=FIN&page=notices)
and [the implementation](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/fin.eso#L10-L56),
a normal exit alone would not establish six successful comparisons. These
are analytical targets, not a new Cast3M spectrum. See the [installed
audit](../installed-discrepancies.md) for the nine-pole and load controls.

**Selection.** The saved solid has 2, 3 and 2 poles in (0, 50], (50, 100]
and (100, 150] Hz. Taking the lowest two per band (`BASSE 2`) selects global
poles 1, 2, 3, 4, 6, 7. The eight tip nodes show that pole 6 at 130.488518 Hz
is axial (X), whereas poles 2 and 5 bend along Z. Slot 5 thus compares an
axial frequency with a 105 Hz bending target (+24.27%). Even the omitted
second strong-axis bend, 90.116122 Hz, is 14.18% below that target.

**Physics.** This 10 × 1 × 2 m cantilever has length/depth 5 in strong-axis
bending. The 105 Hz target is consistent with the slender-beam limit. A
Legendre Ritz calculation isolates the effects of shear flexibility and
rotary inertia, with the rectangular shear factor fixed at 5/6, not fitted.

| Beam approximation | First Z bend (Hz) | Second Z bend (Hz) |
| --- | ---: | ---: |
| Euler–Bernoulli | 16.763805 | 105.056973 |
| Rotary inertia only | 16.635300 | 99.789327 |
| Shear flexibility only | 16.371530 | 90.793699 |
| Both | 16.257307 | 87.555234 |

Shear lowers the second frequency more than rotary inertia. Their effects
are not additive. The independent full-integration 20-node brick check gives
90.116122, 88.573573 and 88.394654 Hz on 10×1×1, 20×2×2 and 30×3×3 grids.
Refinement moves away from 105 Hz; the beam estimates explain the scale,
not the entire three-dimensional response. Neither reordering nor replacing
a solid frequency with a beam estimate changes the acceptance decision.

**Replay.** Run `python ritz.py` here (NumPy only). The script compares 10
and 16 terms and checks the Euler–Bernoulli roots. Pass a saved run directory
as an optional argument to audit `result.json` and `modes.csv` without solving.
The [separate solid check](../../evidence/2026-12-28/mixed-fracture.md)
uses independently assembled stiffness and mass to check nine frequencies,
mass orthogonality and eigenpair residuals. On this run the largest relative
frequency difference was 1.3833e−11 and the largest relative residual 2.5555e−11.
