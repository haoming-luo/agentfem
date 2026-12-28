# Two fracture discrepancies: same-field checks

The 2026 archive is a second comparison, not a substitute for the original
checks. Keep the two discrepancies open for identical-deck comparison. The
controls below identify a mechanism for each gap without changing either
solver, model, tolerances or reported quantities in the original runs.

## rupt4 — pressure work on a crack face

The [source deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/rupt4.dgibi)
checks 17.7245 within 5%. The three-radius result 18.020367 is 1.331% above
the archived 17.783591 (daN/mm^1.5). The half-width is 600 mm, not the
intermediate mesh division at 200 mm. Halving the width *increases* K to
19.003902. This is a deliberately changed geometry, not a candidate fix.

On the saved quadratic mesh, differentiate external work minus elastic
energy at fixed displacement coefficients, doubling the quarter-model rate
for the other lip. Full load times displacement equals twice the stored
energy. The three virtual extensions give 18.020659–18.020917; omitting
pressure work gives 9.946–12.686 and destroys path independence. Solving
again at crack lengths 100 ± 0.50 and 100 ± 0.25 mm independently gives
18.018761 and 18.018755 from twice the derivative of stored energy.

The [pressure term in G_CALCUL](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/procedur/g_calcul.procedur#L1366)
motivates a control using nodal force times recovered displacement gradient.
Use the same displacement, four topological layers and bulk contribution
(59.540729 N/m). Changing only the face work from direct line variation
(88.217209 N/m) to nodal recovery (84.385956 N/m) shifts K from 18.020619 to
17.785454, within 0.011% of the archive. Doubling mesh density halves the
difference between the two estimates (0.2352 to 0.1172); four layers then
span a shorter distance. The control uses arithmetic recovery on Q9, not a
claim to reproduce the exact Cast3M mesh, recovery weights or version.

## rupt9 — discretization of the mixed-mode split

The [original deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/rupt9.dgibi)
uses 150.37 and −71.4 with 2% tolerance. The sixth layer gives
(152.299959, −72.720180) against archived (150.738477, −72.382211):
+1.036% and +0.467% in magnitude. Compare the deck numbers, **not** an
asserted match of unit metadata: the project uses N and mm, while the
archive table labels the intensities in daN/mm^1.5. The archive probes
KNUM, as in the [current CEA example](https://www-cast3m.cea.fr/index.php?exemple=rupt9&page=exemples),
rather than the old deck's variable names.

* On each of six layers, the derivative of saved-field energy agrees with
  direct J to relative tolerance 1e−7. Layer six gives 0.127089 N/mm;
  reconstruction from the two modes gives 0.129600. Agreement in J alone
  cannot validate a mode split. Layer four's KII = −72.902399 falls outside
  the original band; the preselected reporting layer remains six.
* On the same FE field, support and quadrature, an analytical Williams
  gradient in the interaction integral gives (150.291970, −72.939490)
  instead of the nodal auxiliary with work correction and normalization.
  Degree 6 and 10 quadrature give KI = 150.229600 and 150.229601. These are
  sensitivity checks, not replacements for the requested method. See
  [CEA on UANA and GANA](https://www-cast3m.cea.fr/index.php?notice=g_theta&page=notices).
* With the original extraction and outer mesh, doubling only the first five
  angular divisions from 2 to 4 gives (151.049038, −72.419664): the KI gap
  falls to 0.206%. The crack, load and six-layer rule stay fixed.

Neither control identifies a need to change a general solver. To assign an
exact version effect one needs the [2026 run](https://github.com/Pyrucast/pyrucast/tree/fc0372b3aacc1e3c6377f8b55f67d971361bc3e1/validation/06_fracture)
mesh, procedure revision and intermediate work terms, not just scalar probes.

## Extract from a solution

Use the same material, units, tip frame, quadrature and supports as the model.
Choose the comparison paths before reviewing their values.

```python
from agentfem import fracture, units

# Loaded straight lips: global applied traction, symmetry counted only once.
paths = fracture.dolfinx_j_integral_paths(
    domain, stress, displacement, tip=tip, integration_radii=radii,
    face_tractions=[(lip, traction)], symmetry_factor=2)
report = fracture.j_integral_summary(paths, material=elastic, units=units.si())

# A different problem: equilibrated, unloaded, straight tip on serial P1/P2 triangles.
patches = fracture.discrete_tip_study(
    displacement=triangle_u, tip=slit_tip, material=steel,
    layers=range(1, 7), quadrature=triangle_rule)
signed = patches.summary(diagnostics=True, units=units.n_mm_mpa())
```

Here `elastic` and `steel` are `linear_elastic_fracture_material` records.
J includes **minus** the signed face work. Omit `material` for signed J
alone; negative J cannot give real equivalent K. Units label, never convert.
For the split, K_I opens along the local normal, positive K_II shears along
the extension. Both raw and work terms are in K units; the self-J ratio
is dimensionless. The internal-force residual tests equilibrium, not mode accuracy.

## Reproduce

Use the two original batch projects identified in [evidence.json](evidence.json).
Pass their completed run directories (containing result.json and plate.h5
or fields_triangle.h5 respectively) to the installed FEniCSx environment:

```sh
python field_audit.py /path/to/rupt4/run /path/to/rupt9/run
python field_audit.py /path/to/rupt4/run /path/to/rupt9/run --reports
```

Both commands reopen the original nodal fields, check the three signed
paths against J.csv and differentiate energy independently at all six
patches. The second prints the public reports instead of the controls.
The original path span is 0.01223%; the largest patch residual is 1.74e−13.
At layer six the J mismatch is still 1.938% (0.271% after angular refinement).
Neither a small residual nor a small path span certifies a reference match.

The script does not solve or edit a project. Input hashes identify this run;
a fresh run has its own metadata. To reproduce the changed-input controls,
use separate project copies. The receipt records half-width, half-crack
length and refinement for each run: set W in metres, CRACK_DELTA_MM relative
to 100 mm and CRACK_REFINE for rupt4. For rupt9 use the divisions above and
unchanged outer.npz. The refined pair uses fr7 and the angular refinement.
Run each copy via `agentfem run` and pass its output as above. No source
decks, external meshes or field arrays are redistributed here.
