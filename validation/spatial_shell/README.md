# Spatial shell verification

Use the 0.5.5 Track B development environment with PETSc real double,
MUMPS, DOLFINx 0.11 and the native extensions. Use Python without -O so
the validation assertions are active. Scripts propagate non-zero status.
The long integrations are explicit numerical gates, separate from the
ordinary unit suite. Use a new directory and a clean installed environment.

## L1. Geometry, force transfer and state

```sh
python -m pytest -q tests/test_spatial_shell_contact.py tests/test_shell_load_path.py
```

The analytical offset load integrates a sphere against a rigid plane.
The prescribed normal penalty gives force magnitude π k h (R−h)² and
moment e times that force. This checks quadrature and wrench signs.
The clamped seam test independently assembles the residual to measure
support forces and rotation reactions. The projected wedge checks static
balance with Coulomb sliding. These tests use the physical questions in
[NAFEMS R0081](https://www.nafems.org/publications/resource_center/r0081/)
as guides. They are analytical checks, without certification against the
original NAFEMS meshes or reference tables.

## L2. Legacy forming and unloading

```sh
set -eu
work=$(mktemp -d)
cp -R examples/numisheet93_draw_bend "$work/profile"
(cd "$work/profile" && python -m agentfem.cli run --project . --name checked)
python validation/spatial_shell/check_runs.py --profile "$work/profile/outputs/001-checked"
```

Keep the old exponent law, profile offsets and holder intact. The separate
clamped strip in L1 uses matching penalty laws and compares the peak force,
tool work and released displacement norm on swept triangles and 2D profiles.

## L3. Public hemispherical stretch

Use the unmodified [Abaqus SAX1 input](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/thinsheetstretching_sax1.inp).
Only its plastic hardening table is read. Preserve the original bytes for
the SHA-256 check. See [published strain plots, figures 5 to 7](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-thinsheetstretching.htm).
Set INP to the downloaded path and run from the repository root.

```sh
python validation/spatial_shell/hemisphere.py "$INP" 16 200000
python validation/spatial_shell/hemisphere.py "$INP" 24 200000
```

Each run checks the three cumulative strokes, comparing four radial and
four hoop nominal strains at each stroke with approximate plotted Standard
values. Errors are percentage points. The sampled gauges range from 10 to
40 mm every 10 mm. They do not measure the entire field. The reference
is axisymmetric. AgentFEM solves a quarter blank with two symmetry edges,
a fixed rim in translation, a spherical punch and a toroidal die.

## L4. Off-axis draw, withdrawal, refinement and installed replay

```sh
python validation/spatial_shell/off_axis.py
python validation/spatial_shell/refine.py
cp -R examples/spatial_shell_press "$work/press"
(cd "$work/press" && python -m agentfem.cli run --project . --name checked)
run="$work/press/outputs/001-checked"
python validation/spatial_shell/check_runs.py --spatial "$run"
python validation/spatial_shell/restart.py "$run"
pvpython validation/spatial_shell/paraview_check.py "$run"
```

Run the last line with ParaView's own Python. The script uses the XDMF
reader, Warp By Vector and the VTP reader. It exercises every time step
without GUI interaction. The other scripts require no ParaView installation.
The three sampled profiles contain 61 points each and are compared by the
joint Euclidean norm of displacement, not the norm of the original positions.
Use separate workspaces for successive attempts.

The [evidence record](../../evidence/contact/spatial-shell-055.md) gives
tolerances, failed pilot settings and scope.

## L5 pilot. One force-controlled translation

```sh
python validation/spatial_shell/force_control.py
```

Run four fixed increments with the eccentric triangulated punch, Coulomb
friction and two cylindrical supports. Keep the L4 penalty of 100000 N/mm³
and shorten the stroke to 0.4 mm for this inverse test. Repeat with the four
resultant loads as inputs. Check travel and final displacement to 1e-6 mm,
vertical forces to 1e-5 N and punch work to 1e-5 N mm. The direct run
is a consistency reference. L1 independently checks against closed-form
forces and restart. This test does not qualify a square-box draw.

## Barlat–Lian material and shell checks

Run these from the repository root against an installed wheel.

```sh
python -m pytest -o pythonpath= -q tests/test_barlat_lian.py tests/test_hill_surface_native.py
mpiexec -n 2 python -m pytest -o pythonpath= -q tests/test_surface_quadrature_candidate.py
python validation/spatial_shell/barlat_endpoints.py
python validation/spatial_shell/barlat_sheet.py
```

The first script checks 8,000 synthetic endpoints (seed 203) using a
spectral reconstruction of the returned stress. The second reports
six held-out yield stresses from independent tensile and bulge data.
It reports prediction errors without fitting the test stresses.
For the [forming comparison](../../evidence/contact/barlat-lian-055.md)
set `YIELD_MODEL = "Barlat89"` in the fresh project copy below before
starting the run. Do not change the experimental intervals.

## L5 square cup

Use the installed wheel with the native sheet extension and a fresh directory.
Run the two processes serially. A failed audit exits nonzero.

```sh
set -eu
work=$(mktemp -d)
cp -R examples/numisheet93_square_cup "$work/cup"
(cd "$work/cup" && python -m agentfem.cli run --project . --name checked)
full="$work/cup/outputs/001-checked"
python -m agentfem.cli verify "$full/result.json"
(cd "$work/cup" && python -m agentfem.cli run --project . --name replay -- --resume "$full/restart/draw15.json")
python validation/spatial_shell/square_cup.py "$full" --restart "$work/cup/outputs/002-replay"
```

The audit rejects missing increments, unbalanced loads, an incorrect
punch or die path, missing or mismatched frames, invalid layer data,
and a quarter-holder error above 0.01 N. The quarter Z imbalance limit
is 0.011 N. The 0.078 mm maximum gap penetration limit is an internal
penalty-method screen. It is not an experimental tolerance. Restart
comparison requires identical per-step tool data and exported fields in
the same build and environment.

To **require agreement with all three experimental envelopes**, run
`python validation/spatial_shell/square_cup.py "$full" --require-experiment`.
This stricter command currently exits nonzero. The [comparison](../../evidence/contact/square-cup-055.md)
retains every direction. Do not use the numerical gate as evidence that
the reconstructed geometry or material law matches all measurements.

## Figure templates

From the repository root with NumPy, h5py and Matplotlib installed, run

```sh
python -m validation.spatial_shell.cup_figures "$full" build/cup-plots
```

The command performs the numerical audit first. Keep the five 2400 × 1350
PNG files with provenance.json. It gives file digests, three experimental
checks, diagnostic profile samples and the independent diagonal measurement.
The source script sets the benchmark, sign conventions, symmetry and units.
For another benchmark import the data-independent functions in
[figure_templates.py](figure_templates.py). Supply a new input reader,
caption and physical checks. Intervals show every miss. Curves use raw
sample order. Mesh values must be finite cell data inside the fixed limits.
The templates use Matplotlib defaults for fonts and an English wordmark.

The [diagnostic reader](cup_diagnostics.py) expects a regular square Q1
quadrant in millimetres with a fixed in-plane origin. It integrates the
diagonal on the bilinear surface rather than connecting nodes by chords.
An intersection with the deformed outer edges is diagnostic only.

### Compare yield laws

With two verified runs of the same project, change only the yield law
in a separate project copy before solving. From the repository root run

```sh
python -m validation.spatial_shell.cup_materials \
  "$hill/outputs/001-checked" "$barlat/outputs/001-checked" build/law-study
```

The reader checks the case file digests and rejects other script changes.
It audits both HDF5 series and writes an English draw-in plot with a JSON
record of input digests, three gauge checks, arc lengths and OC thickness
estimates. The experimental interval is shown only at the final stroke.

### Compare directional and normal anisotropy

Use two independent project copies with `YIELD_MODEL = "Barlat89"` and the
same `n` (28, 42 or 70). Retain the three measured r-values in the first
copy. In the second copy replace only the ratios assignment with

```python
    r_bar = (1.79 + 2*1.51 + 2.27)/4
    ratios = dict(r0=r_bar, r45=r_bar, r90=r_bar)
```

This is the normal-anisotropy idealization. It cannot predict a difference
between rolling and transverse draw-in for these symmetric tools.
Run both from the virgin sheet. Pass their two explicit run directories
to the reader, in the indicated order.

```sh
python -m validation.spatial_shell.cup_stations "$directional" "$normal" > paired.json
python validation/spatial_shell/square_cup.py "$directional" --require-experiment
python validation/spatial_shell/square_cup.py "$normal" --require-experiment
```

The paired reader checks case digests against the current reference script,
binds each report to its inputs and audits the accepted histories. It retains
every pass and miss. Use the last two commands independently for strict
acceptance of each model. At 15 and 40 mm it also reports the changes in
distance from the Z axis against [ter Haar, Table 6.3](https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=131)
in X, Y and diagonal order. Those comparisons use experimental means.
Only the original projections at 40 mm enter the three interval tests.

To reproduce the comparison plot, collect the three paired JSON objects in
an array ordered by quarter mesh, or use the archived array.

```sh
python -m validation.spatial_shell.cup_station_plot evidence/contact/cup-stations-055.json build/stations.png
```
