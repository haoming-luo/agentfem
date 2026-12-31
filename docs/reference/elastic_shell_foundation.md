# Elastic shell foundation

Use `fields.shell(domain)` with a midsurface embedded in 3D. The linear
operator selects P2/CR1 on affine triangles and Q1/Q1 with tied transverse
shear on four-node quadrilaterals. A warped mesh also uses membrane tying.
The section is uniform, isotropic and symmetric about the midsurface.
Rotations are infinitesimal. The four-node route is experimental.

## One-sided sections on line shells

For a strip or meridian represented by straight two-node intervals in 2D,
use the original `operators.line_shell_operator` and the solved three-component
field. This is a different element from the surface shell below.

```python
section = results.line_shell_section(
    K, displacement, at=vertex, toward=next_vertex, layer=1., load=distributed_load
)
longitudinal, hoop = section.stress
```

`toward` selects one incident segment. The positive face is on the right
of this ray; reverse both ray and layer to keep the physical face on a
straight member. Layer 0 is the middle, ±1 are the faces. For revolution
use (radius, height) off the axis. The call is collective across ranks.

- `stress` is the endpoint of a linear projection from three Gauss points
  along this segment. It never averages across branches.
- `surface_stress` uses the midsurface area measure in the same linear
  projection. This weights each Gauss station by its radius in revolution.
- `direct_stress` evaluates the interpolated kinematics at the vertex.
- With the corresponding `operators.line_shell_load`, the end actions
  give axial force and bending moment per width and `equilibrated_stress`
  (longitudinal). Supply only distributed loads, including explicit zero
  for unloaded segments. Do not subtract concentrated nodal forces.

For a shell of revolution the default uses the midsurface radius for
all layers. Select `layer_radius=True` on the stiffness for a finite-radius
correction on each straight segment. At signed normal distance z, the
circumference ratio is q = 1 + z n_r/r. Divide the hoop strain by q and
multiply virtual work by q. Stiffness and section forces use the same
three-point Gauss thickness rule; the pressure acts on the midsurface.
The full thickness must have positive radius at each meridian integration
station. Check the pole separately. This option does not add transverse
shear or replace straight chords by curved elements. End actions remain
available but `equilibrated_stress` is None: the classical linear recovery
from two moments no longer applies.

These stress estimates can differ on a coarse meridian. Keep the
recovery convention fixed in comparisons and check refinement separately.

## From a shell mesh to a result

The runnable project is in `examples/shell_edge_bending`. Given a panel
with two named edges and a static solid study with `assumption="shell"`:

```python
shell = model.field(fields.shell(panel))
K = operators.linear_shell_operator(shell.trial, shell.test,
                                    young=200_000., poisson=0., thickness=2.)
model.clamp(shell, on=edges["root"])
model.load(loads.shell_edge_moment((0., 20., 0.), on=edges["tip"]))
result = model.step(target=shell, K=K).solve_result()
```

The clamp fixes both translation and rotation on the selected edges.
For separate supports use `shell.displacement` or `shell.rotation`.
Edge traction and distributed force act on translation, per reference
edge length and midsurface area respectively. An edge couple acts on
rotation, per reference edge length. Use registered loads or an explicit
load vector, not both. The stiffness already defines the section.

## Formulation and sources

With unit cell normal n and projector P=I-n⊗n, membrane strain is
sym(P grad(u) P), director change is theta×n, curvature is
sym(P grad(theta×n) P), and transverse shear is
P(grad(u)^T n + theta×n). Isotropic plane-stress energy is integrated with
thickness factors t and t³/12. Transverse shear uses kappa=5/6.
Drilling strain is `(theta-curl(u)/2)·n`; its stiffness is
`drilling_scale*E*t³/cell_diameter²`. The scale is numerical, not a fitted
material parameter. Full degree-two quadrature is used.

Sources reviewed 2026-12-02:

- [Bleyer, linear shell formulation](https://bleyerj.github.io/comet-fenicsx/tours/shells/linear_shell/linear_shell.html):
  faceted P2/CR kinematics and drilling stabilization; our implementation uses
  coordinate-free projected tensors. No external shell package is required.
- [COMSOL Scordelis–Lo verification](https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.scordelis_lo_roof/scordelis_lo_roof.html):
  geometry, diaphragm/symmetry conditions and refined displacement.
- [Abaqus pinched-cylinder benchmark](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-pinchcyl.htm):
  independent membrane/bending discriminator and mesh sensitivity.
- [SOFiSTiK benchmark 41](https://docs.sofistik.com/2026/en/verification/_static/verification/pdf/be41.pdf):
  confirms the one-quarter point load on the eighth model and reference
  displacement 1.8248e-5. Its tabulated dimensional presentation differs from
  the conventional self-consistent benchmark; inputs below are frozen explicitly.

## Predeclared gates and observations

`tests/test_linear_shell_foundation.py` records all refinement values in JUnit.

| Check | Gate | Observed |
| --- | --- | --- |
| Scordelis–Lo roof, regular and distorted 8/16/32 grids | Within 2% of -0.302; last-grid change <0.5% of reference | -0.301556 and -0.301541; worst error 0.153% |
| Drilling multiplier 0.1/1/10 at 32 grid | Response spread <2% | 0.057% |
| Curved free mesh | Exactly six rigid modes; next normalized eigenvalue >1e-10 | Six near-zero modes; next 3.44e-6 |
| Rigid motion | Energy normalized by E*t*area*rotation² <1e-20 | Passed |
| Flat embedded shell, rotated/distorted; t=1e-2/1e-3/1e-4 | Clamped thin reference within 2%; thin refinement improves >5× | Passed |
| Constant membrane strain | Energy error <1e-11 relative | Passed |
| Pinched cylinder, regular/distorted 8/16/32/64 | Reference error <5%; last change <5%; error reduced >2× | -1.850709e-5/-1.850421e-5; worst error 1.42% |
| Static work identity | Relative difference <1e-7 | Passed |

Roof inputs: R=25, full length=50, t=0.25, E=4.32e8, nu=0,
global vertical area load=-90, quarter arc=40 degrees. The older quoted
-0.3086 and COMSOL's refined -0.302 are both recorded; they are not silently
treated as the same reference. This is comparison with published values, not
a locally executed commercial solver.

Cylinder inputs: R=300, full length=600, t=3, E=3e6, nu=0.3,
opposing unit point forces. The eighth model has a quarter force at its crown.
The original 8/16/32 sequence failed the 5% last-grid-change gate despite
already being close to the reference. Adding 64 confirmed that gate without
changing tolerance. The failed sequence remains in the evidence record.
The 64-grid value crosses the thin-shell reference; no claim of monotonic
error or exact shell-theory equivalence is made.

```sh
python -m pytest tests/test_linear_shell_foundation.py -q \
  --junitxml=shell-tests.xml -o junit_family=legacy
```

## Standard results and distributed workflow

`examples/elastic_shell_roof.py` uses the existing Model → Step → Result
workflow. `U` is a three-component displacement, `UR` is the axial rotation,
and `SF`, `SM`, `SQ` are membrane, bending and transverse-shear resultants.
The generalized mixed unknown is not exported as displacement. `SM` is
conjugate to the curvature defined above; it is not a claim of identical
local-axis sign conventions in other solvers. Section resultants are DG0
projections in global Cartesian coordinates, with no interelement smoothing.

CR rotations are nonconforming facet moments, not nodal vectors. The result
retains their original space; visualization uses explicitly named `UR_CELL`
cell averages through the common output writer. Declared force and length
units determine resultant units; otherwise units remain unspecified.

The distorted roof checks compare all owned displacement values, the free-edge
response and work in serial, two and four processes. A last-rank rejection
checks collective field rollback. Distributed XDMF is read through the common
AgentFEM reader; the companion PVD is checked with PyVista. Direct VTK reading
of the legacy multi-collection distributed XDMF failed in the local runtime;
that reader failure is not hidden by claiming native-reader compatibility.

```sh
python examples/elastic_shell_roof.py --cells 16 --output shell-results
mpiexec -n 4 python -m pytest tests/test_parallel_shell_workflow.py -q
```

## Four-node validation · 0.5.5 Track B

Local checks on 2026-12-17, based on main `3960d179`. The planar control
uses continuous Q1 translations and axial rotations on convex facets.
Only the planar control excludes warped cells. The public linear operator
also handles bilinear warping as described below. Folded and collapsed
elements are rejected. The plastic shell factory accepts flat XY triangles
and four-node quads, not warped quads. See the
[four-node finite-rotation tests](plastic_shell_development.md#four-node-plastic-strip).

The two covariant transverse shears are tied at opposite edge midpoints
and interpolated across the element. On a trapezoid, the edge tangent
and midpoint rotation both vary. Interpolating their product requires
the correction `s*(1-s)*dot(delta_director, delta_tangent)` on [0,1].
The tests independently evaluate the four edge differences on a skew cell.
Assembly and recovery use the same tied shear. A local DG1 coordinate field
represents reference coordinates for FFCx; it adds no solution unknowns.
The membrane term is still the compatible Q1 strain. See
[Ko, Lee and Bathe, 2016, Fig. 2](https://web.mit.edu/kjb/www/Principal_Publications/The_MITC4_plus_shell_element_and_its_performance.pdf)
for the MITC4 ties and the distinct MITC4+ membrane treatment.

The inputs and tolerances above also apply here. The 32-grid roof passed
the displacement criterion but **failed** the 0.5% last-change criterion
(0.547% regular, 1.019% distorted). The 64-grid check retained both limits.

| Quantity | Regular | Distorted |
| --- | --- | --- |
| Roof vertical displacement, 8 / 16 | -0.294074 / -0.299028 | -0.287357 / -0.297031 |
| Roof vertical displacement, 32 / 64 | -0.300680 / -0.301395 | -0.300108 / -0.301194 |
| Roof 32→64 change relative to 0.302 | 0.237% | 0.360% |
| Pinched cylinder, 64 | -1.836812e-5 | -1.836777e-5 |

At the free-edge midpoint the regular and distorted 64-grid results differ
by 0.20% and 0.27% from the −0.302 m fine mapped-mesh value in
[COMSOL 6.4, Table 1](https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.scordelis_lo_roof/scordelis_lo_roof.html).
This compares the same physical measurement across different meshes.

The free distorted roof has six rigid modes; the next normalized eigenvalue
is 3.46e-6. The membrane, constant bending, drilling sensitivity and rotated
thin-plate checks passed. Pure bending recovers the prescribed moment with
zero membrane force and shear. Standard output uses nodal `U` and `UR`,
not `UR_CELL`. Two and four ranks reproduced serial displacement and work;
distributed output readback and last-rank failure rollback passed.

```sh
python -m pytest -q tests/test_linear_shell_foundation.py tests/test_thin_structure_results.py -k mitc4 -o junit_family=legacy --junitxml=mitc4.xml
mpiexec -n 2 python -m pytest -q tests/test_parallel_shell_workflow.py -k mitc4
mpiexec -n 4 python -m pytest -q tests/test_parallel_shell_workflow.py -k mitc4
```

### Warped quadrilateral and twisted beam

The warped formulation uses the membrane tying of
[Ko, Lee & Bathe (2017), equations 17–26](https://web.mit.edu/kjb/www/Principal_Publications/A_new_MITC4%2B_shell_element.pdf)
with a bilinear midsurface and its unit normal as director. It is not a
replica of the entire continuum shell or an alias for S4/S4R. A direct
five-sample construction checks the compact membrane formula. On planar
facets it reduces to the compatible strain. On warped cells, use the
normal at each shear tie and differentiate the tangent basis in bending.
Both regular and skew saddle meshes have six rigid modes. For the analytic
isometry of `X=(x,y,xy)`, the integrated squared curvature approaches the
independent solution with second-order convergence on 2, 4 and 8 grids.

Twist a 12 × 1.1 in strip by 90°, clamp one end and apply a point load
at the opposite midpoint. The fixed section spans Z. E = 29 million psi,
ν = 0.22. Test each direction separately. Limits: each final displacement
within 2% of reference; change from 8 × 48 to 16 × 96 below 1% of reference.
These are project gates, not tolerances imposed by the reference authors.

| Thickness (in) | Force (lbf) | Reference Y, Z (in) | 16 × 96 Y, Z (in) | Worst error |
| --- | --- | --- | --- | --- |
| 0.32 | 1 | 0.005424, 0.001754 | 0.00541337, 0.00174168 | 0.703% |
| 0.05 | 1 | 1.390, 0.3431 | 1.38724, 0.342803 | 0.199% |
| 0.0032 | 1e-6 | 0.00524993, 0.00129514 | 0.00524699, 0.00129248 | 0.206% |

First two rows: [Abaqus twisted beam, tables 1–2](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-twistedbeam.htm).
Last row: [Benchmarking Computational Shell Models, table 10](https://link.springer.com/article/10.1007/s11831-022-09798-5),
extrapolated S4 results with transverse axes exchanged to match the clamp.
On the 2 × 12 ultrathin mesh, changing only the membrane interpolation
reduced Y/Z errors from 2.05/2.73% to 0.37/1.42%. This does not imply
an improvement for every geometry. In the thick case the 8 × 48 grid
missed the last-change gate, so the study retained a fourth mesh.

The ultrathin benchmark reached a relative work gap of 3.50e-6 on the
initial solve. When the gap exceeds 1e-7 the test reassembles the residual
from the weak form and applies one correction with the same factorization.
It checks the original work limit and records both gaps. This correction
is local to the benchmark, not the default linear solver.

### Material sides and readback

On four-node shells request `S_SP1`, `S_SP2`, `S_SP3` explicitly for the negative surface,
midplane and positive surface relative to the oriented cell normal.
The default remains `SF`, `SM`, `SQ`. These are small-strain elastic,
cell-averaged in-plane stresses in global axes, not Gauss-point history
or three-dimensional shear. The stress at signed offset z is
`SF/t + 12*z*SM/t³`. Reversing the entire mesh exchanges the physical
sides. Reversing only one adjacent element fails the edge winding check.
Disconnected components still require a chosen positive side.

A 4 × 4 saddle passes mesh write/import, static solve, XDMF readback,
and reconstruction of force and moment from the three layers. Compare
by physical position, not rank or array index. The check also exposed
two independent output errors: collapsed primary fields may renumber
the nodes, and a missing XDMF precision can downcast Float64 in VTK.
The writer pairs local element nodes. The reader adds missing precision
from dataset headers to the temporary descriptor only.

```sh
python -m pytest -q tests/test_mitc4_warp.py tests/test_twisted_shell.py -o junit_family=legacy --junitxml=warp.xml
mpiexec -n 2 python -m pytest -q tests/test_mitc4_warp.py -k import
mpiexec -n 4 python -m pytest -q tests/test_mitc4_warp.py -k import
```

Local installation evidence, 2026-12-17: archive `3c80f80d`, CPython 3.11,
macOS arm64, FEniCSx environment, one OpenBLAS and OpenMP thread per rank.
Built `agentfem-0.5.5.dev0-cp311-cp311-macosx_11_0_arm64.whl` without
dependency downloads (SHA-256
`205abffc4457722c94649cae3c1c25e2dd596436bb3d29d5a5b5ba0b49b262f8`).
Installed into an empty target and checked the imported operator path
on every rank with the repository pytest path setting disabled.
The two test files above plus `tests/test_xdmf_layout.py` passed 52 tests
in 5.01 s with warm forms. All 24 beam deflections matched the source
run. Two and four ranks each passed both import tests, including
rejection of a reversed element. These are local regression timings,
not cold-start measurements or a public CLI acceptance run.

### Installed project check · 2026-12-17

From archive `a26579fd`, same platform and thread budget, install the
development wheel into a fresh target in the existing FEniCSx environment.
Wheel SHA-256: `542ff74993ee47f543eccbae32fe15b12abdf82dff7b6716463b26b135e32629`.
In `examples/shell_edge_bending` run:

```sh
agentfem check --json
agentfem run --name bending --json
agentfem inspect --json
agentfem verify --json
```

Run `20261217T152706Z-80419d`: 80 cells, 105 nodes, 630 unknowns.
The recorded public execution call took 0.211 s with warm forms, excluding
CLI startup. The input record includes the case hash, clamp, edge couple,
plate dimensions and section. File integrity passed with no issues.

For a 100 × 20 × 2 mm plate with E = 200,000 MPa and ν = 0, the applied
moment per unit width M = 20 N implies curvature 12 M / (E t³). The
viewer frame was deformed once with `U`; all three cell fields retained
their XX labels. Tests use all nodes and cells, not only the tip or means.

| Quantity | Analytical | Installed result | Absolute limit |
| --- | ---: | ---: | ---: |
| Tip Z (mm) | −0.75 | −0.749999999934 | 2e-9 |
| Tip rotation Y (rad) | 0.015 | 0.0149999999991 | 2e-10 |
| SM XX (N) | 20 | 19.9999999987 | 1e-7 |
| Mean face / middle / face XX (MPa) | −30 / 0 / 30 | −29.9999999981 / 0 / 29.9999999981 | 2e-7 |
| Strain energy (N mm) | 3 | 2.99999999973 | 3e-8 |

External work differed from strain energy by 8.70e-11 N mm.
`test_elastic_shell_project.py` also reverses the moment and doubles the
thickness separately. With repository path injection disabled, that suite
and the three readback/warp suites above passed 60 tests. Two and four
ranks passed the installed import checks. This covers the viewer's data
and deformation path, not browser controls.

The [joint checks](../release_055.md) exercise this project with the material
and spatial contact changes installed together. Plasticity, contact and
dynamics have separate tests.

## Remaining product gates

Point-force injection in the pinched-cylinder
benchmark is an explicit test-vector load; generic mixed-field point loading
is not yet available through the linear Study route. Do not advertise it as
an end-user example. Finite rotations, plastic section integration,
thickness/offset contact and forming have separate gates. The existing
solid-J2 admission continues to reject an embedded shell mesh.

See [nonlinear shell development](plastic_shell_development.md) for local
constitutive and finite-rotation candidates, their references and remaining
global integration gates.
