# Batch-1 installed numerical acceptance, 2026-11-29

## Current checkpoint

The entries below are chronological; earlier failed trials and pending notes
are retained as evidence, not current release instructions.

| Item | Current decision |
| --- | --- |
| Norton constant load and relaxation | Analytical, increment refinement and restart checks passed; ordinary installed projects completed |
| Cylinder steady stress and transient history | Full-integration degree-six route passed; final-pair elastic-energy history change 0.199% against 0.5% gate |
| Energy and reaction units | Declared units propagated; preloaded elastic-energy origin and legacy checkpoint handling tested |
| Prescribed-temperature sphere | Published endpoints, radial/angular/temporal refinement and final-code confirmation passed |
| Solved steady heat to creep | Five analytical/recovery tests passed; standalone installed project completed |
| Solved transient heat to creep | Independent time integral and first-order refinement passed at 256 increments; restart/trial checks passed in installed environment |
| Packaging | Reviewed candidate passed 138 installed regressions; output-time correction passed 21 installed regressions and three field-output project reruns |

No P92 parameter identification, merge or release is part of these decisions.

![High-temperature acceptance comparisons](../assets/high_temperature_acceptance_051.png)

The figure is generated from retained JSON and installed-test XML by
`tools/plot_high_temperature_acceptance.py`. Cylinder differences use the
finest transient trajectory as reference, not commercial transient data;
sphere points use the published NAFEMS table. Thresholds are this project's
frozen numerical acceptance gates, not universal standard-mandated limits.

Initial source baseline: 408e24d0 plus local documentation and Norton
test/example changes. The initial installed measurements below predate the
quadrature correction described at the end. No P92 identification was run.

Built wheel SHA-256:
`922ce3564e7a57a478e91b15a104aecf9bf44003004c0cce8ca9f2aceacf83c8`.
Artifact: `agentfem-0.5.0-cp311-cp311-macosx_11_0_arm64.whl` (development
verification of 0.5.1 work, not a 0.5.1 release). Installed without dependencies
into an isolated venv sharing the existing fenicsx-env scientific dependencies.
This checks ordinary package installation, not clean dependency provisioning.
All reported successful processes exited with code 0.

## Executed checks

- New Norton constant-load test: 3 passed in 3.16 s against source, covering
  4/8/16 increments, exact stress/creep strain, restart and incompatible identity.
- Installed Norton and existing relaxation/cyclic reference modules: 6 passed
  in 13.43 s; PYTHONPATH unset and working directory outside the repository.
- Copied `examples/norton_constant_load` outside the repository and executed
  installed `agentfem run --name acceptance`: completed with exact creep
  strain 0.0002 and final time 2 s. Publication retains computed trust.
- Five installed cylinder runs passed the existing per-component L2,
  residual and integration-error gates. Raw assessments:
  `evidence/creep/2026-11-29-installed-cylinder-refinement.json`.

| Radial cells | Integration tolerance | Maximum stress component relative L2 |
| --- | --- | --- |
| 4 | 5e-4 | 2.6826643546e-4 |
| 8 | 5e-4 | 3.4065355490e-5 |
| 16 | 5e-4 | 4.2758886345e-6 |
| 16 | 2.5e-4 | 4.2758057624e-6 |
| 16 | 1.25e-4 | 4.2758379496e-6 |

Spatial refinement reduces steady stress error; temporal-tolerance refinement
leaves the final steady stress essentially unchanged. This is not a complete
transient-history convergence claim. Every run retains the 0.005 L2 gate.
The benchmark's large accumulated creep strain belongs to its historical
small-strain numerical idealization, not a large-deformation engineering model.

## Remaining product work

Follow-up in the same development batch: standalone relaxation and cylinder
projects both ran through the installed CLI and passed result-seal verification.
The cylinder project publishes benchmark assessment rather than visualization
fields. Installed thermal/reference coverage passed 10 tests in 165.24 s:
sequential workflow recovery, creep manufactured fields and rotating
creep/plasticity references. This does not certify every coupled thermal model.

A subsequent generic metadata fix propagates declared displacement/stress units
and dimensionless creep strain to primary and recovered fields. Its source
regression passed 22 tests in 9.03 s. The earlier wheel evidence above predates
this metadata-only change; candidate installation must be rechecked.

Rebuilt and reinstalled the metadata fix: wheel SHA-256
`60ee0ef29afae17d193c1cfda1c32a47aaeaf1b4366c8b81621a89a0794afea9`.
The installed regression passed 22 tests in 8.70 s with exit code 0.
JUnit records are retained as
`evidence/creep/2026-11-29-installed-regression.xml` and
`evidence/creep/2026-11-29-installed-thermal.xml` (the latter belongs to the
preceding wheel, before the metadata fix). Ruff, diff whitespace checks and
the documentation build also passed. No fresh full CI or release was run.

No Windows/Linux installation or commercial solver execution was performed
in this batch.

## Subsequent source verification: integration and units

Declared units now propagate to nodal reactions and energy histories as well
as fields. Generalized reaction is force dotted with target displacement,
conjugate to dimensionless amplitude: its unit is energy, not force. An actual
prescribed-displacement solve checks this identity. Undeclared dimensional
units remain unknown rather than being guessed.

The thermal sphere exposed a degree-two tensor-element integration defect:
the previous degree-two quadrature default underintegrates Q2 displacement.
For the same 8-by-4 sphere mesh, degree-two integration gave inner/outer wall
displacements -81.2665/5.00751 mm; degree-four gave27.6501/4.22843 mm.
At8-by-8, degree-four gave26.1964/4.20046 mm, within the frozen2% displacement
gate. Stress and further refinement checks are still pending. Raw diagnostic
records retain both failures and improvements under `evidence/creep/`.

The generic creep builder selects degree2p quadrature for degree-p
tensor-product displacement. An initial rejection of explicit reduced
integration was revised after the cylinder counterexample below: explicit
choices remain available with a stabilization warning. The existing cylinder
now declares its validated degree2 choice instead of relying on a default.
The revised gate passed32 tests in32.98 s. This is not an hourglass-stabilized
reduced-integration formulation.

The old installed cylinder results above used quadrature degree2. They must
not be presented as acceptance of the new default. A source regression of
28 tests passed27 and failed the cylinder's300-increment budget. Extending
the diagnostic budget to1000 completed393 increments but failed stress
accuracy severely (maximum component relative L2=137.18), despite a small
equilibrium residual. The failure is retained in
`2026-11-29-cylinder-full-integration-diagnostic.json`; numerical gates were
not relaxed. This is consistent with volumetric locking/pressure oscillation
in fully integrated displacement elements during almost incompressible flow,
not evidence that every reduced-integration model is safe.

Public background: [ANSYS continuum element guidance](https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/ans_elem/Hlp_E_continuumelems.html)
discusses both hourglass control and volumetric locking;
[Abaqus cylinder verification](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-cylinderunderpress.htm)
documents pressure oscillation in pure-displacement fully integrated elements.
These explain the distinction, not a substitute for the local evidence.
Transient histories and a final installed candidate rerun remain required.

## Transient comparison and preloaded energy origin

Original interpolation-based cylinder comparisons gave normalized energy
differences0.859%/0.511%; they mix integration and interpolation errors.
The next protocol uses49 shared logarithmic stations from0.001 to1000 hours,
ending actual solver increments at each station. Four integration tolerances
5e-4,2.5e-4,1.25e-4,6.25e-5 are compared. Before this run, freeze the gate:
the last two must agree within0.5% of the finest trajectory's peak for both
elastic energy and creep dissipation; every final stress gate still applies.
This tests temporal self-convergence, not an unpublished Abaqus time history.

An energy-ledger correction retains the initial elastic energy of a preloaded
creep step. Residual now equals initial elastic energy + incremental external
work - current elastic energy - accumulated dissipation/work. The datum is
saved in the existing energy frames and survives restart. A preloaded
fixed-strain relaxation checks the exact0.1 N mm initial energy, zero external
work, first-order residual convergence and checkpoint continuation.
The28-test Norton/sinh/relaxation/life-reference gate passed in9.60 s.

## Full-integration cylinder and transient closure

The common-station experiment above produced identical final two step
sequences and was not used to claim temporal convergence. The final protocol
uses four natural accepted-step histories, with integration tolerances
5e-4,1.25e-4,3.125e-5,7.8125e-6. It retains the0.5% final-pair history gate
and includes interpolation error rather than subtracting it.

Full integration with degree-six displacement resolves the pressure profile:
six/eight radial elements give maximum relative stress L2 errors0.09664% /
0.01793%. Degree-four/eight-cell results failed the existing0.5% gate and
remain recorded. This reuses existing elements, not a new cylinder solver.

The third temporal refinement initially stopped at the first increment:
the requested accuracy required an interval below the historical5e-4 hour
floor. Detailed progress, rather than the generic cutback exception, exposed
this cause. The refinement driver now uses5e-6 hours for all four runs;
the ordinary benchmark default remains5e-4 hours. This refines time
discretization without changing material parameters or relaxing accuracy.
The solver now distinguishes minimum interval from cutback-count exhaustion
and reports the actual rejection reason.

All four full-integration runs passed the stress and equilibrium gates,
using207/213/227/255 accepted increments. Elastic-energy differences from
the finest trajectory were1.3896% /0.6929% /0.1990%; the last pair passes.
The last-pair dissipation difference is2.173e-7 of its reference peak.
Record: `2026-11-29-cylinder-transient-full-integration.json`.
This is analytical steady verification plus transient self-convergence,
not an executed Abaqus transient cross-run.

## Generic robustness and compatibility

For homogeneous isothermal material updates, Newton now evaluates small
displacement increments relative to the accepted elastic strain. A constructed
large-accumulated-creep test failed on the old repeated-subtraction path and
passes on the incremental path;31 focused tests and71 broader regressions
passed. Temperature-dependent and coupled plastic paths retain their
existing lifecycle. Explicitly underintegrated tensor elements retain the
old path: their unstabilized null modes caused a300-step regression after
the algebraic change. This limitation is not hidden as a new stabilization.

A separate material-point check exposed poor local initialization for long
Norton intervals. Inverting an upper bound on the rate supplies a better
Newton bracket without changing the equation, tolerance or iteration cap.
Known backward-Euler roots across three time exponents and five durations,
scalar/batch parity, sinh and structural recovery passed42 tests.

The candidate wheel with the bracket change has SHA-256
`545a41cf1630427598f9ac9342fd184e4b8f4af2070471a47c95784fcbcd349a`.
Its installed degree-six cylinder project completed207 increments and
published two energy histories inN mm with time inh. Result-seal verification
passed (`50dc2c24f833d549e423afbd058ff2875b198c8eb0d3a0199b0ebc2a2d5383e4`).
This candidate predates the final minimum-interval diagnostics and reduced-rule
compatibility guard; final installed regression must cover those changes.

## Prescribed-temperature sphere

The five published endpoint observables and frozen spatial/time refinement
gates passed. Maximum reference error0.2793%, spatial change0.1553%, and
temporal change0.00584%. The precise protocol, retained failed coarse checks,
and transient-energy diagnostics are in
[the thermal protocol](thermal_creep_protocol_20261129.md).
Assessment: `2026-11-29-thermal-sphere-assessment.json`.
This verifies Arrhenius creep under prescribed temperature, not a solved
heat equation or P92 engineering lifetime.

## Solved heat-to-creep handoff

`tests/test_solved_heat_to_creep.py` separately verifies actual steady
conduction, with free interior temperature nodes, then transfers the field
through the existing stage interface. At400/450 K, a100 MPa held stress gives
exact strain `2e-4*exp((40000/R)*(1/400-1/T))`. Four/eight increments and
checkpoint continuation pass five checks. Thermal expansion is zero, so the
reference isolates Arrhenius acceleration rather than adding an unspecified
thermoelastic stress. `inherit_model_loads=True` explicitly keeps the traction
active during the stage; the public workflow documentation now points this out.

The ordinary `examples/thermal_creep_hold` project completed through the
installed CLI at450 K with axial creep strain0.000761033, and its result seal
verified. This is a steady-temperature one-way handoff, not time-varying heat
feedback. It complements, rather than replaces, the sphere benchmark.

## Final installed candidate

After preserving tiny positive creep increments in the inverse-rate bracket,
the final wheel (`95f90b1c2c0174967a95ebcfee701af500804e8f9f88381206490664e4853840`)
passed138 installed tests in294.92 seconds. All four ordinary projects
completed and passed result-seal verification. The final cylinder transient
rerun retained the0.199% history result. Exact artifact identities, source
hashes and seals are in `2026-11-29-reviewed-acceptance.json`.

## Reproduce the accepted checks

### Additional transient thermal acceptance

The solved insulated heating problem gives T=400+25t K exactly. Passing that
computed history into the existing Arrhenius creep Step gives first-order
convergence to independent scalar quadrature: relative strain errors at
32/64/128/256 increments are 2.0472%/1.0207%/0.5097%/0.2547%.
The 128-step failure is retained; the 0.5% gate was not changed. Six installed
checks cover this ramp, continuation and prescribed-trial rollback, with no
further runtime-code modification. Record:
`2026-11-29-installed-transient-heat.xml` (6 passed, 27.33 s).
See [the protocol](transient_heat_creep_protocol_20261129.md) for fixed inputs,
reference integration and the bounded one-way thermal scope.

### Output and final sphere closure

Real XDMF reading exposed a final-frame time of zero despite an accepted
physical time of 2 s. The creep Step now passes its accepted time into the
existing output lifecycle. XML and VTK checks verify time, a single grid,
node-associated displacement, cell-associated stress/creep and unchanged
data after displacement warping. No new output format was introduced.

The follow-up wheel passed 21 installed tests. Constant load, relaxation and
heated hold projects completed, were read through VTK at time 2 s, and passed
result-seal verification. The relaxation example now initializes its exact
elastic preload, making the step's initial energy explicit. A trial supplying
`time_unit` as a Step option was rejected correctly; examples use the existing
model unit system instead. Records remain in the numbered output directories.
See `2026-11-29-output-time-acceptance.json` for this wheel and its evidence;
the earlier 138-test record belongs to the preceding wheel.

Additional sphere angular refinement from 16 to 24 cells changed the five
observables by at most 0.2054%, against the unchanged 1% gate. Final-code
confirmation changed them by at most 1.35e-11 relatively. All endpoint
reference errors in these extra checks remain below 0.308%, against 2%.
The final assessment retains four JSON/NPZ input identities in
`2026-11-29-thermal-sphere-final-assessment.json`.
The initial fine-mesh report did not serialize its time tolerance. Rather
than assuming the current default, the stricter protocol checker uses the
completed final-code repeat, which records that setting. The original fine
run and earlier five-input comparison remain unchanged. The checker rejects
missing settings, repeated runs presented as refinement, incomplete histories
and non-finite values before applying error tolerances.

### Commands

With the candidate installed, copy any of
`examples/norton_constant_load`, `examples/norton_relaxation`,
`examples/nafems_creep_cylinder`, or `examples/thermal_creep_hold` and run
`agentfem run --name acceptance` in that directory. Use the emitted result path
with `agentfem verify`; reference assertions run before publication.

From a source checkout, the cylinder transient driver is:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  tools/compare_creep_cylinder_histories.py --report cylinder-history.json
```

The thermal sphere driver takes explicit mesh and integration settings:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  tools/thermal_creep_sphere_check.py --radial-cells 16 --angular-cells 16 \
  --quadrature-degree 4 --creep-tolerance 1e-5 --report sphere.json
```

Use the12-by16 run for radial refinement and a16-by16 run with5e-6 tolerance
for temporal refinement. `tools/assess_thermal_creep_sphere.py` consumes
`--coarse`, `--fine`, `--tight` and `--report`; it checks the fixed gates and
records hashes of each raw JSON/NPZ pair. Diagnostic drivers remain in the
repository; installed projects need neither source access nor an AI service.
