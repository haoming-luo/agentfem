# Co-located material histories

Local creep/fatigue assessment needs stress, strain and temperature at the
**same material point**. Separate maxima can come from different cells, and
cell-averaged visualization fields are not raw integration-point histories.

## Ordinary use

```python
step = model.step(
    target=u, duration=duration, temperature=temperature_path,
    material_points=(results.material_point("hot_spot", cell=12, point=0),),
)
result = step.solve_result()
stress = result.histories["hot_spot.S"]       # (accepted times, 3, 3)
strain = result.histories["hot_spot.E"]       # total infinitesimal tensor strain
temperature = result.histories["hot_spot.TEMP"]
```

The model still owns geometry, material and loading. The ordinary Procedure
owns evaluation and acceptance; the case does not implement a sampling loop.
The thermal cyclic-creep example demonstrates this option with a solved
temperature history and coupled creep/plastic state.

`cell` is the original input-cell ID, not the node ID or the current partition's
local cell index. `point` is the zero-based index in the actual reference
quadrature rule. Use the existing raw integration-point archive to inspect
`cell_keys` and quadrature coordinates.

For a location in the undeformed mesh, request an **actual** integration
point: `results.material_point("hot_spot", at=(1., .2, .2), tolerance=.05, region="steel")`.
Use mesh units. Omit `region` for a homogeneous material. On a partitioned
material specify its name. Inspect `result.metadata["material_point_history"]["points"]`
for the requested and selected positions, distance, cell and point. The serial
recorder rejects ties, out-of-tolerance sites and changed restart identities.
It never interpolates damage across an interface. For continuous fields use
`results.probe` instead.

## Scope and scientific identity

The initial consumer is serial Cartesian 3D small-strain creep: homogeneous
power-law or joint creep/plastic material, and existing regional pure-creep
materials. Supplied scalar, FE or accepted-history temperature is sampled at
the same constitutive point. Joint regional plasticity, arbitrary user-material
Steps outside the bounded consumers below, axisymmetric point histories
and MPI recording remain unadmitted.

Each accepted endpoint records `S`, `E`, `CE`, `CEEQ`, and supplied `TEMP`.
Joint plasticity also records `PE`, `PEEQ`, and `ALPHA` where present. Tensor
shear is not engineering shear. Stress is Cauchy; temperature is kelvin. Stress
and time units come from the model; absent unit declarations stay unknown.
For creep or generalized-Maxwell Steps, a temperature history declared with
`coordinate_unit="s"` requires a Model unit system whose time unit is seconds
(for example `units.si()`). This is not a separate `model.step(time_unit=...)`
option for these providers. A declared clock mismatch is rejected before
loading; legacy histories without a coordinate unit follow the model convention.
Temperature histories must identify kelvin (`unit="K"`) and physical time
(`coordinate_name="time"`); Celsius values are not silently relabelled as kelvin.
`heat_step.capture_history(...)` inherits the heat Model's time unit, so ordinary
sequential transfer needs no duplicate clock declaration. Direct low-level
transient Steps may supply `coordinate_unit` when no Model owns the clock.
`result.metadata["material_point_history"]` retains reference position,
original cell, quadrature index/rule, mesh identity, channel conventions and
the material/loading/thermal-path identity. No projected or smoothed values
enter these histories.

The first sample is the first accepted increment. The initial displacement
need not be an equilibrated preload, so no fictitious time-zero stress is
inserted. Restrict assessments to recorded time coverage; resolve holds and
reversals with adequate physical increments. The history itself does not
certify time discretization or supply an empirical rupture law.

### Use the tensor history directly in a creep assessment

The existing time-fraction consumer can select a component without copying
arrays into project-defined histories:

```python
assessment = assessments.creep_damage_from_result(
    result,
    stress_history="hot_spot.S", temperature_history="hot_spot.TEMP",
    stress_component=(0, 0),  # zero-based, signed Cauchy 11 component
    dwells=(assessments.DwellInterval(hold_start, hold_end),),
    rupture_time=reviewed_curve, rupture_source="reviewed material curve",
    stress_unit=result.histories["hot_spot.S"].unit,
    time_unit=result.histories["hot_spot.S"].abscissa_unit,
    stress_measure="signed Cauchy 11",
)
```

Choose units and stress measure that match the model and supplied rupture
relation; the selected history carries the Model's derived unit label (for
example `tonne/(mm*s^2)` for `units.n_mm_mpa()`), not a rewritten alias. No
absolute value, equivalent-stress criterion or nominal/true stress
conversion is implicit. `hold_start` and `hold_end` must lie inside recorded
coverage. `reviewed_curve` is a caller-supplied rupture relation, not a built-in
P92 default.

For a reviewed `TabulatedRuptureCurve` in MPa and hours, explicitly convert
the table rather than editing the simulation histories:

```python
reviewed_curve = literature_curve.in_units(
    stress_unit=result.histories["hot_spot.S"].unit,
    time_unit=result.histories["hot_spot.S"].abscissa_unit,
)
```

This returns a new table with conversion factors in its evidence; the source,
material condition, failure definition and stress measure are unchanged.
Supported stress labels are `Pa`, `kPa`, `MPa`, `GPa`, `kg/(m*s^2)` and
`tonne/(mm*s^2)`; supported time labels are `s`, `min` and `h`.
Temperature remains kelvin. Unsupported units require a separately reviewed
table; there is no implicit solver or history conversion.

When the result identifies recorded material-point channels, both inputs must
belong to the same point, share the accepted clock, and match the recorded
shapes and units. The assessment retains the selected component, reference
point, mesh, quadrature rule, channel measures and scientific identity. A
temperature history from a different recorded point is rejected before the
rupture callback runs. Ordinary caller-supplied scalar histories still work;
their physical co-location remains the caller's responsibility. This checks
declared result identity, not an independent authentication of edited arrays.

## Pause, recovery and storage

### Small-strain user materials

With a physical `duration`, this Step also accepts `temperature=300.0` (kelvin)
or a scalar `histories.temperature(...)` recorded against physical time. The
frozen input is passed to the local material as endpoint temperature and the
increment from the accepted start. Temperature knots are visited exactly.
For transfer between projects, declare the history's time unit explicitly,
for example `histories.temperature(300.0, coordinate_unit="s")` alongside
the Step's `time_unit="s"`. Both user-material consumers reject a declared
mismatch; no h/s conversion is implicit. Existing histories without a
coordinate unit retain their model-unit convention.
The material owns thermal strain and must declare a stress-free initial state
at the initial temperature. This is prescribed thermal input, not a heat solve.

Selected material points then include `TEMP` in kelvin, co-located with `S`,
total `E` and named state. The final mesh output includes cell `TEMP` on the
same grid as displacement and stress. Restart requires the same frozen thermal
path; it does not invoke a fictitious material update to rebuild temperature.

The physical-time small-strain UserMaterial Step accepts the same
`material_points=` requests in its existing serial homogeneous 3D scope.
It records raw Cauchy `S`, total infinitesimal `E`, and named material state
at each accepted physical time. Tensor shear is retained; no thermal or
inelastic strain partition is invented. This option requires `duration` and
does not change the legacy rate-independent checkpoint route.

Selection, units, material and loading identity are frozen together. The v2
checkpoint includes the complete selected history and integrity digest;
missing history cannot be reconstructed from final fields. Failure during
frame preparation or state commit restores the previous accepted displacement,
constitutive response and history. `examples/small_strain_relaxation` offers
`--material-point` for ordinary run/restart use.

### Finite-strain user materials

The same `material_points=` option also works with the experimental ordinary
finite-strain UserMaterial Step, in serial 3D, plane strain and its declared
plane-stress reduction. It records `S` (Cauchy), `P` (first Piola), effective
three-dimensional `F`, `E_GL = (F.T @ F - I)/2`, named constitutive state and
supplied uniform `TEMP`. Plane-stress `F33` is the accepted thickness stretch.
All tensor channels are full 3×3 arrays; state shapes and units follow their
schema. Stress units follow the Model; undeclared units remain unknown.

`E_GL` is total Green–Lagrange strain, including any thermal or inelastic
deformation. It is not the infinitesimal `E` of the creep consumer and cannot
be substituted directly into a mechanical strain-life curve. No strain
partition or material-specific life model is inferred. State output aliases
must not collide with the recorded kinematic or thermal channels.

This consumer retains the Step's serial same-layout checkpoint format. A
checkpoint without the same selection cannot seed its missing history. Frames
are prepared before state commit and published only after acceptance; failed
commit, corrupt restore and rejected trials leave the accepted history intact.
Only selected points require derived strain arrays; tangent matrices and full
field histories are not stored. See the `--material-point` option in
[`examples/history_material`](https://github.com/haoming-luo/agentfem/tree/main/examples/history_material).

### Shared continuation behavior

Creep and Maxwell checkpoints retain an explicitly declared Model time unit,
even without point recording. Resume with the same unit; no automatic seconds/
hours conversion is performed. An older checkpoint without that declaration
does not establish a known clock: continue it with the original software or a
reviewed migration, rather than removing units to bypass compatibility checks.

`step.material_point_histories` returns ordinary `HistoryResult` copies even
while paused. A creep v1 serial or v2 portable-format Step checkpoint includes the
entire selected history, identity and integrity digest. In this consumer, v2
does **not** imply MPI admission. Changing or removing the selection on restart
is rejected; missing, corrupted or misaligned history rolls back the entire
restore, including displacement, constitutive state and thermal time.
After construction, changing the recording selection, units or scientific
loading/material/temperature identity is also refused before advance or save;
past values cannot be relabeled under a new contract.

Sampling is every accepted increment, independent of XDMF frames. Memory and
archive size scale with selected points and accepted increments, not with all
mesh points. Select a small scientifically motivated set; this is not a
full-field time archive. Existing result-manifest/NPZ history storage retains
the tensor arrays and their common time grid without a new result file format.

## Acceptance

`tests/test_transient_heat_to_creep.py` checks solved heating, accepted stress/
temperature histories, independent time-fraction integration and complete
history recovery. `tests/test_creep_fatigue_references.py` uses raw accepted
point E11 in an isothermal perfect-plastic cycle, compares its loop and
strain-life result with analytical answers, and round-trips the history
through the existing NPZ archive. Neither test supplies a calibrated life law.

`tests/test_material_point_histories.py` covers nonuniform physical-time
temperature, two distinct material locations, regional pure creep, homogeneous
joint plasticity, tensor association, pause/resume, old serial thermal-checkpoint
compatibility, corruption rollback, failed-trial exclusion and existing NPZ
result round-trip. These are integration checks, not real-material validation.
`tests/test_finite_material_point_histories.py` covers the finite-strain
consumer, stress/strain measures, both example laws, thermal input, plane
stress, original-cell identity, atomic continuation and sparse field output.
