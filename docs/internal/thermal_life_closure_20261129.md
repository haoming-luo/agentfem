# Thermal-to-life workflow closure

Date: 2026-11-29. Source base: `962b9aa2`. This batch adds verification and
clarifies documentation; it does not change a numerical kernel or calibrate P92.
The frozen gates are in the [0.5.1 plan](../release_051_verification_plan.md).

## Independent reference and measured errors

Reuse the solved 400-to-450 K uniform heating fixture and its restrained
uniaxial Arrhenius creep model. Independently integrate
`sigma_dot = -E * (alpha*25 + A(T)*(sigma/100)^3)` using DOP853 at relative
tolerance 1e-11. The actual finite-element solver remains the ordinary
heat Step followed by the creep Step. No custom structural solver is added.

On the common accepted interval [0.25, 2] s, evaluate the monotone stress
excursion as one residual half-cycle with synthetic Basquin coefficients
1000 MPa and -0.5, without mean-stress correction. Independently,
`Df = (abs(sigma(2)-sigma(.25))/2000)^2`.
Integrate `Dc = integral(abs(sigma(t))^3/1e9 dt)` with adaptive quadrature;
the explicitly selected synthetic rupture relation uses stress magnitude
even though the signed history is compressive. This is not a compressive
rupture calibration. Use the existing linear interaction margin `1-Df-Dc`.

Independent references: Df=0.001125036564747031,
Dc=0.00034919443797186455. No full service-life estimate is inferred from
this one transient.

| Increments | Fatigue relative error | Creep relative error |
| --- | ---: | ---: |
| 32 | 2.16523% | 2.09754% |
| 64 | 1.09529% | 1.04539% |
| 128 | 0.55089% | 0.52181% |

Both errors decrease and pass the frozen final 1% gates. The combined margin
passes its absolute 1e-4 gate. All three histories survive NPZ publication
and rereading with exactly the same assessment and material-point metadata.
The existing loaded-heating restart fixture additionally checks creep and
fatigue damage with relative 1e-10/absolute 1e-12 agreement, retaining point
identity and physical units.

## Failures retained

The first execution rejected the test's literal `MPa` label because the
model explicitly declares `tonne/(mm*s^2)`. The fixture now asserts the
model's unit contract and passes that label, with unchanged numerical
coefficients (the two units are physically identical). No unit guard was
removed, no conversion inferred and no tolerance relaxed.

## Existing two-way scope

36 related thermoelastic tests pass: analytical free expansion and coupled
uniform heating, heat/work balance, rejected-window rollback, joint restart,
public Step options and physical-stress output. This is bounded linear
two-way thermoelasticity, not creep/plastic dissipation-driven heating.

Evidence files under `evidence/creep/`:

- `2026-11-29-thermal-life-unit-fixture-failure.xml`: initial two test failures.
- `2026-11-29-thermal-life-source.xml`: corrected targeted checks, 2 passed.
- `2026-11-29-two-way-thermal-source.xml`: 36 existing checks passed.
- `2026-11-29-thermal-life-installed.xml`: all 41 selected tests passed in
  51.38 s from outside the repository, against the already installed candidate.
  Includes all five transient heat-to-creep tests and the 36 thermoelastic
  checks. Wheel SHA-256:
  `7ff09b8a64d9dabc00934c5028bf7e5cb1a1d0afa5e542f10baad5eacb58a727`.
  No wheel rebuild was needed: this batch changes tests/docs only. Numerical
  imports resolved to the isolated environment's site-packages.

Reproduction (scientific environment, copied tests also work outside checkout):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_transient_heat_to_creep.py tests/test_thermoelastic_procedure.py tests/test_coupled_step_provider.py tests/test_thermoelastic_semantics.py
```

Ruff and whitespace checks passed. MkDocs built to a temporary directory;
the unrelated local site output was not modified.

## Remaining work

- Numerical one-way thermal-creep-to-life closure is supported on these
  declared fixtures, not arbitrary nonuniform component histories.
- Spatially nonuniform thermal-stress/life refinement needs its own pointwise
  reference and resolution study; increasing quadrature alone does not fix
  under-sampled source histories.
- Two-way creep/plastic heat generation needs an explicit dissipation-to-heat
  model and independent energy/temporal verification before admission.
- Material engineering life needs matched-condition data and uncertainty,
  separate from the now verified counting/integration/interaction machinery.
- No PR or release is opened by this batch.
