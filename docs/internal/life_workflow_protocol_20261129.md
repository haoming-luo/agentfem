# Fatigue and creep-fatigue workflow verification

Frozen before execution on 2026-11-29. Reuse the existing rainflow, Basquin,
Miner, rupture-history and interaction-diagram consumers. No P92 calibration,
new solver, implicit mean-stress correction or embedded design-code default.

## Published counting and cumulative damage

Source LIFE-02: [COMSOL 6.4 cycle-counting benchmark](https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cycle_counting_benchmark/cycle_counting_benchmark.html).
Use its nine load ordinates at 10 MPa/unit and compare the seven counted
amplitude/mean/count triples exactly, independent of their returned order.
Table 2's last amplitude is printed as 1; Table 3 gives 20 MPa, consistent
with the -10 to 30 MPa closed excursion. Retain this source discrepancy;
use the Table 3 value rather than silently accepting the inconsistent entry.

Source audit correction after the first run: Table 1 ends at +2, whereas the
page's executable Modeling Instructions / Interpolation 1 ends at -2. Use
the latter, which closes the loading block and reproduces the published
count table. Preserve the initial failed comparison; do not change the
rainflow algorithm or silently close arbitrary user histories.

Reproduce the specified 7 amplitude by 5 mean bins, their exact centers,
100000 block multiplier and N>=1e8 cutoff. The source's relation uses cycles
N, whereas BasquinCurve uses reversals 2N: convert the coefficient explicitly.
Evaluate the declared R-dependent curve separately for each bin using the
existing Basquin implementation. Binning is a benchmark operation, not a new
default applied to users' histories. Gates: damage agrees with independent
direct inversion to relative 1e-12 and with the published usage 0.182 within
1% (source total and tabulated coordinates are rounded). Check each rounded
finite Table 3 life within 2%; do not compare unbinned damage to a binned target.

## Creep-fatigue diagram and source history

Source LIFE-03: Dewa et al., *Metals* 8(2), 103 (2018),
[doi:10.3390/met8020103](https://doi.org/10.3390/met8020103), section 4.2.
The historical research diagram has vertices (Dc,Df)=(0,1),(0.1,0.1),(1,0).
It is an explicitly selected numerical fixture, not current ASME acceptance
or a generally applicable material card. For each segment use the independent
equations Df=1-9Dc and Df=(1-Dc)/9. Check endpoints, the knee, both branches,
points immediately inside/outside, and out-of-domain creep damage; numerical
values must agree to absolute 1e-12. Preserve the source in published results.

Compose an independently integrable relaxing stress history and fatigue
assessment with this diagram. For sigma=100-20t MPa, t=0..3 s and
tR=1e9/sigma^3 s, use the exact fourth-power antiderivative for creep damage.
Refine the existing quadrature 1/2/4/8 subdivisions: error ratios must be
4 within 1e-8 relative, final damage relative error below 0.1%, and the
combined margin must converge to its independently evaluated branch value.
Check archive/reload of input histories, stress-unit conversion with matching
rupture coefficients, and source sample gaps. These are synthetic numerical
checks of the workflow, not an experimental lifetime prediction.

Refinement extension after the first run: eight subdivisions gave 0.1462%
error, above the frozen 0.1% gate. Add sixteen subdivisions without changing
the gate, source history, integration rule or normalization.

## Invalid input gates

A user-supplied fatigue curve returning zero, negative, NaN or negative
infinite life must raise an addressable ValueError. Positive infinite life
remains the explicit endurance case. An unrepresentable accumulated damage
must not become a plausible accepted result. Preserve numerical failures and
their subsequent corrections separately from scientific comparison records.

## Executed acceptance

Source base: `9e0863e5`; changes are the new reference tests and the four-line
Miner input/overflow guard. No counting algorithm, material parameters or
damage law changed. The candidate retains package version 0.5.0 for local
testing; this is 0.5.1 development, not a release.

| Check | Result | Frozen gate |
| --- | --- | --- |
| Seven published rainflow triples | Exact match to executable source history | Exact |
| Binned usage, 100000 blocks | 0.182393897918655 | Published 0.182 within 1%; direct equation within relative 1e-12 |
| Rounded finite bin lives | All five pass | 2% |
| Historical interaction branches and boundaries | All pass | Absolute 1e-12, correct inside/outside decisions |
| Relaxation creep fraction | Exact reference 0.001218 | Final relative error <0.1% |
| Quadrature errors, 1/2/4/8/16 subdivisions | 9.3596%, 2.3399%, 0.5850%, 0.1462%, 0.03656% | Error ratio 4; final gate unchanged |
| Combined damage margin | Converges to 0.984038 | Independent bilinear expression |
| Archive/reload and MPa/Pa conversion | Pass | Same input history and result |
| Invalid user curve and overflow | Reject with ValueError | Never silently accept negative/undefined damage |

Source tests: 225 passed. A separately built wheel, installed in an isolated
venv sharing the scientific dependencies, also passed 225 copied tests from
outside the repository. Import location was the venv's site-packages, not
the source checkout. Pure-Python wheel SHA-256:
`7ff09b8a64d9dabc00934c5028bf7e5cb1a1d0afa5e542f10baad5eacb58a727`.
Native solver binaries are not exercised by this postprocessing-only batch.

Evidence under `evidence/creep/`:

- `2026-11-29-life-initial-failures.xml`: first run, eight failures;
  one source transcription inconsistency, two insufficient quadrature
  refinement checks, and five invalid-life/overflow checks.
- `2026-11-29-life-targeted.xml`: 225 source tests passed.
- `2026-11-29-life-installed-fixture-failure.xml`: 224 passed; one copied
  documentation-example test lacked its Markdown fixture. No package defect.
- `2026-11-29-life-installed-final.xml`: all 225 installed checks passed
  after including that fixture, without modifying the wheel.

Reproduce from a checkout with the scientific environment:

```bash
python -m pytest -q tests/test_life_workflow_external_references.py tests/test_fatigue_fracture.py tests/test_assessments.py tests/test_creep_damage_history.py tests/test_rainflow_references.py tests/test_strain_life.py tests/test_life_observations.py
```

This closes the numerical fatigue/interaction workflow gate. The remaining
engineering gate is a selected material's matched-condition rupture and
fatigue curves with their applicability and uncertainty, not another round
of P92 parameter tuning. No commercial solver was executed in this batch.
