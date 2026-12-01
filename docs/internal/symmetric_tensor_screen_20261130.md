# Fixed-size tensor validation: performance admission protocol

One instrumented 64-Hex8, eight-increment joint Norton/J2 run recorded
36.04 s in solve and 1,017,092 calls to `_symmetric_tensor`, with 17.39 s
cumulative time there. `numpy.allclose` inside that helper accounted for
14.51 s. These are profiling observations during another regression run,
not isolated wall-clock speed claims. Energy recording is no longer the
dominant cost in this fixture.

The helper already requires a finite, real-converted 3x3 array and uses
absolute symmetry tolerance 1e-12, relative tolerance zero. After the existing
shape and finite checks, only three off-diagonal pairs need comparison.
Replace the general allclose dispatch with those three comparisons, preserve
the same tolerance boundary and independent returned copy. No unchecked
material path, caching of accepted data or constitutive change is introduced.

Before admission require:

- Agreement with the old allclose decision for random scales from 1e-300
  to 1e300, tolerance-adjacent cases, nonsymmetric input, invalid shape and
  NaN/infinity in every tensor position.
- Same copy semantics for readonly, transposed and sliced arrays.
- Identical stress, strain, tangent and accepted energy records on matched
  loading/restart paths; existing material and structural reference tests.
- An uninstrumented baseline/candidate comparison, separate from profiling.
  Concurrent full-regression timings cannot establish a speedup.

The full local suite started against ecd71270's predecessor state and already
imported the old helper. Its result must not be advertised as testing this
later optimization; the optimization requires its own affected acceptance.

## Uninstrumented confirmation

Four separate processes ran in baseline/candidate/candidate/baseline order.
Each warmed one complete solve and measured three fresh 64-Hex8, eight-increment
joint Norton/J2 solves. BLAS/OpenMP were limited to one thread per process;
no other regression workload ran during the measurements. Installation/import
startup and warm-up are excluded from the solve timing.

Baseline observations: 18.6844, 18.6744, 18.6484, 19.1559, 19.0066,
19.3179 s. Candidate observations: 11.3180, 11.3051, 11.2910, 11.3922,
11.3676, 11.4326 s. Median solve time changed from 18.8455 to 11.3428 s,
a 39.81% reduction in this fixture. All twelve state fingerprints and all
twelve accepted-energy fingerprints match exactly. Raw timing values and
wheel identities are in `evidence/creep/2026-11-30-tensor-timing.json`.

Reproduce with `tools/benchmark_creep_tensor_validation.py --role NAME
--output FILE.json` under each isolated installation, keeping the same checkout
fixture and thread limits. Run the four processes sequentially in the recorded
order. The script intentionally reuses the test fixture rather than maintaining
a second scientific model or installing development sources over the candidate.

The 122-test source gate and 163-test installed gate pass, including tolerance
boundaries, tensor copies, constitutive references and structural history.
This admits the fixed-size check as an equivalent-execution optimization.
It does not establish a composite-damage full-run speedup, a Windows timing,
or a material integration algorithm change.
