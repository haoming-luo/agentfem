# Bounded accepted-energy batching screen

The retained 512-cell post-reuse profile attributes 0.166 s of 4.328 s to
elastic energy recovery, including 73,728 scalar thermal-strain calls. This
is attribution, not a new speed claim. Test a small vectorized path for the
exact built-in homogeneous `IsotropicCreepMaterial` / `IsotropicPowerLawCreepMaterial` and constant isotropic
elastic/thermoelastic properties. Regional maps, temperature-dependent
properties, joint plasticity and custom subclasses retain scalar dispatch.

Do not change integration, quadrature, thermal-strain convention, energy
definitions, state or checkpoint schema. Evaluate current total/creep/plastic
strain and current point temperatures each time. Avoid caching accepted values.
Preserve the scalar material's missing-temperature rejection.

Before promotion compare the scalar equation and independent direct energy
integration, including nonuniform temperatures, pure elastic properties,
zero/positive expansion, heating/cooling and strains, repeated state changes, and excluded
custom/temperature-dependent/regional paths. Require matching whole accepted
field and energy paths. Run a quiet alternating 64-cell and 512-cell whole-solve
screen after existing regression finishes. A median reduction below 3% on
both fixtures is insufficient: retain the experiment rather than its code.

The first timing screen did not exercise the proposed dispatch: the public
Arrhenius factory returns the backward-compatible power-law subclass, not the
base class originally checked by exact type. Its approximately zero timing
change is not evidence against batching. Keep that invalid screen separate;
the corrected gate explicitly admits both built-in types and adds a test
which forbids scalar thermal-strain calls for the actual public factory.
Custom subclasses still retain scalar dispatch. The corrected screen keeps
the same workload, order, budget and admission threshold.

## Decision: not promoted

The active screen gives 3.24% median reduction at 64 cells and 1.93% at 512
cells. A single independent 64-cell confirmation gives 2.68%, below the
predeclared 3% admission target. Keep the existing scalar material dispatch;
the small observed benefit does not justify another production fast path in
this sprint. Fifteen isolated scalar/dispatch checks pass. Whole-path promotion
checks are not pursued after this performance decision. The research test is
for the isolated prototype only, not an assertion about the unchanged core.

Raw screening and confirmation observations retain kernel hashes, warm-up,
construction time, accepted-window counts and environment. The invalid
pre-dispatch screen is retained separately rather than counted as a replicate.

The exact research diff is retained as
`evidence/creep/2026-11-30-energy-batch-prototype.patch`, against `8383f430`.
Use an isolated copy of that baseline for reproduction; do not apply it to
production. The adjacent timing JSON identifies each tested kernel, and
`tools/test_creep_energy_batch_screen.py` checks the proposed dispatch.
