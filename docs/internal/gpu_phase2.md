# FP64 execution · second-stage qualification

[Opt-in execution](gpu_execution.md) retains the ordinary CPU installation.
The model describes geometry, laws, loads and observations once. Start with
a CPU control. Request a device explicitly after checking its numerical
probes and the model's capabilities.

## What belongs where

| Responsibility | Extension point | Acceptance |
| --- | --- | --- |
| Point response | [Material plan](resident_materials.md) | Stress, history, exceptional-point mask and directional tangent from one trial. Compare with independent loading paths and finite differences. |
| Element | Element contractions (`_resident_elements.py`) | Verify positive reference and deformed geometry, rotations, virtual work, mass and shared-node reductions. |
| Interaction | [Search and sliding](resident_contact.md) | Keep an exhaustive projection control. Check the opposing resultant, moment, work and opening. |
| Time stepping | State transaction (`_resident_state.py`) | Publish a whole window or restore the previous accepted state, including a failed callback. Replay cache entries never own accepted history. |
| Implicit solve | [Material transfer](material_execution.md) and sparse direct solver (`_cudss.py`) | Preserve constraints and residuals. Reuse symbolic structure across compatible increments. Refactor changed numerical values. |
| Research | [Neural energy](device_energy.md) and [matrix-free elasticity](matrix_free_elasticity.md) | Compare energies and gradients independently of the training objective. Keep optional research controls separate from standard Step selection. |

A new material changes the point response and its registration, with no
changes to the time integrator. All regions must agree on the strain
measure. A new surface law contributes forces through the same nodal sum.
Adding an execution provider must leave CPU-only discovery functional.

## A complete control

Use a clean directory and an installed wheel. Set `V` to the absolute
path to the matching checkout's `validation/portability` directory.
Select `DEVICE=cpu` first. On an NVIDIA test host repeat in a different
directory with `DEVICE=cuda`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 AGENTFEM_TELEMETRY=off
agentfem doctor --gpu --json
python "$V/verify_resident_finite.py" --device "$DEVICE" --windows 96 --output finite.json
python "$V/verify_resident_wave.py" --device "$DEVICE" --output wave.json
python "$V/verify_material_throughput.py" --device "$DEVICE" --points 96 2048 32769 131073 262144 --repeats 7 --output material.json
python "$V/verify_gpu.py" --device "$DEVICE" --cells 16 --points 65537 --repeats 3 --output implicit.json
```

The prescribed two-region control cycles and reverses sliding while a fiber
family fails. It checks analytical friction work, rejects an invalid final
increment and compares the retry with an uninterrupted trajectory. Capture
uses at most two graph slots per solid. After restart the first two windows
populate both banks. The following windows split into one increment and
the remaining increments. Require two captures, exact field recovery and
one motion table allocation throughout this split run. Memory accounting
samples active allocations at each window boundary. Temporary workspace,
allocator reserves and the process peak are separate quantities.

The free impact control advances 192 increments with matrix damage and
regularized friction. It saves a checkpoint at increment 105, inside a
16-step search interval. Restart must reproduce every reported array
exactly on the same backend. Switching the adaptive interval invalidates
that checkpoint. Changing the output cadence does not change when a search
becomes eligible for refresh.

## Interpreting the results

- The wave control separates ordinary CPU, resident CPU, eager CUDA and
  graph replay. All timings include constructing the model and writing
  three frames. Compare `first_ms` with warm `median_ms`. A speedup over the
  ordinary solver includes work eliminated by the resident formulation on
  both devices. `advice` and `eager_advice` compare against resident CPU.
  `faster_than_ordinary` checks the full range against the ordinary solver.
- Material evidence separates the arithmetic kernel, the return of compact
  tangent factors and full host output. Large reductions in kernel time
  need not reduce the elapsed time of a nonlinear solve.
- Keep the local damage laws within their documented constitutive domain.
  They do not predict mesh-independent crack growth. Sliding uses a
  regularized velocity law without a static-stick branch. The host
  constructs the candidate list at accepted stations.
- The research controls expose a differentiable linear equilibrium problem
  and pointwise energy networks. MPI partitions and physical GPU count
  are separate measurements.

## Measured controls · 26 December 2026

One NVIDIA Tesla T4 ran the installed Linux x86-64 wheel from `4188c274`.
See `evidence/performance/2026-12-26-phase2-t4.json` for the exact source
and driver hashes, warm-up, raw samples and numerical comparisons. The host
used one CPU thread. Times are medians in ms after warm-up (three samples
per mode, seven for the 262,144-point tests). Ratios compare the two modes
in each row on the same host.

| Workload | Comparison | First | Second | Ratio |
| --- | --- | ---: | ---: | ---: |
| Hex8 wave, 8,192 cells, 128 increments | Ordinary CPU to CUDA Graph | 7,978.52 | 997.08 | 8.00× |
| Same wave and three saved frames | Resident CPU to CUDA Graph | 3,484.89 | 997.08 | 3.50× |
| Hex8 wave, 128 cells | Resident CPU to CUDA Graph | 150.19 | 166.32 | 0.90× |
| Linear solid, 14,739 DOFs | CPU direct to cuDSS | 7,431.98 | 2,113.88 | 3.52× |
| 24 sparse corrections with new values | Fresh to reused cuDSS symbolic plan | 548.62 | 63.78 | 8.60× |
| Small-strain neural energy, 32,768 points | CPU to CUDA, stress and tangent | 287.21 | 49.74 | 5.77× |
| J2, linear hardening, 262,144 points | CPU to CUDA, compact outputs to host | 142.14 | 100.34 | 1.42× |
| J2, tabulated hardening, 262,144 points | CPU to CUDA, compact outputs to host | 165.25 | 114.16 | 1.45× |
| Small nonlinear J2 cycle, eight increments | CPU to CUDA material and solver | 131.49 | 289.15 | 0.45× |

The linear displacement error was below 1.0e-17. The 24 corrections reused
one symbolic analysis and still performed 24 factorizations. The sparse
comparison excludes FEM assembly. The neural timing uses the synthetic
log-cosh material, separate from the finite-strain training experiment.
J2 did not meet the 5× host-to-host target. Its device-only times
(5.27 and 6.04 ms) omit both staging and return. Use the smaller wave
workload to test that device selection can decline acceleration.

Two captures served 96 fixed-plan windows, with 94 cache hits and 762
replays. The active allocation sampled at window boundaries was constant
after four windows. A separate free impact rebuilt contact twice and
restarted at increment 105 of 192. Same-device restart and retry were
exact. Peak damage agreed across modes, while absolute differences in
displacement and friction work were below 2e-18 and 5e-22 respectively.

### CPU follow-up

The CPU receipt `evidence/performance/2026-12-26-phase2-cpu.json` covers
`55362b15`. Interleaved M5 single-thread wheel runs against `e127b0c4`
gave 1,427.05 and 1,092.09 ms for the 8,192-cell resident wave. All three
saved frames agreed exactly across runs. Linux arm64 in a local container
reproduced the Mac elastic, J2 and contact controls. A two-rank MPI test
also injected a worker failure and returned the error without hanging.

After the T4 measurement, the branch tightened the treatment of incomplete
timings, large J2 input checks, mixed-scale loads and insufficient supports.
The Mac and Linux results cover the later source. Repeat the T4 commands
at that revision before promoting it. Physical multi-GPU and Windows CUDA
qualification remain open.
