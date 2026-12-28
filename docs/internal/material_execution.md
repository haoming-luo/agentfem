# FP64 material batch execution

The implicit J2 step uses a common radial return for linear and tabulated
isotropic hardening. The normal material provider remains NumPy. Setting
`AGENTFEM_J2_DEVICE=cuda` requests CUDA on one rank. The linear solver is
independent. See [GPU execution](gpu_execution.md) for the four-way
equilibrium and rollback checks.

## What moves

The step owns the accepted history. Each trial uses the current host arrays,
even after a checkpoint restore or a direct edit. A device workspace can
retain plastic strain and equivalent plastic strain within its history
allowance. It compares each FP64 field bit for bit, including signed zeros,
and uploads only changed fields. An interrupted upload invalidates the
mirror before the first write. The next attempt reloads the complete
accepted history.

When the entire strain fits in one tile and the remaining history allowance
also covers the host strain snapshot, an identical strain can reuse the
staging buffer. The snapshot costs up to 2.25 MiB of host memory for the
default 32,768-point tile. It needs no additional device buffer. The
64 MiB allowance bounds the combined host mirrors. A one-shot call streams
without a mirror. A changed material, device, shape, tile or history budget
rebuilds the workspace. Every trial recomputes the response.

| Result requested | Doubles returned per point | Blocking host reads per tile |
| --- | ---: | ---: |
| Tangent factors | 28 | 1 |
| Dense tangent, exactly symmetric inputs | 56 | 2 |
| Dense tangent, inputs symmetric only to tolerance | 101 | 2 |

The dense path reads the tangent separately and groups stress, plastic
strain, equivalent strain and multiplier into a second block. The 36-entry
symmetric tangent expands into all 81 entries on the host in groups of at
most 256 points. A small asymmetry within tolerance retains all 81 entries
throughout. The factor path requires exactly symmetric input. The host
validates every result before the caller can publish it.

## Publishing a trial to quadrature fields

Check the DOLFINx point map, block width and local vector length, including
ghost cells, before treating storage as cell ordered. For an ordered field
write strided views into a reshaped destination. Avoid expanding the point
map into a scalar index table. A permuted mesh still gathers and scatters
through its actual map. Both routes refresh ghosts. Public reads remain
detached. Only the synchronous built-in, single-rank factored J2 update
can borrow the committed inputs during integration. Never keep the views
in a device workspace or checkpoint.

The installed CPU comparison in
`evidence/performance/2026-12-26-quadrature-handoff.json` covers 512,
32,768 and 262,144 points. Eight alternating processes compared the
FP64 bytes of stress, tangent factors and the accepted and trial plastic
histories after each stage. At the largest size, the six fields retained
74 MiB of scalar index tables before this change and none afterwards.
Peak additional traced allocations during one update fell from 80 to
60 MiB. The memory numbers exclude allocations outside tracemalloc.

Writing an already prepared strided response took 16.23 and 13.46 ms
respectively. The whole CPU update took 36.68 and 36.90 ms, within the
observed variation. These operations have different inputs and overlap in
scope. Do not add their timings or extrapolate a CUDA speedup.

## Repeat the measurements

Run from the candidate installation with fresh output paths. The script
sets common numerical library thread limits to one before import.

```sh
python validation/portability/verify_material_throughput.py --device cpu --repeats 7 --output cpu-batches.json
python validation/portability/verify_material_throughput.py --device cuda --repeats 7 --output cuda-batches.json
```

The default cases cover 96, 2,048, 32,769 and 131,073 points. Each alternates
two strains on the same accepted history. Read the first call, individual
warm samples and median separately. The dense and factored times run from
host inputs through validated host outputs. They exclude mesh operations,
Newton iterations and file output. The CUDA resident measurement starts
after uploading the two strains, material constants and history. It times
the arithmetic and device synchronization. It excludes downloads and host
validation. Compare like representations and timing boundaries.

Every sample checks all five fields against the CPU dense response and
checks up to 17 points against the independent scalar update. This includes
all 81 tangent entries after expansion. Verification runs outside timing.
The host allocation peak comes from a separate traced replay. It excludes
earlier allocations and may miss native library storage. The reported
PyTorch peak includes inputs and workspace above the starting allocation.
It excludes driver memory. Transfer counters count array payloads, including
the first call. They exclude setup constants and protocol overhead.

## Local CPU evidence

On macOS arm64 with Python 3.11.15 and NumPy 2.4.6, an interleaved comparison
against `e127b0c4` used one thread, one warm-up and 13 timed samples. The
same seeded strain and accepted history were used for each implementation.
For small arrays the timer covered several calls per sample. All five
returned arrays compared exactly in both representations. The table gives
median milliseconds per call, with the earlier result first.

| Points | Linear factors | Tabulated factors | Linear dense | Tabulated dense |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 0.053 → 0.048 | 0.069 → 0.059 | 0.063 → 0.064 | 0.107 → 0.106 |
| 2,048 | 0.365 → 0.287 | 0.508 → 0.339 | 0.653 → 0.564 | 0.734 → 0.685 |
| 32,769 | 6.12 → 4.14 | 7.65 → 5.17 | 10.44 → 8.93 | 12.47 → 10.96 |
| 131,073 | 25.31 → 18.46 | 28.18 → 20.75 | 46.79 → 40.74 | 50.23 → 44.00 |

For 131,073 linear points the traced peak fell from 48.24 to 31.46 MB with
factors and from 124.78 to 108.91 MB with dense outputs. Larger batches
check the three off-diagonal pairs separately. The factor path makes a
single exact input symmetry check. CPU table preparation reuses up to eight
small immutable built-in laws, keyed by curve and shear modulus. The tile
size and scalar reduction order remain unchanged.

Timing varies under concurrent load, especially for small cases. The
96-point linear dense case was effectively unchanged. The first comparison
above used PyTorch tensors on the CPU for transfer accounting. See the
[second-stage tests](gpu_phase2.md) for the separate T4 measurements.

The subsequent host checks examine inputs in blocks of 16,384 points and
validate downloaded packets in groups of at most 8,192 rows. This bounds
temporary masks and keeps related fields together while hot. Any invalid
block rejects the entire batch. With multiple errors the earliest reported
failure can now come from an earlier block. Input tensor symmetry is exact
for the factored route. Output symmetry and plastic trace still use absolute
limits of 1e-12 and 1e-10 respectively. The timing driver also compares
resident CPU and CUDA arithmetic with matched, preloaded inputs.
