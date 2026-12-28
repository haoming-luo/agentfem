# Resident contact checks

FP64 operator controls on macOS arm64, 2026-12-26. The [execution guide](gpu_execution.md)
covers installed procedures and separate device qualifications.

## Motion, sliding and energy

Moving contact in `_resident_contact.py` composes
oriented triangles and cyclic Q1 patches. Each pair owns its displacement
budget. A global query node may contribute to several pairs. The primary
surface receives the opposite force with the original interpolation weights.
A conflicting normal, uncertain closest point or active off-normal projection
rejects the trial. Shared seams require matching normals and global weights.
The outside-to-outside guard assumes linear motion between endpoints.

Sliding in `_resident_friction.py` is optional.
Choose a nonnegative coefficient `friction` and supply a positive `slip_speed`
only for positive friction. The law has no static stick or stored shear.
At the current material label, rotate the old relative tangent offset into
the new tangent plane using the surface polar rotation. Subtract it from
the new offset to obtain the slip increment `s`. With compression force
`N = k max(-g, 0)`, the physical secondary force and dissipated energy are

```text
Ft = -friction N tanh(|s| / (dt slip_speed)) s / |s|     for nonzero slip
D  = -Ft · s
```

Both vanish at zero slip or release. This is work in the co-rotating frame.
A chord in fixed spatial coordinates includes finite rotation. Recoverable
normal penalty energy remains separate. The primary residual includes
`-g (grad N_i · Ft) n` in addition to the weighted force. The correction sums
to zero and cancels the moment from the finite gap. Reject a dimensionless
arm `|g| sqrt(sum |grad N_i|²) > 1`. This bounds the squared norm of the
instantaneous slip mapping by three. Each incident node receives a frozen
geometry damping bound `3 friction k distance_bound / slip_speed` per query.
Large changes of geometry or active set still require time refinement.

## Spatial coverage

Search in `_resident_search.py` groups face radii
by binary exponent and builds a center KD tree per group. An initial surface
witness supplies an upper distance. Each relative distance can change by at
most twice the nodal motion budget, so a competitor must start within that
upper distance plus four budgets. Box and certified projection bounds prune
only impossible competitors. The original node coordinates of omitted faces
remain in the trial motion check. Search rejects more than 131,072 broad
hits in one radius group for one query or over 64 retained candidates per
query. These limits never truncate a list. Search counts include padding
separately. Contact plan identity v2 includes the sliding parameters.

## Evidence and cost

Run from the source root in `fenicsx-env` with one CPU thread.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=src:. AGENTFEM_TELEMETRY=off python -m pytest -q tests/test_resident_contact*.py
```

The sliding controls (`test_resident_contact_friction.py`) exercise
reversal, release, pure rotation, shear, rate dependence, power, rollback
and the velocity derivative. For 2,048 moving Q1 panels the independent SVD
oracle gave the following maximum absolute errors across NumPy and Torch CPU.

| Slip | Force | Dissipation | Net force | Moment about query |
| ---: | ---: | ---: | ---: | ---: |
| 8.52e-14 | 1.46e-12 | 3.81e-14 | 4.45e-16 | 3.34e-16 |

The search controls (`test_resident_contact_search.py`) check moving
winners against exhaustive triangle and Q1 projections. On a 32 × 32 grid
plus a remote oversized panel, a single global radius exceeded the former
512-hit limit. Size partitioning retained one correct face per query.

Single-thread NumPy timings below use the same triangle trials and change
only the search plan. Split each unit grid square along the diagonal.
Place one query at local `(.72, .28, .01)` and move it by
`(.001, -.002, -.015)` with motion limit .02 and stiffness 100. Alternate
order for six setup samples and fourteen post-warm-up trials including
the sweep guard. The assembled residual, gaps and energy agree to 1e-14
absolute and 1e-13 relative tolerance.

| Queries | Faces | Retained before → after | Median setup ms | Median trial ms |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 512 | 512 → 256 | 0.72 → 1.02 | 0.88 → 0.53 |
| 1,024 | 2,048 | 2,048 → 1,024 | 2.76 → 3.27 | 2.55 → 1.19 |
| 4,096 | 8,192 | 8,192 → 4,096 | 11.33 → 13.08 | 9.32 → 3.84 |
| 9,216 | 18,432 | 18,432 → 9,216 | 26.91 → 30.60 | 20.98 → 8.65 |

With 4,096 unsplit Q1 panels, local query `(.67, .31, .01)`, the same motion,
`friction=.3`, `slip_speed=.2` and `dt=.1`, median times for normal-only
and sliding trials with diagnostics were 8.13 and 10.00 ms in NumPy and
7.41 and 8.80 ms in Torch CPU. These are 32 alternating samples after two
warm-ups. Operator timings exclude integration, output and device transfer.
See [the T4 control](gpu_phase2.md) for the separate coupled sliding test.
