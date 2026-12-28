# Spatial explicit sheet · qualification scope

macOS arm64, CPython 3.11, 0.6.2.dev0 installed from a local wheel,
one rank, real double precision. Reproduce from outside the source tree
with the installed package and these repository paths:

- `python -m pytest -q tests/test_explicit_plastic_shell.py tests/test_spatial_shell_contact.py`
- `python validation/spatial_shell/explicit.py`

The analytical tests check a multi-axis rigid rotation and work-conjugate
torque by differentiating a point-force potential, free angular momentum,
first bending frequency (4/8/16 elements, within 2% of the thin beam limit)
and a doubly loaded translating panel. In the last test the two penalty
springs give z = −0.005(t − sin(√10 t)/√10); the maximum error decreases
by more than 3.9× on halving the step. Coulomb forces and offset moments
are checked separately. Reversal, lift-off, recontact, excessive mass,
excessive time step, ambiguous projections, failed trials and incompatible
restart inputs have their own checks.

The public trapezoid uses five layers, zero added mass, two offset spheres,
a reversing punch and release. Same 400 output times, same 4 × 2 mesh:

| Steps | Upper min Fz (N) | Lower max Fz (N) | Peak final PEEQ | Relative work defect |
| ---: | ---: | ---: | ---: | ---: |
| 400 | −58.93594 | 60.64378 | 0.0726923 | 5.6884e−5 |
| 800 | −58.91246 | 60.60814 | 0.0727006 | 1.4006e−5 |

Relative L² change against the finer time history: **0.0372%** final
displacement, **0.0491%** upper and **0.0499%** lower force vectors.
Work defect is |ΔK + internal work − external work| / |external work|.
The 200 + 200 restart reproduced the uninterrupted motion, velocity,
acceleration, both force histories, slip, dissipation and all five final
PEEQ layers exactly on this installation.

At 800 steps on an 8 × 4 mesh, peak PEEQ was 0.0913576. **Local plastic
strain is mesh-sensitive.** These checks qualify the stepping mechanism,
not mesh convergence, equilibrated springback or any production part.

## Explicit execution checks · 2026-12-28

Use the same installed package for the control and the optimized path:

```sh
python -m pytest -o pythonpath= -q tests/test_explicit_shell_execution.py \
    tests/test_hill_force_kernel.py tests/test_hill_spatial_tangent.py \
    tests/test_triangle_motion_window.py
```

The force-only kernel retains the four local Newton derivatives and
pivot checks. Compare force, layer history, deformation gradient and
admission mask to the full derivative path. For the 3D correction, check
all nine nominal-stress derivative columns against independent scalar
updates with fixed history. Anisotropy and hardening corners retain the
centred partials. Check candidate re-projection across seams, and both
failure sites (projection and assembly) against serial accepted states,
including the tangent and restart. Native-only tests must run, not skip,
to qualify an accelerated build.

For throughput, keep the mesh, integration rules, clock, loads, workers,
recorder and initial state fixed. Separate the first increment from
steady stepping. Compare force and moment histories, work, energy and
each layer before reporting times. Projection and material work overlap;
do not sum their individual timers or extrapolate a short interval as a
measured full process.
