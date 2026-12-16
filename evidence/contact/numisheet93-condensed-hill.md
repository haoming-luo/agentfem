# Hill48 shell plane stress: complete draw and release

2026-12-12. Local development build on top of v0.5.3 (f174cd21), Apple M5,
macOS arm64, CPython 3.11, serial, OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
The published v0.5.3 wheel does **not** contain this optimization.

## Decision and method

On the existing 60–60.25 mm replay, cProfile attributed 23.70 of 24.08 s of
joint equilibrium to section refresh (29 evaluations, 6,563 least-squares
calls). These are instrumented timings, not a baseline full-run duration.
The target was 600 s for a fresh 70 mm draw and release, including output.

For a block-diagonal plastic map and surface-aligned Hill axes the transverse
shear equations admit zero shear. With T the two prescribed columns, G=TᵀT,
B the in-plane plastic map and C=B⁻ᵀ G B⁻¹, the elastic log thickness is
−ν log(det C)/(2(1−ν)). This sets M33=0. Solve for three symmetric in-plane
plastic log increments and one multiplier, with D33=−D11−D22. Differentiate
the converged equations with respect to G and apply the chain rule to P=T S.
This avoids nesting repeated 3D returns inside transverse Newton iterations.
The solver still uses the original implicit global equilibrium, contact,
load steps and state transactions. No case geometry enters the kernel.

The optional native route is limited to flat sections with built-in Hill48,
aligned history and bounded distortions. Nonzero transverse plastic shear
(including roundoff in legacy states), failed local iterations, custom material
updates, or an unavailable extension retain the original 3D path. The speed
claim does not cover these cases. Compare to the 3D reduction and independent
centered differences in tests/test_hill_surface_native.py.

## Reproduction

Build from the source archive with a C++17 compiler. Install into an isolated
environment with the FEniCSx dependencies, check that agentfem._hill_surface
imports, and copy examples/numisheet93_draw_bend outside the checkout.
With PYTHONPATH unset and XDG_CACHE_HOME pointing at an empty directory:

    agentfem check
    /usr/bin/time -p agentfem run --name run
    agentfem inspect
    agentfem verify
    agentfem run --name resumed -- --resume outputs/001-run/forming/states/stroke-69

Local wheel SHA256: 52982fca824f485b736b751f46f52e8825dd02697c1025571dedc34ea10f5cb9.
Measured CLI elapsed **177.41 s**, including first JIT compilation, seating,
16 clamp increments, 560 draw increments of 0.125 mm, unload, 70 checkpoints
and 141 field frames. Excludes package installation and separate checks.
An earlier development run directly via case.py took 133.01 s with existing
JIT cache; not a controlled cache comparison. Resume elapsed 28.24 s.
Both installed runs passed verify and produced byte-identical released profiles
(SHA256 9c7aa62618a5047fe591fc8de82a715c3e518103e9f291c3a41c8f5ed353de41).

## Validation against the retained reference-pitch run

Use tools/compare_draw_bend_stations.py --project REFERENCE_STATES RUN {1..70}
with the original tool NPZ records. At 70 mm use compare_released_project
from that module with the original compensated.log and the tracked
[numisheet93-reference-pitch-released.csv](numisheet93-reference-pitch-released.csv).
The complete checkpoint archive is local, not bundled with the repository.

| Check | Maximum absolute difference | Limit |
|---|---:|---:|
| Holder vs 175 N, 70 stations | 3.61e-11 N | 1e-5 |
| Tool work, 70 stations | 6.85e-8 N mm | 1e-5 |
| Five-layer equivalent plastic strain, 70 stations | 1.75e-11 | 1e-8 |
| Five-layer plastic gradient, 70 stations | 1.21e-11 | 1e-8 |
| Tool forces at 70 mm | 7.26e-9 N | 2e-5 |
| Tool moments at 70 mm | 4.26e-7 N mm | 0.002 |
| Both released edge profiles | 4.90e-9 mm | 1e-5 |
| Right flange angle | 3.01e-9 degrees | 1e-5 |

Signed right flange −16.585345°. See [physical comparison](numisheet93-signed-release.md)
for the separate Abaqus reference. This is not a timing comparison with Abaqus.

## Next experiments

Keep the mixed triangular shell (P2 displacement, CR1 rotation) as reference.
A four-node shell is worthwhile for structured grids only after independent
membrane, bending, locking, distortion and zero-energy-mode tests. Do not
equate a new quadrilateral with S4R solely on its node count. For an explicit
forming trial, verify translational and rotational inertia, stable step,
energy histories and state transfer before comparing 5 and 15 m/s peak speeds
and implicit release against the [Abaqus example](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm).
