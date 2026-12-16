# AgentFEM 0.5.4 · What happens when the tools let go?

**Release candidate · 0.5.4rc1**

A punch draws a steel strip 70 mm into a die. The tools withdraw.
The tip drops **26.88 mm** and the flange settles at **−16.585°**.
How much of the deformation stayed in the steel?

![Formed and released profiles of the NUMISHEET strip, with the vertical tip shift and fitted flange angle](assets/images/release054/numisheet-springback.png)

*NUMISHEET ’93 draw-bend simulation. The half-strip is mirrored at true scale.
The dimension measures the change in height at the free tip. The angle is
measured on the right flange between the 130 and 165 mm material positions.*

## From the section to the final shape

In the [editable project](https://github.com/haoming-luo/agentfem/tree/e949722d6d05c974c7547cb97559eb9b6ab6d7a7/examples/numisheet93_draw_bend),
read the steel properties, friction and tool geometry, then follow four
operations: seat the holder, apply 175 N, draw and release. Change the
material table or a contact property without editing the solver.

The calculation follows five locations through the 0.78 mm thickness.
In the map below, each vertical slice follows the same piece of steel as
the punch moves. The narrow band near 32 mm reaches **16.03% equivalent
plastic strain**. The growing band to its right shows successive regions of
the strip accumulating permanent deformation as they pass the tooling.

![Equivalent plastic strain at shell section point 1 versus material position and punch travel](assets/images/release054/numisheet-plastic-strain.png)

*Section point 1. Values are means over the two triangles of each 1 mm strip
segment. The maximum segment mean occurs at 32–33 mm from the centerline.
Both plots were reproduced from the RC output.*

For aligned Hill48 sections, AgentFEM eliminates the thickness unknown
locally and differentiates the converged equations for the Newton tangent.
Native code updates integration points in batches. The general material
update remains available outside that specialization.

The installed RC completed **560 implicit increments and springback in
3 min 04 s**, including first-time form compilation and output on one
Apple Silicon Mac. An earlier integration preview took 138 s under
different run conditions. With the same compiler, restarting the RC
from 0.125 mm reproduced all 1,128 field arrays across 141 frames,
2,520 state arrays across 70 checkpoints and the 702-point profile file
byte for byte. Compiler settings matter for fine-grained tangent
comparisons. See the [shell verification record](reference/benchmark_architecture.md)
and [reproduction procedure](development_testing.md).

## 2.78× faster in the damage stage

The explicit solver now shares geometry calculations across Hex8 elements,
avoids repeated contact projections when separation is established and
reuses checked material history within an accepted step.

| Same 1,000 increments on the same Mac | 0.5.3 | 0.5.4 development build |
| --- | ---: | ---: |
| Mean time per increment | 102.71 ms | 37.00 ms |
| Time for the measured window | 102.71 s | 37.00 s |

Four separate processes restored the same composite damage state at step
95,000 in A–B–B–A order. The time covers step advancement, excluding setup
and export. End-state displacement, velocity, acceleration, deformation
gradient, material state and stress arrays matched byte for byte.
[Measurement protocol and limits](internal/portable_explicit_performance.md#installed-comparison-2026-12-16).

A separate development run advanced 255,041 solid elements through 100,000
steps in **66 min 49 s**, including 25 output frames. All 175 saved field
arrays and 12 final restart arrays matched the historical run. This timing
has no paired full-run baseline against 0.5.3. The test retained the original
mass scaling and measures numerical reproducibility. Physical validation
of that scaling requires a separate inertia and rate study.

## One call to read the answer

Run a project with `agentfem run --json`. For a completed structured result,
read `result_summary` for the signed quantities, units, run identity and
visualization path. To reopen that run, pass its directory to
`agentfem show RUN --summary --json`. A newer attempt can change `latest`.

In two installed examples, retrieving the requested answer took one call
instead of two. Response size fell from 50,067 to 4,315 bytes for the beam
and from 28,608 to 3,013 bytes for heat transfer. The full field archives
remain available. [Working with saved runs](workflow_usability.md).

## Reproducing the checks

The installed macOS RC matched the integration preview on **23 projects**
covering 93 frames, 633 arrays, 279 histories and 108 quantities. These
are output comparisons. Check the independent reference for each physical
claim. Native availability depends on the distribution, compiler and
libraries. Consult [native execution](native_explicit_execution.md) for
actual dispatch and fallback behavior.
