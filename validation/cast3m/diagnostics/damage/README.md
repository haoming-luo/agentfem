# endoaxi2 · Same temperature and stroke, different increments

The 1.07666% damage gap is primarily a **time discretization difference**.
The [original input](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/endoaxi2.dgibi)
requests 18 stations, while the initial AgentFEM project used four
increments between stations. Keep its result. Retain all twelve original
5% criteria; 1% only selected this case for investigation.

| Increments | Final damage | Difference vs archived 18-step value | Largest of 12 deck errors |
| ---: | ---: | ---: | ---: |
| 18 | 0.0823984981 | +0.08345% | 2.49051% |
| 72 | 0.0814433818 | −1.07666% | 1.16510% |
| 144 | 0.0812844723 | −1.26967% | 0.94462% |

The archive reports 0.0823297920; the input's separate analytical check
uses 0.08131. The 18→72 change alone accounts for −1.16011 percentage
points relative to that archive. Finer steps approach an independently
integrated rate limit of 0.0811256433, **not** the archived discrete value.
Do not select a step count by its agreement with a single endpoint.

## What discriminates the causes

- The quarter-cylinder Q2 solid and axisymmetric QUA8 cylinder both
  admit a homogeneous uniaxial solution. With time in seconds, the prescribed
  axial strain is t/30 and temperature rise is 10t K. Subtract secant
  thermal strain 0.001t². Enforce zero lateral stress analytically to
  eliminate the mesh and global Newton solve.
- For yield stress Y, hardening slope H, modulus E and old damage D,
  the plastic increment is the positive trial excess over Y + Hr divided
  by E + H(1−D). Advance r with the old intact fraction, then integrate
  damage with the end strength. The independent scalar calculation agrees
  with the three installed runs over all 234 accepted points of the
  selected history: maximum damage difference 1.07e−12, temperature
  difference 2.29e−14 K and axial strain difference 1.06e−15.
  First yield occurs at 0.14246242 s; the first differing common
  station **between the two AgentFEM grids** is 0.15 s.
- A second check reduces the published [CENDOM](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/cendom.eso#L275)
  and [ENDOM1](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/endom1.eso)
  equations to mean stress and axial minus radial stress. It corrects
  nominal stress, updates damage with a quadratic equation and accumulates
  plastic strain with the updated intact fraction. Keeping the first
  linear branch and solving for zero end radial stress gives 0.08241788
  at 18 steps. This is a point calculation, **not** a new Cast3M run.
  The 2026 archive has only three final values, not intermediate states.
  Its residual difference from the matched-step FE solve (+0.08345% FE
  relative to archive) cannot be uniquely assigned to a solver version,
  local iteration or global equilibrium tolerance. No core correction
  is supported.

## Replay

Use the existing batch 8 project, SHA-256 of `case.py`
`93548cdbe45f4739350c1602a7c5a88e5b6e993b1875f104c6ab38be19c0ceb9`.
In separate copies change only the 5 in `np.linspace(a,b,5)[1:]` to
2, 5 and 9, respectively. Keep the same input stations and tolerances.
Run each with `agentfem run --local-runtime --require-verified --run-id step18`
(substitute step72 and step144 for the other copies), then pass the three
exact result files, in that order, to `python replay.py`. See
[recorded comparisons](replay.json). The reader also rejected two
in-memory negative controls on the 72-step run: +0.01 K at point 8 and
+1e−5 damage at point 12, with the original endpoints retained.

All three runs used one macOS arm64 CPython 3.11 wheel, SHA-256
`85d0658c7c19f0730f6fc4f90593db6ae77ec7175dde89b809b908152416eb71`.
The 72-step history, quantities and verification records matched the
[original installed run](../../evidence/2026-12-28/README.md) exactly.
