# GPU development roadmap

Development branch · 2026-12-27 · [second-stage qualification](gpu_phase2.md).
[Execution guide and numerical evidence](gpu_execution.md).
Model steps default to `auto`. A cold installation retains the CPU solver.
Each new device, operating system and combination needs its own acceptance record.

The [T4 trajectory record](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-t4-trajectory.json)
covers the two restart laws, seven material histories and 18 measured mesh
sizes. It identifies the installed base, the eight changed source files
from `ff2347a7` and their hashes. Later changes to time integration have
their own controls.

## The product decision

A user describes the physics once. The installed solver selects an eligible
implementation of each operation, keeps compatible data together, and returns
one verifiable result. A developer adding a material should implement its
response and tests without rewriting time integration, contact or output.

A practical test for every proposed feature is whether it still deserves
a place in the platform if all private projects disappear. Public controls
must suffice to develop, verify and deliver the feature.

## 0.6.2 GPU scope and stop rule

Freeze this track when all four checks below pass on the same sources.
A speedup in an isolated kernel earns no product claim.

1. **Numerics.** Run the eight-increment J2 cycle, mixed vector/scalar
   diffusion, explicit plasticity, sliding contact and a scalar source.
   Check each field against CPU at `atol=1e-10`, `rtol=1e-9`. Require real
   cuDSS corrections and captured device windows, complete histories,
   zero rejected contact windows and zero leaked direct solver plans.
   Retain the four existing analytical and discrete size controls.
2. **First use.** On a fresh record two ordinary CPU runs must precede any
   device trial. A short job facing a cold runtime must remain on CPU.
   A timed hardware probe in the qualification harness is separate. Each
   application request solves once. An independent load must reproduce
   its own solution, including when a sibling's timing record exists.
3. **Performance.** On the reference T4, demonstrate at least one implicit
   and one explicit workload with three separated pairs, followed by an
   independent automatic GPU solve. Require `1.05 × max(GPU) < min(CPU)`
   for selection. When times overlap, require CPU selection and stop sampling.
   Preserve cold, warm and end-to-end times. Never retry just to obtain a
   faster timing or move a threshold to fit an example.
4. **Compatibility.** Run installed macOS CPU controls without CUDA imports,
   two-rank MPI, stale device, low memory, corrupted field, opt-out and
   pinned solver tests. Check the installed source hashes against the
   joint PDE base. Keep native Windows CUDA separately unqualified until
   an installed x64 device report passes.

After acceptance, restrict this track to regressions and packaging fixes.
Defer cross-mesh predictions, new contact laws, distributed CUDA and
additional solver families. They each need independent numerical evidence.

### Joint T4 and Mac acceptance · 2026-12-27

[Raw measurements and replay instructions](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-workload-learning.json)
bind the public PDE base, 25 source digests and the test script.
The same sources ran in an installed macOS arm64 wheel and an isolated
Linux overlay on an installed package. Only the latter used CUDA.
The final session covered 61 user-path solves, including the changed
load, with 67 cuDSS solves and 694 graph replays across the controls.
Three controls earned automatic GPU selection. The other six stayed on CPU.

| Control | CPU wall time | T4 wall time | CPU / GPU | Next ordinary solve |
| --- | ---: | ---: | ---: | --- |
| J2 load cycle | 200.82 ms | 207.85 ms | 0.97× | CPU (143.73 ms) |
| Mixed vector/scalar | 36.15 ms | 68.38 ms | 0.53× | CPU (26.27 ms) |
| Explicit J2 | 45.20 ms | 99.29 ms | 0.46× | CPU (60.01 ms) |
| Sliding contact | 213.14 ms | 334.45 ms | 0.64× | CPU (188.28 ms) |
| Scalar source | 18.51 ms | 47.18 ms | 0.39× | CPU (12.55 ms) |
| Static, 192 DOFs | 78.17 ms | 112.03 ms | 0.70× | CPU (68.96 ms) |
| Static, 6,591 DOFs | 1,594.11 ms | 963.24 ms | 1.65× | GPU (929.22 ms) |
| Static, 14,739 DOFs | 6,319.50 ms | 2,233.52 ms | 2.83× | GPU (2,201.87 ms) |
| Wave, 14,739 DOFs | 1,644.54 ms | 508.83 ms | 3.23× | GPU (514.90 ms) |

Median wall times cover construction through result return. The table
excludes the first invocation of each backend, separate hardware probes
and the final default decision. The scheduler uses selection through
publication. It stops at the first overlap, so small controls have fewer
timed pairs. The J2 cycle uses cuDSS for Newton corrections. The resident
J2 and contact models keep updates inside the explicit windows.

On the short explicit plasticity problem, the third automatic solve stayed
on CPU (38 ms). A separate acceptance probe took 7.23 s to activate and
check the cold device path. This is avoided startup work on that request,
not a ratio of two solver times. The harness then exercised the device
path and compared it with the original CPU fields. The changed scalar
source doubled the solution without additional GPU calls.

The five extension controls matched CPU within 8.89e-15 maximum absolute
difference. The local installed CPU controls repeated exactly without
importing CUDA. Native Windows CUDA remains a separate qualification.

## Earlier automatic learning controls

The [installed controls](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-automatic-learning.json)
start from an empty local record for each workload. The application builds
a fresh model and requests one result at a time. No calibration command or
second solve is used. That free Linux T4 session ran 32 public Steps.

| Q1 cube | DOFs | CPU wall time | GPU wall time | Subsequent default run |
| --- | ---: | ---: | ---: | --- |
| Static tension | 192 | 76.87 ms | 142.62 ms | CPU, 67.38 ms |
| Static tension | 6,591 | 1,604.01 ms | 998.40 ms | cuDSS, 984.76 ms |
| Static tension | 14,739 | 5,997.99 ms | 2,224.62 ms | cuDSS, 2,195.39 ms |
| Explicit axial wave | 14,739 | 1,701.83 ms | 575.38 ms | CUDA Graph, 707.49 ms |

Times in the two middle columns cover model construction through result
return. They are medians of three timed runs per device, except for the
smallest cube where sampling stopped after one pair. The scheduler sees
only the portion from Step selection through result assembly. Each route's
first use is excluded from the medians. The first CUDA wave took 8.37 s.
Across all nine wave runs, including initial costs and the last decision,
elapsed time was 17.53 s. Short jobs may finish sooner on a pinned CPU.

The earlier T4 session kept the 6,591-DOF cube on CPU because the slowest
timed GPU sample missed the required margin. Both sessions preferred CUDA
on the two larger workloads. No crossover size is shipped. Two consecutive
losses of the margin retire an automatic preference.

The largest displacement difference from the analytic or discrete reference
was 3.30e-17. The final session recorded 12 cuDSS solves and 610 graph
replays. All five CUDA waves completed 128 increments with no rejected
windows. The installed Apple silicon controls matched forced CPU exactly.
Native Windows CUDA remains unverified. The [native check](gpu_execution.md#native-windows-cuda-acceptance)
requires x64, a precompiled serial installation and NVIDIA hardware.

## Explicit calibration qualification

The [Linux T4 run](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-t4-auto-steps.json)
tested four public model Steps in FP64. Each started with an empty profile
directory. After one warm-up per device and three alternating pairs, a fresh
Step used the default policy. Times cover construction through return of the
result. The last column is one separate solve after calibration.

| Q1 cube | DOFs | CPU median | GPU median | Auto selection and elapsed time |
| --- | ---: | ---: | ---: | --- |
| Static tension | 192 | 53.76 ms | 115.60 ms | PETSc, 54.56 ms |
| Static tension | 6,591 | 1,502.95 ms | 885.82 ms | cuDSS, 1,328.36 ms |
| Static tension | 14,739 | 5,656.69 ms | 2,528.65 ms | cuDSS, 2,237.80 ms |
| Explicit axial wave | 14,739 | 1,419.15 ms | 529.63 ms | CUDA, 805.04 ms |

Both cuDSS runs assembled on the CPU, solved on the GPU and released
their plans. The wave used two 64-increment windows with six warm-up
increments and 122 graph replays. All 128 increments committed. The
largest absolute displacement error across the 36 solves was 3.30e-17
against the tension solution or discrete wave mode. On Apple silicon the
same four controls matched the forced CPU fields exactly without loading
PyTorch. Native Windows CUDA still needs independent qualification.

In the first session the wave fell back to CPU. The driver reported 88 MiB
less free memory after calibration than at the lowest pre-trial reading.
Collecting the temporary Step cycles between trials kept that difference
at zero on the repeat session. Each CUDA wave observation then recorded
the same 108 MiB reservation. The free-memory guard and timing margin
are unchanged.

The [earlier 6,591-DOF run](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-auto-dispatch.json)
retained CPU because the slowest GPU solve times 1.05 exceeded the fastest
CPU solve. Keep this counterexample when interpreting the table. The solver
uses local measurements and has no fixed DOF crossover.

## First installed baseline at `d72edc8c`

The existing public Step now accepts `time.ResidentExecution`. The provider
uses the same input checks for inspection and execution. Time integration
owns the accepted window. Materials own history. Elements and interactions
contribute independently to the ordered node reduction.

| Work | Independent control | Scope still requiring evidence |
| --- | --- | --- |
| P0-1 to P0-3 | CPU without PyTorch, three opt-in device probes, rejected window, two banks, imposed motion, scatter-add and replay | Real device memory exhaustion and driver failures outside the simulated fault tests |
| P0-4 | Installed elastic, plastic and contact projects on macOS arm64, Linux arm64 and Linux x86-64 T4. Each restarts at 13/24 and returns ordinary result files. A separate wave problem checks space and time refinement. | Native Windows CUDA, different rank counts and repartitioned restart |
| P1-1 and P1-2 | Isotropic elasticity, linear and tabulated J2, unshifted generalized Maxwell, independent region history, Tet4 and full Hex8 | Finite-strain rotation and exceptional-point repair were checked separately on CPU. External damage updates stay on their existing path |
| P1-3 and P1-5 | Lower-level triangles, bilinear faces, multiple contributors, contact onset and swept crossing. The installed contact control uses open Hex8 pairs. | Friction, general ambiguous features and a public moving rigid-tool adapter |
| P1-4 | Installed four-way CPU/CUDA implicit comparison, sparse reuse, convergence, tangent, restart and rejection checks | The small implicit runs did not reach the speed targets. Keep provider selection explicit. |

## Joint CPU qualification with the PDE branch

The temporary tree `9560ccd4` combines GPU `b9b20d7c` and PDE `07c45dcf`.
The receipt `evidence/performance/2026-12-27-gpu-pde-cpu.json` includes
six alternating timing pairs for each problem. The Mac and Linux arm64
tests ran on the same host. No new physical CUDA result is claimed.

- **Prescribed motion.** Reuse the DOF map across windows. An imposed
  strain control with 9,216 Hex8 cells and 65,555 increments copied
  24.22 MB of logical input instead of 88.84 GB. The original, grouped
  and restarted CPU runs matched at all 38 stations. Across 531 increments
  the median paired speedup was 1.33× on this mesh and 1.39× on 2,304 cells.
  The fixed-support wave stayed within 2% in every pair. Do not infer
  a speedup for arbitrary fields or a hardware bandwidth from these counts.
- **Sparse solves.** A large stiffness contrast and an unrelated
  large unknown require separate controls. Preserve the per-load,
  per-equation check and the componentwise correction. One driver-double
  control reused a symbolic plan 19 times across 20 implicit increments,
  with 20 numerical factorizations. Operator changes and rejected trials
  still invalidate the plan.
- **Coupled equations.** A confined poroelastic column tests momentum
  balance and fluid storage separately. Omitting the volumetric strain term
  retained an apparently good vertical equilibrium while increasing scaled
  pressure error from 0.00786% to 12.898%. Require a field-specific reference
  and a deliberately wrong model for new coupled workflows.
- **Ownership.** Equation owners provide weak forms, field names and
  portable integral inventories. Execution providers own device buffers,
  sparse plans and recovery. Keep the public Step and case independent
  of the device. Check one case across the boundary before adding a new
  solver or an execution option.

## Contact windows and implicit corrections

At `9df0392a`, the [execution guide](gpu_execution.md) covers two independent
reuse rules. A continuous trajectory can reuse its last projected endpoint.
A Newton correction can reuse numerical factors only for an identical
constrained operator. Neither changes the time grid or convergence test.

The synthetic impact control ran on a free Colab Tesla T4 with PyTorch
2.14.1 and CUDA 13.0. Each time below is the median of three runs of 112
increments, including construction, contact planning, upload, capture where
selected, contact traces and readback. The CPU reference is NumPy on the
same host. All columns use the same revision.

| Tet4 cells | NumPy | CUDA eager | CUDA Graph | NumPy / graph |
| ---: | ---: | ---: | ---: | ---: |
| 3,180 | 529 ms | 881 ms | 299 ms | 1.77× |
| 37,452 | 6,427 ms | 978 ms | 541 ms | 11.87× |
| 96,780 | 15,021 ms | 1,228 ms | 1,016 ms | 14.79× |

The largest absolute difference across compared fields was 3.09e−14.
The control also checked contact activation, rejected motion and recovery.
The small mesh ran slower in eager CUDA than in NumPy. These are operator
measurements. They exclude project file I/O and cannot predict a customer
project's speedup.

In a separate Mac comparison against `ac41658c`, 64 increments of combined
triangle and bilinear contact with sliding showed median paired speedups
of 1.32× on NumPy and 1.36× on tensor CPU. All four observation
windows matched byte for byte per backend. See
`evidence/performance/2026-12-27-contact-window.json` for the first
device console summary, scope, source digest and CPU samples.

### Same-device acceptance on Tesla T4

`evidence/performance/2026-12-27-cudss-paired-t4.json` records the second
run. It compares two Git revisions on one free Colab T4 using FP64.
All 64 staged inputs matched their local hashes. The sparse path used
nvmath-python 1.1.0 and NVIDIA cuDSS 1.0.0.35. Each pair alternated order
after warm-up. Ratios divide the medians, rounded here.

| Control | Pairs | ac41658c | 29d375aa | Old / new |
| --- | ---: | ---: | ---: | ---: |
| 3,180 Tet4, sliding on triangles and bilinear faces | 8 | 667.46 ms | 515.80 ms | 1.29× |
| 37,452 Tet4, triangular contact | 8 | 341.02 ms | 272.92 ms | 1.25× |
| 9,456 free DOFs, four tangents with six signed loads each | 6 | 321.16 ms | 213.33 ms | 1.51× |
| 9,456 free DOFs, 24 distinct tangents | 6 | 212.85 ms | 215.42 ms | 0.99× |
| Linear hardening J2, 24 assembled corrections | 8 | 66.40 ms | 67.74 ms | 0.98× |
| Tabulated hardening J2, 24 assembled corrections | 8 | 65.82 ms | 66.04 ms | 1.00× |

Contact timings include capture, integration and readback over windows of
12, 12, 16 and 24 increments. They exclude construction and file I/O. The
two meshes exercise different interactions. All 16 pairs had identical
field digests. Peak PyTorch allocation rose by 56 KiB and 263 KiB respectively.

The implicit timer spans free-row reduction through plan release, excluding
assembly and separate physical checks. Uniform tension at 636, 2,424 and
9,456 free DOFs passed the analytical displacement, reaction and energy
gates. Twenty exact hits saved 20 factorizations in each repeated series.
For changing tangents all 24 factorizations were necessary. Median times
increased by 1.0–3.2% across the three changing series.

The J2 inputs came from two synthetic CPU runs covering eight increments
and a rejected trial. Each GPU replay consumed all 24 systems, performed
23 factorizations and released all three plans. Maximum absolute correction
difference from SuperLU was 5.21e−18 or less. Relative free residual stayed
below 7.56e−15. One exact hit provided no stable timing gain. A one-ULP
change, a new constraint mask and a nonfinite entry each invalidated the
appropriate state. A blocked package import raised an explicit error.
These controls leave live nonlinear assembly on this revision and physical
driver loss open.

Planning took 56.5 and 41.4 ms in two separate diagnostic replays.
These host timings include plan construction and analysis. They are
single observations outside the paired timing series. Profile the three
plan lifetimes first. A rejected trial must still discard unsafe state.
Do not carry numeric factors across a failed attempt to save setup time.

### Installed nonlinear qualification and explicit readback

The [T4 receipt](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-colab-step-t4.json)
identifies the installed public baseline `1701e27d`, the source hashes for
each comparison and the independent Mac CPU control. The
[Colab driver](gpu_execution.md#reproduce-the-installed-step-comparison-on-colab)
uses the same numerical checks as an installed workstation.

The linear and tabulated J2 laws completed eight increments with loading,
unloading and reloading. Each rejected the trial at 0.75 after five
iterations, restored history and completed the remaining increments.
Both installed runs compared CPU, CUDA integration alone, cuDSS alone
and the combination. CPU code assembled the FE residual and tangent,
enforced constraints, controlled convergence and committed results.
The combined path used CUDA for the material update and cuDSS for all
24 corrections, including the rejected attempt. It built and released
three plans, factorized 23 times and reused one identical factorization.
Maximum deviations across the two candidates were below 4.4e-18 m in
displacement, 3.0e-8 N in nodal reaction and 4.1e-12 J in energy.
The retry used the live model. The separate Mac CPU test reopened
checkpoints in a new process and matched all six observables exactly
at stations five through eight. NVIDIA disk restart passed on the
explicit projects. A later implicit restart test lost its T4 connection
after the baseline and is excluded from candidate acceptance.

The retained material change reduced host history uploads from three to
one and total material input from 258,048 to 242,688 bytes. The device
reused two checked trial packets. The last recorded matrix resets took
3.3–4.3 ms per cycle, down from 5.6–6.1 ms. These are host call samples.
Plan construction still took about 78–80 ms per cycle. The small combined solve took 289–393 ms versus
123–195 ms on CPU. Keep CPU as the default. In the independent 9,456-DOF
tension test AMD reduced analysis from 46.4 to 35.5 ms but increased
factorization from 3.5 to 15.0 ms. The default ordering stays in place.

For explicit contact, the final implementation copies FP64 fields directly
into their published host arrays. Six alternating pairs measured setup,
112 increments and readback including contact histories. All returned
arrays agreed exactly between CUDA paths. These measurements exclude
project output. The paired ratio is the median of six individual ratios.

| Tet4 elements | Previous median | Direct median | Median paired ratio |
| ---: | ---: | ---: | ---: |
| 3,180 | 204.16 ms | 203.88 ms | 1.005× |
| 37,452 | 495.78 ms | 445.95 ms | 1.025× |

Two alternatives were dropped. Pinned batching increased the median on
both contact sizes. Manual graph capture with staging increased peak
PyTorch reserved memory from 554 to 1,140 MiB on the large wave control.
The unchanged installed baseline took 0.96–0.97 s on T4 versus 3.02–3.66 s
on resident CPU for 8,192 Hex8 cells, 128 increments and three output
frames. The smaller wave favored resident CPU. The subsequent full T4 run
below includes direct readback and checks every saved frame.

### 0.6.2 scope by shared operation

Start with a single-rank FP64 correction. A caller owns the plan for one
solve. An accepted increment may lend that plan to the next trial. Rejecting
a mechanical trial discards its plan. Restart reconstructs it from the current
matrix. Thermal and mechanical operators own independent plans. Keep
material integration, history commit, assembly and linear solution visible
as separate operations in the qualification record.

| Order | Shared change | Consumers and release checks |
| --- | --- | --- |
| P0 | Keep the assembled block graph until free-row reduction. Match every index, component mask and block shape. Reuse a factor only for identical FP64 values. | Exercise J2 and the shared small and finite strain correction. Change a coefficient, mask, storage layout and topology. Reject stale factors and check each residual. |
| P0 | Retain the plan over a full trajectory, including thermal iterations and step doubling. | Run five creep histories and two Maxwell histories. Compare all eight stations to segmented CPU solves and physical references. Check thermal balance, rejection, recovery and release. |
| P0 | Qualify the installed build on one NVIDIA device. | Both passed on Linux T4. Restore linear and tabulated hardening in a second process. Complete the 8,192-cell wave with direct readback, 128 increments and three output frames. Check the candidate source digests. |
| P1 | Measure crossover by workload and backend combination. | Six meshes each for linear elasticity, cyclic J2 and elastic waves. Keep the first run, then six alternating pairs. Report reversals and inconclusive meshes. Keep these reference timings separate from local decisions. |
| P1 | Default to auto on the public model path. | [Learn from ordinary solves](gpu_execution.md#learning-from-ordinary-solves), verify the actual solver and observables, preserve explicit choices, and test cold, stale, unsupported and memory-constrained paths. |
| P1 | Apply the same checks to other consumers of the existing solver. | First fixed effective operators in Newmark and generalized alpha, then supported transient and mixed problems with changing operators. Verify reactions, energy and field scaling per problem. Keep PETSc, MPI and CPU-only installation tests independent. |

Treat bordered shell systems, contact topology changes, distributed solves
and new operating systems as separate qualifications. A passing direct
solver test alone gives no evidence of device assembly or contact support.
Keep one model and one Step API. The default installation stays CPU-only
with no new dependency. The next performance decision depends on measured
preparation, reset and solve costs on the same device.

[Mac measurements and source identifiers](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-gpu-plans-mac.json)
cover real FE assembly with a CPU contract driver for sparse dispatch.
An eight-increment insulated hold dropped from 65 symbolic plans to two,
with all 121 numerical factorizations retained. Fixed-step Maxwell went
from four factorizations to one. Adaptive Maxwell accepted 15 of 19
attempts, rebuilt after each rejection and reduced 57 plans to five.
The graph benchmark measures the handoff to the reduced matrix only.
Keep these counts separate from device speedups.

### Which problems pay for the GPU setup?

One Linux T4 session ran the [same-device sweep](gpu_execution.md#scaling-and-plan-lifetime).
Each family used six meshes, one warm-up and six alternating measurements
per path, with one CPU rank and one thread per numerical library. Times are
medians. The last column is the median of the six individual CPU/GPU ratios.

| Full workload | First stable GPU lead among tested meshes | Largest mesh | CPU | T4 | Paired ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hex8 linear elasticity, cuDSS | 3,993 total DOFs | 14,739 total DOFs | 6,341 ms | 2,103 ms | 3.05× |
| Cyclic J2, cuDSS and CPU material | 1,232 free DOFs | 8,801 free DOFs | 15,764 ms | 6,509 ms | 2.43× |
| Cyclic J2, cuDSS and CUDA material | 1,232 free DOFs | 8,801 free DOFs | 15,764 ms | 6,827 ms | 2.34× |
| Hex8 wave, resident CPU vs CUDA graph | 1,024 cells | 8,192 cells | 3,215 ms | 1,134 ms | 3.03× |

A stable lead requires more than 5% in every pair. Linear elasticity had
no stable CPU endpoint. J2 changed winner between 66 and 1,232 free DOFs.
At 405 free DOFs solve-only won three pairs. The wave reversed between
128 and 1,024 cells. At 432 cells the graph won all six pairs but its
smallest lead was 4.4%. These measurements do not define a dispatch rule.
The three small explicit projects passed restart checks and each took
longer on the device in its single qualification run.

For the largest J2 cycle, cuDSS analyzed one pattern across 34 corrections.
All 34 required numeric factorization. Host medians for the solve-only path
were 116 ms in analysis, 187 ms in preparation, 67 ms in matrix reset and
1,583 ms in factorization. Reusing 80.9 MB of index storage in host calls
does not measure PCIe traffic. Assembly and state management stayed on CPU.

For each J2 law the first process rejected a trial at station five, saved
the accepted state and continued to station eight. A new process loaded
that state with zero device solves at load time. It recreated three plans,
performed seven solves and freed all three. Maximum displacement difference
over the resumed stations was 6.51e-19 m. Five creep and two Maxwell paths
also passed against segmented CPU controls. The insulated hold performed
176 solves with two plans and 121 numerical factorizations.

### Joint PDE and GPU qualification

The [second Linux T4 receipt](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-t4-pde.json)
combines `4844d918` with the PDE sources at `5422fd0a`. The installed
base wheel uses the same runtime sources as `8c31c1c3`. The verifier
checked the twelve overlaid Python files against the Mac wheel and the
three manufactured models against the source distribution. No customer
inputs were used.

| Control | cuDSS plans | Factorizations | Solves | Largest absolute difference from CPU |
| --- | ---: | ---: | ---: | ---: |
| First-order implicit Euler | 1 | 4 | 8 | 2.23e-16 |
| Newmark | 1 | 4 | 8 | 7.78e-16 |
| Generalized alpha | 1 | 4 | 8 | 1.73e-15 |
| Mixed vector and scalar diffusion | 1 | 1 | 1 | 3.56e-15 |
| Split fourth-order problem | 1 | 1 | 1 | 1.25e-14 |
| Heterogeneous damped wave including initial acceleration | 2 | 2 | 17 | 8.69e-13 |
| Three nonlinear fields with rejection and restart | 3 | 12 | 12 | 2.23e-16 |
| Taylor–Hood Stokes with a pressure gauge | 1 | 1 | 1 | 7.06e-14 |

The last column rounds up the largest nodal difference within each
manufactured problem. The component-wise errors are in the receipt.
All 11 plans were released. Maximum sparse backward error was below
1.01e-15 over 56 solves. The three uniform controls also passed independent
ODE comparisons. The nonlinear exchange test verified both fields of the
time integrator after rejection, then restored from disk and checked the
integral of all three components against 3. These checks cover the direct
solver on one rank. PETSc assembly, MPI distribution and CUDA support on
other operating systems require separate evidence.

### Next gates

| Priority | Deliverable | Decision rule |
| --- | --- | --- |
| P0 regression | Installed nonlinear restart on NVIDIA | Repeat both passing fresh-process checks when changing the checkpoint, material or sparse solver. Match all histories and require fresh device state. |
| P0 regression | Changing-tangent cost | Maintain the [paired T4 control](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-cudss-paired-t4.json). Six pairs per mesh gave 1.56× and 1.51× on the larger repeated series and at most 3.2% slowdown on changing tangents. Recheck the 1.2× and 5% gates on changes to reduction or factorization. |
| P1 | Complete explicit projects | Compare against the optimized installed CPU route with identical outputs, checkpoints and contact histories. Require two public workloads with at least 1.2× median job speedup after including setup and output before recommending GPU execution. |
| P1 | Repeatable delivery | Reuse the same synthetic controls in the installed verifier and exported notebook. Keep the cloud runner optional. Record hardware, versions and source hashes for each supported OS. Native Windows CUDA remains a separate check. |

## Reuse and device advice

GPU `c117cb73` and PDE `07c45dcf` produced temporary tree `51199d79`.
The [execution guide](gpu_execution.md) explains when a device recommendation
is admissible. The record `evidence/performance/2026-12-27-resident-reuse.json`
contains six paired measurements per control against `fa8d19e2`. Each
measurement includes integration and readback after the first window.
All saved fields matched byte for byte within each backend.

| Hex8 control | NumPy | PyTorch on CPU |
| --- | ---: | ---: |
| 8 cells, three Maxwell branches | 1.18× | 1.22× |
| 64 cells, contiguous elastic and Maxwell regions | 1.12× | 1.11× |
| 64 cells, interleaved material points | 1.08× | 1.10× |
| 512 cells, contiguous regions | 1.05× | 1.03× |
| 1,000 elastic cells | 1.00× | 1.01× |

The elastic control showed no consistent improvement. The larger tensor
case also had overlapping timings. The small cases benefit most from
reusing time-increment coefficients. No time step, material law or
output schedule changed between the paired runs.

After restart, a single motion allocation covered 94 irregular windows
of sliding and fiber damage on the tensor CPU path. Rejected motion
preserved the last accepted state. CPU tests also exercise graph slot
ownership and retry. A physical device must still check capture, address
lifetime and throughput. Use the [installed controls](gpu_phase2.md)
and require matching fields on native Windows with the form supplement.
Keep CPU-only installation and explicit device selection.

### Joint acceptance and release identity

The original snapshot collected 10,787 distinct tests. Serial execution
passed 10,168. Rechecking the skipped node IDs against the installed
wheel confirmed 575 more across native extensions, MPI, MUMPS and
opt-in numerical controls. These include NAFEMS R0016 Test 5H on three
meshes and the periodic single-void and multi-void convergence checks.
Count each MPI test once and only after every rank passes. Keep the
44 remaining skips separate from successes.

An archive without tags skipped the release identity check. With the
actual tag history, the combined tree inherited the published `0.6.1`
identifier and failed that check. Before integration, follow the
[development handoff](../publishing.md) once at the shared release tag.
In a disposable checkout the existing tool produced `0.6.2.dev0` and
changed only four metadata files. The corrected package passed the
identity check and 366 installed tests, with 12 device checks skipped.
The offline poroelastic control reused the existing pack unchanged.
All 5,487 degrees of freedom and 36,375 saved values matched exactly.
These checks concern the isolated development package only.

### Repeat with tag history

GPU `33562db9`, PDE `07c45dcf` and the metadata handoff produced tree
`1ef6566d` in an isolated clone with the published tag. See
`evidence/performance/2026-12-27-gpu-pde-development.json`. The added
replay test and the release identity check both passed. Of 10,788
collected tests, 10,170 passed in serial and 575 more passed on the
installed wheel after matching test IDs. The remaining 43 include
15 hardware checks. No physical CUDA qualification is implied.

The one warning concerns reduced integration in the quadratic NAFEMS
R0027 Test 7 control. The shipped degree-six project with full integration
passed with a maximum component relative L2 stress error of 0.01793%.
In a separate quadratic sensitivity study, reduced integration passed
on all four meshes. With full integration the coarsest
mesh exhausted its increment budget and the other three failed the stress
check. Preserve the warning and the original acceptance criterion.

## Where each responsibility belongs

| Responsibility | Existing starting point | Required behavior |
| --- | --- | --- |
| Eligibility and planning | `src/agentfem/step_providers.py`, `src/agentfem/_gpu_probe.py`, `src/agentfem/platforms.py` | Use the same eligibility decision for preflight and execution. Resolve the actual combination of procedure, operator, material, precision, device, memory and rank count. Report the reason for refusing an unsupported request. |
| Working memory and history | `src/agentfem/state.py`, `src/agentfem/constitutive/_owned_explicit_state.py` | One accepted owner. Private trial buffers, explicit completion and invalidation. An accepted snapshot survives device failure and rejected contact. Preserve checkpoint identity checks. |
| Constitutive response | `src/agentfem/constitutive/_j2_batch.py`, `src/agentfem/constitutive/strain_history.py` | Declare measures, frame, component order, units, history layout, energy and stability requirements. Produce only the requested response, including a consistent tangent for procedures that need it. Share formulas where equivalent. |
| Local calculation and assembly | `src/agentfem/elements/_local_assembly.py`, `src/agentfem/elements/explicit_execution.py` | Elements own kinematics, integration and local forces. Reuse connectivity, signed contributions and stable nodal reduction. Do not expose cell-specific storage to the integrator. |
| Boundary interaction | `src/agentfem/boundary_models/_resident_contact.py`, `src/agentfem/mechanics/_deformable_contact_explicit.py`, `src/agentfem/_q1_swept_separation.py` | Contact is optional. Compose zero, one or several interactions. Preserve surface geometry, recompute current tractions and route uncertain projections to a declared exact path or reject. |
| Procedure and observation | `src/agentfem/time/explicit.py`, `src/agentfem/time/_cuda_step.py`, `src/agentfem/backends/_cudss.py` | The procedure owns ordering, constraints, acceptance and observation times. Capture only eligible windows. Preserve independent controls for implicit material and linear solver acceleration. |

These are responsibilities in existing modules. Extract a common interface
when a second real caller demonstrates what must vary. Keep numerical choices
out of device dispatch. An explicit accelerator request must never silently
change the material, accuracy, solver or execution device.

## Original development sequence

| Work | Depends on | Reviewable delivery | Proof of completion |
| --- | --- | --- | --- |
| P0-1 · Execution decision | Start | Reconcile the branch with a pinned CPU baseline in an isolated tree. Inventory existing selectors, providers and probes. Reuse the installed workflow to expose requested and effective execution. | A CPU-only installation works without optional packages. A missing device, unsupported combination and deliberately broken provider give distinct results. Preflight and run agree. |
| P0-2 · State and buffers | P0-1 | Bind reusable device storage to existing state ownership. Define trial, commit, discard, snapshot and restore boundaries. Count allocations, transfers, repairs and synchronization. | Fail a late trial, then retry from the last accepted state. Restore into reused arrays. Repeated fixed-size windows have bounded live storage. Changed mesh, law or device cannot reuse stale data. |
| P0-3 · Independent operators | P0-1, P0-2 | Separate material update, elemental force, boundary contributions and nodal sum on the existing explicit path. Support a contact-free calculation first. | Swap elastic and J2 response on one mesh. Add and remove contact. Compare shared-node sums with independent scatter-add. No new material or contact branch in the time integrator. |
| P0-4 · Installed vertical test | P0-3 | An unchanged public project enters through Study, Model and Step, then produces normal results, checks and restart files. Include imposed motion, applied loads and reactions. | Run outside the checkout. Check an analytical control, an independent impact control, an interrupted run and a failed window. Read the exact run without re-execution. No private inputs or bespoke runner. |
| P1-1 · Material extension | P0-3 | Reuse the same update boundary for a second history family, with independent state per region. Qualify finite-strain rotation and exceptional-point repair separately. | Loading, unloading, reversal and history onset agree with pointwise references. A failed batch publishes nothing. An unsupported external provider stays on its declared CPU route or is refused. |
| P1-2 · Element extension | P0-3 | Add a second supported element formulation. Start with a compatible law. Connect geometry, internal force, stabilization, mass and stability to the existing reduction. | Check rigid motion, affine patch, distortion, inversion, energy and stable step. No new integrator or public element-specific execution switch. |
| P1-3 · Interaction extension | P0-3 | Add independent triangle and bilinear surface contributions where supported. Exercise changing nearest features, edges, corners and multiple moving tools. | Small exhaustive controls show no missed crossing or false separation. Check action and reaction, moment, work, path history, failure recovery and exceptional-path cost. |
| P1-4 · Implicit acceleration | P0-1, independent | Use the existing `validation/portability/verify_gpu.py` for CPU, device material, device solve and both. | Check analytical reactions, residuals, energy, tangent, Newton convergence, new right-hand sides, changed values and changed sparsity. Measure the whole nonlinear solve. |
| P1-5 · Composition | Relevant P1 rows | Exercise supported combinations through the same public workflow, including multiregion assembly and multiple contributors to one node. | Change one physical choice at a time. Verify the expected observable changes. Reject an invalid combination before advancement. Test joint rollback and disk restart. |
| P2 · Evidence-led expansion | Independent user demand | Select thermal coupling, shells, friction, learned constitutive models, distributed acceleration or other capabilities according to demonstrated reuse and costs. | Name an independent reference, a second use, ownership and the acceptance test before implementation. |

P0-1 through P0-4 define the first bounded opt-in delivery. Each new
combination requires explicit qualification. A material check and a separate element
check do not establish that their combination is supported.

## Acceptance and maintenance

- **Extension test.** A material change stays within material code and its
  registration and tests. An element change stays within element code and
  its registration and tests. A new contribution must not require edits to
  existing materials. Review any exception as an architectural issue.
- **Numerical equivalence.** Freeze tolerances, units and event alignment
  before running. Retain the [current 3D criteria](gpu_execution.md#coupled-three-dimensional-impact-on-shared-nodes)
  for that workload only. Compare analytical or manufactured solutions,
  point histories, forces, moments, energy, onset events and refinement.
  Exercise `validation/portability/verify_explicit_gpu.py`
  separately from full material integration.
- **Failure safety.** Test invalid geometry, stale buffers, insufficient
  device memory, capture failure, failed constitutive updates and failed
  output. Rebuild plans on changed dependencies. Split execution at mandatory
  checks, callbacks, output and checkpoint boundaries. No partial acceptance,
  stale history or duplicated output.
- **Performance.** Compare identical scientific settings and output cadence
  against optimized installed CPU controls on the same host. Record cold and
  warm wall time, peak memory, transfers and repairs. Alternate execution order.
  Separate operator, increment and job timing. Recommend a route only after
  reproducible benefit on independent public workloads. Keep eager execution
  available when replay costs more. Speed does not excuse failed physics.
- **Delivery.** Use [impact-selected CI](../development_testing.md) for CPU
  reference, failure and MPI regression tests. Verify GPU support on actual
  hardware for each claimed installation path. Check fresh install, upgrade,
  missing libraries, CPU-only startup, agent preflight and remote result return.
  Free Colab can qualify synthetic kernels and assembled runs. An operating
  system support claim needs an installed test on that system.
- **Optional field evidence.** Private projects may expose gaps after public
  verification. Reduce a finding to a reusable failing test before changing
  the platform. Keep project inputs, timings and business targets in separate
  reports. Removing any one project must leave development and release gates
  unchanged.

## Review before extending

Start with a failing public control, an independent result and a second
consumer. Reuse the provider, state transaction and comparison scripts.
For new device support, report setup, transfers, observation frequency,
peak memory and a full wall-clock control including normal output. Keep a
CPU-only installation in the test matrix. Reuse the optional PyTorch wheel
job for tensor semantics. Hardware claims require an actual device run.
