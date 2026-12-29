# GPU execution and qualification

The public `model.step(...)` default is `compute="auto"`. A new installation
uses the existing solver. CUDA remains experimental and single-rank. The
normal installation has no new dependency. CPU and CUDA share the J2
update, the assembled weak form and the accepted-state transaction.

The [GPU roadmap](gpu_roadmap.md) tracks remaining work and promotion
criteria separately from the measurements below.

## Nonlinear Step on a Tesla T4

On Linux, the installed wheel at `8c31c1c3` ran two J2 load–unload
cycles with CPU, CUDA material updates, cuDSS solves and both together.
All four modes reproduced the eight accepted increments and the rejected
trial in each cycle. The largest difference in nodal reaction was below
3.32 × 10⁻⁸ N. Assembly, convergence decisions and state commits remained
on the CPU. This verifies the complete implicit workflow with selected
GPU operations, not a GPU-only solver.

For this 12-element control the CPU was faster: 130 versus 287 ms with
both GPU operations, and 145 versus 309 ms for the tabulated law.
These are median solve times over three warm runs, including rollback
and recovery. See `evidence/installed_projects/2026-12-27-062-candidate.md`
for the procedure and `evidence/performance/2026-12-27-062-implicit-t4.json`
for the [PR #257](https://github.com/haoming-luo/agentfem/pull/257) data.

## What runs on this machine?

Use `platforms.compute_report()` for CPU affinity, quota, memory and thread
settings. It does not initialize CUDA. Use `probe_gpu=True` to request the
active CUDA device and free memory. Device visibility alone never authorizes
acceleration. The same inventory appears in the doctor's `execution.compute`.

For a model with primary field `u`, inspect the plan before running it.

```python
from agentfem import step_providers

plan = step_providers.step_capability(model, target=u)
print(plan["compute"])
result = model.step(target=u).solve_result()
print(result.metadata["execution_context"]["compute"])
```

The plan records the requested policy, selected device, operation and reason.
In implicit steps the choice covers the sparse solve only. Assembly, material
updates and outputs retain their existing settings. The built-in providers
participating today are linear statics, backward Euler heat, implicit structural
dynamics, J2 plasticity and implicit power-law creep. Explicit solid dynamics
uses the resident path only when a `time.ResidentExecution()` kernel is supplied.
That kernel also defaults to `device="auto"`. Capture is CUDA-only.

Use `compute="cpu"` for a fixed CPU reference or `compute="gpu"` to require
the accelerated operation. Explicit solver packages and pinned kernel devices
take precedence over auto. A conflicting request fails. Other providers keep
their original implementation. No switch occurs during iteration, no automatic
retry masks a failed solve, and MPI keeps its distributed path.

## Learning from ordinary solves

Use `model.step(...).solve_result()` or a standalone
`problems.linear_system(...).solve_result()`. On a machine with an eligible
NVIDIA stack each request still solves the problem once. No calibration,
downloads or background solves occur. The first two matching requests run
on CPU. The first may include form compilation. Only the repeat sets the
cold-start budget. If eight repeats would total less than one second, auto
keeps using CPU while the optional library is cold (`cold_start_budget`).
Another job loading that library makes the trial eligible again. This
latency policy neither predicts a speedup nor sets a mesh-size cutoff.
A first CUDA trial can still take seconds for a substantial workload.

| Eligible serial FP64 workload | Operation timed on the GPU route | Additional checks |
| --- | --- | --- |
| 3D linear elastic solid | cuDSS direct solve | Displacement, resultant reaction and strain energy |
| 3D small-strain J2, supported batch law | cuDSS Newton corrections, CPU assembly and material update by default | Stress, reaction, plastic strain, PEEQ, increment sequence, iterations and energy history |
| Resident explicit solid, elastic or built-in J2 | Device-resident windows including material update | Displacement, stress, velocity, acceleration, reactions and available state fields |
| Resident Q1 deformable contact with optional regularized sliding | Contact in the same explicit windows | Opening, contact force, tangential force, slip and friction work when present |
| Standalone linear UFL K/F, including mixed unknowns | cuDSS solve of the assembled system | All components of the solution, live form coefficients and prescribed values in the identity |

Step sampling requires a fresh model, one homogeneous material, inspectable
constraints and loads, and default `solve_result()`. Arbitrary callbacks,
restarts, explicit solver settings, exact MPC and multiple ranks stay out.
Independent K/F systems require a complete operator identity. The selected
solver lives on a temporary copy. Original solver options remain unchanged.

A process can remember up to 128 linear operator families. A new load on
the same mesh, operator and constrained DOFs starts with its own CPU answer.
A verified fast sibling can save two warm-ups (`reused_schedule`). The new
load must still pass all three independent pairs. If the fastest GPU time
exceeds the slowest CPU time by more than 25%, the sibling can instead
suppress exploration (`similar_cpu_gain`). No fields, factors, contact
states or plastic histories transfer. A new process does not inherit warm
libraries. Exact records remain available on disk.

In a full sequence, the first CPU and first GPU observations warm each route. For the other
three pairs the order alternates. Timing includes Step selection, lowering,
the solve and result assembly. It excludes model creation, caller delays
and profile bookkeeping. As soon as the slowest measured GPU time times
1.05 reaches the fastest CPU time, exploration stops in favor of CPU.
Otherwise the ninth matching Step (seventh with warm-up reuse) can select
CUDA using all three pairs. A successful auto probe is reused within the
process for that device signature. Every planned GPU use checks the
active device and available memory. A manual probe still runs in full.
Two consecutive subsequent solves that lose the timing margin retire that
preference until the record expires or is cleared. A single slow run
followed by a fast one keeps the preference.
This is a local decision. There is no fixed model-size threshold.

Two staggered quantizations of each FP64 field allow a
compact consistency check. A bin boundary can conservatively disqualify
an otherwise valid speedup. The record contains digests and timings, no
field arrays or project paths. These checks compare implementations and
do not establish the physical correctness of a model.

Inspect `result.metadata["execution_context"]["compute"]` for the selection
and `result.metadata.get("compute_observation")` for the sample status.
A failed solve propagates. Rejected samples block further trials for
that record. Records are local to `compute/observed/` under the AgentFEM
state directory, expire after 30 days and occupy at most 4,096 slots.
Set `AGENTFEM_AUTO_LEARN=0` to ignore these records and stop sampling.
A manual Step profile still takes precedence. Use `compute="cpu"` to pin
a Step, or supply explicit solver options on an independent K/F problem.

## Optional paired calibration

Use explicit calibration for additional providers or custom checks. Build a fresh, equivalent
Step for each call, without a pinned solver. Avoid external side effects and
use separate output locations. In this example `make_elastic_model()` is the
user's normal factory for a model and its displacement field.

```python
from agentfem import platforms

def build(device):
    model, u = make_elastic_model()
    return model.step(target=u, compute=device)

def observe(result):
    return {
        "u": result.field("Displacement").x.array,
        "reaction": result.quantity("reaction_force_resultant"),
        "energy": result.quantity("strain_energy"),
    }

record = platforms.calibrate_compute(build, observe=observe, repeats=3)
print(record["cpu_ms"], record["gpu_ms"], record["selected"])
```

The default calibration executes **eight** fresh solves. It discards one
warm-up pair from timing and alternates CPU/GPU order for three pairs.
Wall time covers construction through `solve_result()`. The caller supplies
the observables and any independent physics checks. All runs must agree on
every observed array (FP64, relative tolerance 1e-9, absolute 1e-10). Choose
observables with appropriate scales and include histories for path-dependent
materials. Timing data cannot validate unobserved fields.

Each model registers its Steps. Each Step keeps a reference to the model
through its execution context. Calibration collects finished trials outside
the timed interval, before checking free memory for the next trial. The
factory and observer should return independent data and release references
to these temporary models. Ordinary solves do not run this collection.

The platform writes a local record atomically only after the checks pass.
It contains timings, fingerprints and memory evidence, without fields, mesh
coordinates or project paths. Records live under the AgentFEM state directory
in `compute/`. Set `AGENTFEM_STATE_HOME` to isolate them. A record expires
after 30 days. Delete it to return to uncalibrated behavior.

Auto prefers the GPU after verification when the slowest GPU
sample times 1.05 is below the fastest CPU sample. A changed mesh, a changed
runtime, less free GPU memory than during calibration or a failed device probe
keeps the CPU route. Timings from another computer or a published crossover
are never installed as defaults. Recalibrate if external callbacks, hidden
operator data or output overrides change the cost of the run.

## Native Windows CUDA acceptance

On a Windows x64 NVIDIA host, use a separate native installation with
the optional CUDA, cuDSS, nvmath-python and CUDA-enabled PyTorch stack.
Run this from the repository root with the target environment's Python.
Use a new output file. The check never installs packages or allocates a VM.

```powershell
python -E -s validation/portability/verify_gpu_transient.py --native-windows --output windows-cuda.json
```

The check requires the installed serial package and loads its precompiled
forms. It rejects WSL, PETSc and CPU-only execution. It checks three static
sizes against SciPy or MUMPS and a 128-increment explicit wave against the
resident CPU path. A pass requires actual cuDSS calls, balanced plan lifetimes,
CUDA Graph replays, independent displacement checks, CPU field agreement
and decisions consistent with the measured timings. A CPU win is valid.
Only synthetic data is used. Recheck the returned JSON on another machine
with `validation.portability.run_colab_gpu.check_windows(report)`.

## Check the four probes independently

Run `agentfem doctor --gpu --json` or
`platforms.runtime_report(probe_gpu=True).summary()`. Look under
`execution.gpu_probes` for `nvidia_cudss`, `j2_cuda`, `resident_explicit_cuda`
and `resident_finite_graph`. The sparse probe
solves a nonsymmetric two-load problem. The material probe checks a
tabulated shear update and a zero-strain state against the scalar law.
The explicit probe imposes affine Tet4 motion and checks the response
and nodal reduction. The finite-strain probe captures both state banks,
reuses the first graph after fiber failure and checks matrix stress and
dissipation against closed forms.

- `passed` means the small FP64 calculation matched the reference.
- `unavailable` identifies a missing prerequisite or unsupported runtime.
- `failed` records a provider or numerical failure. Inspect `reason`.

The default doctor's exit code and `solver_ready` still describe the
required runtime. Check the requested provider explicitly, even when the
command exits successfully. A normal doctor run omits the probes.
No probe selects a solver or changes an environment variable.

## Installed explicit dynamics

For an existing three-dimensional explicit solid model with displacement field
`u`, request resident execution on the same Step. A window keeps nodal arrays,
quadrature histories and active contact work on the selected device until an
observation or checkpoint is due. The window does not change the time step.

A moving support uploads its DOF map once. Each window carries one
displacement, velocity and acceleration per history per increment.
Fixed DOFs share one zero history. The same centered difference rule
drives ordinary and resident execution. Incompatible histories on a
shared DOF reject the window before state changes. The map is rebuilt
from the physical constraints when reopening an existing checkpoint.

Tensor execution keeps one motion buffer for both state banks. A shortened
window updates only the active rows and resets the cursor on the device.
An existing graph may run even a single remaining increment. New storage,
a changed time increment or a rebuilt contact plan requires a new capture.
The counter `motion_allocations` records table allocations, not increments.
The table is scratch space and never holds restart data.

Contact follows the same window boundary. Each interaction projects the
accepted positions once, then projects each new endpoint once. A window of
112 increments therefore needs 113 projections per interaction, down from
224. Every increment still checks the path between the endpoints and
evaluates friction from the movement of the contact surfaces. A graph
reads fixed scratch addresses. Replay, retry and restart all seed them
from the current accepted positions. Checkpoints omit projection scratch.
An independent pair evaluation still computes both endpoints.

An unshifted Maxwell spectrum retains the shear and bulk weights for
the most recent time increment. The cache belongs to one material plan.
It contains no strain, stress or accepted history. During [CUDA graph
capture](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
the graph computes its own weights so a later change of time increment
cannot invalidate a captured pointer. Contiguous material regions use
views. Other regions keep their exact input ordering. Without contact,
element forces go straight to the same ordered nodal reduction.

At intermediate windows without observers the host receives the nodal
displacement, velocity, acceleration and residual. The device checks the
remaining fields for finite values. An output, callback, checkpoint or
requested stop reads the full station. If the next window fails, the last
accepted station still has its complete stress and history. The measurement
`deferred_bytes` counts field bytes left on the device at quiet windows.
`output_bytes` counts actual readbacks, including recovery. Neither
counter measures time on the PCIe bus.

```python
from agentfem import step_providers, time

options = dict(
    dt=dt, steps=count, save_every=64, progress=False,
    execution_kernel=time.ResidentExecution(device="cuda", window=64, capture=True),
)
info = step_providers.step_capability(model, target=u, options=options)
if not info["ready"]:
    raise ValueError(info["readiness_issues"])
result = model.step(target=u, **options).solve_result(output="fields.xdmf")
run = result.metadata["resident_execution"]
print(run["executed_device"], run["completed"], run["measurements"])
```

Use `time.ResidentExecution()` for the NumPy reference, or omit
`execution_kernel` to keep the ordinary solver. Setting `device="cuda"`
alone uses eager FP64 tensors. Graph replay also needs `capture=True`.
Capability inspection checks the request and prepares a host plan without
advancing the model. Allocation and capture can still fail at execution.
An explicit device request never authorizes a fallback.

| Input | Qualified scope |
| --- | --- |
| Discretization | Single rank, continuous Tet4 or full-integration Hex8, small or finite strain, lumped mass, fixed mesh and fixed positive time increment below the reported limit |
| State and materials | Start from zero displacement with optional initial velocity. Positive density is required. Use isotropic elasticity, linear or tabulated isotropic J2 hardening, or unshifted generalized Maxwell for small strain. Use [Neo-Hookean, matrix or fiber damage](resident_materials.md) for finite strain. Regions must partition the cells exactly once. |
| Actions | Constant loads, fixed DOFs and prescribed displacements with serializable amplitudes starting at zero |
| Contact | Optional open bilinear Hex8 deformable surface pairs. Supply a positive `contact_motion_limit` within half the search radius. [Regularized sliding](resident_contact.md) uses `friction` and `slip_speed`. The lower-level triangle and moving-tool tests exercise additional operator combinations. |
| Recovery | Restore a compatible serial checkpoint with the same mesh and local ordering. Transfer saved results to other systems for inspection. This does not qualify redistribution of a running computation. |

With `adaptive_search=True`, the host can rebuild candidates at accepted
multiples of the window length. The device computes contact forces at every
increment. The search anchor and window length must match on restart.
An inserted checkpoint between two stations does not move either station.
Changing contact geometry invalidates captured work.

Use `time.recommend_resident(cpu_report, cuda_report, measurements=...)`
to compare two resident paths. Run at least three fresh Steps per path in
one Python process. After checking the fields, supply each result's
`resident_execution` as `execution`, elapsed `wall_ms` including setup and
output, and `verified=True`. Supply CUDA `peak_bytes` and the current
`free_bytes`. Keep the first invocation separate from these warm timings.
The planner checks trial IDs, process and thread settings, device ordinal,
observation schedule and actual replay. It does not track hosts or compare
work inside callbacks. Recalibrate after moving a project or changing the
environment. Overlapping time ranges retain the CPU recommendation.
The installed wave control also measures the ordinary solver and reports
eager and captured comparisons separately. Advice never changes execution.

The stability estimate is a preflight bound. An ambiguous closest point,
uncertified swept gap or exceeded motion allowance can reject an entire
window. A first touch within floating-point roundoff is admitted only after
checking the swept path. This check leaves physical gaps and forces unchanged.
The trial bank, accepted bank and checkpoint identity are distinct.
`state_budget_bytes` limits both state banks together. It excludes graph
pools, temporary workspace and output buffers. A callback or observation can
shorten a window. The metadata records actual work.

A rejected trial or failed observation rolls back the unpublished window.
Scheduled checkpoint I/O and frame writes follow acceptance. If storage
fails, the caller gets the error and the accepted in-memory state remains
available. Resume from the most recent **verified** checkpoint on disk or
continue the live Step with a fresh output path. A failed checkpoint can
leave disk behind memory. A failed frame can leave the checkpoint ahead of
the last frame. Never infer a restart station from the frame count.

The result includes `RF` with nodal inertia, Cauchy stress `S` and
`STATE_*` histories. Finite strain adds `F`, `PK1` and `SENER` at quadrature
points. Contact exposes gap `COPEN` and force `CF`. For sliding inspect
`CFT`, `CSLIP_INC` and accumulated `CFRIC_WORK` per secondary query. For multiple regions, `STATE_R0_POINT_IDS` and its
peers map local histories back to the flattened cell-major order of `S`.
These in-memory fields complement the XDMF displacement, displacement
magnitude, velocity and acceleration frames.

### Reproduce the installed controls

From an independent directory, set `V` to the absolute path of
`validation/portability` in the matching checkout. Use the installed Python
and new output paths. The first command needs only the normal CPU runtime.
The CUDA controls need a compatible PyTorch installation. The combined
implicit test also needs cuDSS and nvmath-python.

```bash
python "$V/verify_resident_project.py" --output cpu-reference
python "$V/verify_resident_project.py" --device cuda --capture --output gpu-check
python "$V/verify_resident_project.py" --read gpu-check
python "$V/verify_resident_project.py" --reference cpu-reference --output transferred
python "$V/verify_resident_wave.py" --device cuda --output wave.json
python "$V/verify_gpu.py" --device cuda --cells 6 --points 32769 --repeats 3 --output implicit.json
```

Use `--read` on a copied directory for an offline integrity check. Use
`--reference` to compare a new execution with a sealed control from a host
that ran the ordinary FE solver. It checks fields by physical coordinate
and rejects a comparison chained from another transferred reference.
The three controls cover elastic motion, plastic history and contact.
Each interrupts at increment 13 of 24 and checks exact continuation.
The installed T4 run matched the CPU states within 6.67e-16. The largest
force and energy imbalances were 3.56e-15 N and 1.19e-17 J or less.

### Installed timing on one Tesla T4

These are the first installed measurements. Compare new builds with their
own controls in the [second-stage review](gpu_phase2.md).

These Linux x86-64 results use one CPU thread and FP64. The axial mode
test includes mesh generation, construction, 128 increments, three XDMF
frames and result extraction. It excludes interpreter startup, imports and
the later checks. The table reports medians of three alternating trials
after one warm-up for each path. Times are in milliseconds.

| Hex8 cells | Ordinary CPU | Resident CPU | CUDA Graph | Speedup over faster CPU |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 374.27 | 148.29 | 166.47 | 0.89× |
| 8,192 | 8,086.23 | 3,874.46 | 1,025.75 | 3.78× |

On the larger mesh, replay was 7.88× faster than the ordinary solver.
The largest displacement difference from ordinary FE was 1.22e-19 m.
That measures implementation agreement. The normalized amplitude error
against the continuum solution was 7.59e-5. Independent mesh and time
refinements test the expected second-order convergence.

The same wheel exercised eight-increment implicit J2 histories with CPU,
GPU material only, GPU linear solve only and both, plus thermal creep and
rejected updates. The small linear-hardening cycle took 126.30 ms on CPU
and 369.96 ms with both GPU options, including independent verification.
Excluding analytical and finite-difference checks, the corresponding
medians were 119.17 and 363.15 ms. A separate batch of 32,769 compact
tangents improved from 33.46 to 17.72 ms. The 2× linear solve and 5× material
targets were missed. Keep explicit selection and time the actual workload.

### Separate contact and assembly timing

A synthetic Tet4 test includes setup, upload, 112 increments and return of
fields and contact histories. It excludes XDMF and the public project layer.
The CPU reference is the faster of NumPy and one-thread tensor execution.
The same warm-up and alternating repeat rule applies.

| Tet4 cells | Contact queries | NumPy ms | Tensor CPU ms | Eager CUDA ms | Graph ms | Speedup | Max absolute difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,180 | 144 | 1474.61 | 1222.28 | 1370.45 | 423.86 | 2.88x | 3.91e-15 |
| 37,452 | 1,600 | 8289.04 | 9222.68 | 1393.78 | 684.04 | 12.12x | 2.14e-14 |
| 96,780 | 4,096 | 20777.04 | 22101.04 | 1598.16 | 1242.48 | 16.72x | 3.09e-14 |

At 96,780 cells the extra peak tracked by PyTorch during replay was
128.2 MiB. GPU histories matched eager execution exactly. The largest
absolute force-history difference from NumPy was 3.09e-14. These timings
apply only to this operator test. Use the installed measurement above for
a workflow that writes results.

### Cross-platform results

The same three small projects ran on macOS arm64 and in a Linux arm64
container. We compared Mac results with four runs covering direct Linux,
both transfer directions and a serial no-JIT emulation. The 192 field
arrays (three projects × four frames × four fields × four comparisons)
agreed exactly after matching coordinates and checking connectivity.
For the T4, 28 scalar physical outputs matched the Mac within 2.11e-15
in their respective SI units. No T4 field files were transferred.

Across both J2 laws, the Mac and Linux CPU solutions and the four T4-host
variants agreed on every Newton iteration count. The largest discrepancies
in reaction and internal energy were below 3.92e-8 N and 3.64e-12 J.
On macOS, the ordinary wave solution matched the pre-change wheel exactly
on both meshes, including the isolated integration with `3a834ec9`.

The raw records and comparison summary are under `evidence/performance/`:

- `2026-12-26-resident-cross.json` identifies the CPU wheels, source trees,
  comparison routes and maximum differences by field and observable.

- `2026-12-26-installed-t4.json` and `2026-12-26-wave-t4.json` share the same
  wheel digest. The first pins the base, patch, modified files and controls.
  The second pins the wave driver and the shared field comparator.
  These T4 measurements precede the host-only publication ordering fix.
  The three storage failure paths are separate CPU regressions.
- `2026-12-26-resident-solid-t4.json` and `2026-12-26-operators-t4.json`
  pin their own source bundles. They predate the installed first-touch
  and captured-constraint fixes. Generate independent operator notebooks
  with `export_impact_notebook.py --solid solid.ipynb` or
  `export_impact_notebook.py --operators operators.ipynb`.

These controls use public, synthetic inputs. They do not establish Windows
CUDA compatibility, multi-GPU scaling, finite-strain damage acceleration
or a performance guarantee for user projects.


## Implicit execution

- Use `lu = solvers.direct_solver(package="nvidia_cudss")` as the linear
  step's `solver_options`, or `solvers.newton(linear_solver=lu)` in procedures
  that use the shared Newton correction. The reduced real FP64 CSR matrix
  goes to [NVIDIA DirectSolver](https://docs.nvidia.com/cuda/nvmath-python/latest/host-apis/sparse/generated/nvmath.sparse.advanced.DirectSolver.html).
  Assembly, constraints, reactions and equilibrium checks stay on the host.
  For a general nonlinear residual, including implicit Euler, select
  `solvers.newton(linear_solver=lu)` on the problem. A PETSc installation
  retains JIT assembly and uses AgentFEM's direct Newton corrections.
  A runtime without JIT needs a matching precompiled weak form. Raw
  PETSc KSP and SNES options cannot select the cuDSS adapter.
  Fixed operators can reuse factors for new loads. A known block of loads
  uses one column-major solve. Each load column is checked equation by
  equation against `max(sum(abs(A[i,:])) * max(abs(x)), abs(b[i]))`.
  A large value of an unrelated field can also hide a lost component.
  For suspect equations we compare the residual with `|A| |x| + |b|`,
  following the componentwise scale in
  [LAPACK DGERFS](https://www.netlib.org/lapack/explore-html/df/d32/dgerfs_8f_source.html).
  Homogeneous rows allow roundoff at eight machine epsilons of the row scale.
  On a component failure the solver reuses its factors for one correction
  and checks the rounded result against the original load. A persistent
  error closes the plan. The `refinements` counter is a subset of `solves`.
  The algebra check cannot establish a correct weak form or physical units.
  Check each field separately against an independent reference.
  A procedure may retain symbolic analysis and device buffers across
  accepted Newton increments when CSR row offsets, column indices and
  index types match.
  The shared Newton correction retains the last successful numerical
  factors only when the free DOF mask, full CSR structure and reduced
  FP64 operator match exactly. An entry changing by one ULP in the
  reduced operator triggers a new factorization and pivot check. Changes
  confined to prescribed rows or columns still enter the new lifted RHS.
  Every solve retains the residual check. Explicit calls to `refactor`
  recompute the factors by default. A changed graph or free DOF mask
  forces a new plan. The owning procedure releases the
  plan on rejection or exit. See [material execution](material_execution.md).
  Coupled creep can use the same solver for thermal and mechanical
  systems. The creep material update stays on the CPU. Procedures that
  require a raw PETSc KSP cannot use this package. Distributed GPU solves
  are outside this scope.
- Set `AGENTFEM_J2_DEVICE=cuda` before a run to request FP64 batch integration
  of the 3D small-strain J2 law with linear or tabulated isotropic hardening.
  The default is `cpu`. NumPy and PyTorch share the return mapping and the
  existing state transaction owns commit and rollback. For tabulated laws,
  search the monotone values `Y(p) + 3 G p` for `q_trial + 3 G p_old`,
  then solve on that interval. This handles multiple crossings, the right
  tangent at a knot, and the requested constant or linear extrapolation.
  Custom subclasses retain their scalar CPU update. Explicit CUDA requests
  reject unsupported J2 laws, including combined hardening.
- These controls are independent. Omit both for the normal CPU workflow.
  Finite-strain laws, creep, damage and other material models keep their
  existing execution paths. The synthetic neural material exercises the
  existing user-material API in validation only.

## What stays compact

The single-rank, homogeneous small-strain J2 solver stores eight FP64
coefficients at each quadrature point. For a symmetric strain increment
$D$, the exact tangent action is

$$
C:D = K\,\mathrm{tr}(D) I + a\,\mathrm{dev}(D) - b(n:D)n .
$$

$K$ is a live bulk modulus shared across the mesh. The first six entries
are the trial stress deviator divided by its von Mises stress $q$, in
tensor order 11, 22, 33, 23, 13, 12. Double contraction includes both
off-diagonal entries. With shear modulus $G$, plastic increment $\Delta p$
and the terminal hardening slope $H$,

$$
a=2G(1-3G\Delta p/q),\qquad
b=9G^2[1/(3G+H)-\Delta p/q].
$$

Elastic points use $n=0$, $a=2G$, $b=0$, including hydrostatic loading.
Assembly and rejected-attempt snapshots use the factors. Reading
`state.tangent.values` reconstructs DDSDDE on demand. Explicitly requesting
`state.tangent.function` keeps a live dense field for external forms and
incurs its storage and refresh costs.

The same UFL expression builds the Tet4 and Hex8 installed kernels. An
older valid pack without that optimization binds the existing dense
signature. Invalid manifests, incompatible binaries and missing required
kernels still fail. Multi-rank jobs use the original dense field because
DOLFINx vector creation is collective even when only one rank reads it.
Regional maps, subclasses, combined hardening and standalone material
states also keep their original representations. The standalone CUDA
adapter can still send 36 symmetric entries for a dense result.

## Device ownership and failure recovery

A solver state owns one bounded workspace. Constants, strain staging,
history and output buffers are reused across trials. Each tile returns
one packed block containing stress, tangent factors, plastic strain,
equivalent plastic strain and increment. These are 28 doubles per point.
The copy completes before host checks or publication. Only the host
transaction can commit a trial or restore a checkpoint.

The default tile is 32,768 points. Accepted history up to 64 MiB per
workspace is mirrored on the device. Larger histories stream by tile.
The mirror is compared to the current host values on every trial, even
after restoring into the same arrays. A partial upload invalidates the
mirror before copying begins. Shape, law and device changes require new
buffers. There is no global device cache. The counters in `device_transfers`
cover array payloads, excluding setup constants, temporary allocations
and driver traffic.

For a batch that fits in one tile and within the same host budget, the
workspace keeps a private copy of the last checked trial history. If every
field requested by the next call matches it bit for bit, changed fields
move directly from the result packet into the device history. The host
still chooses the accepted history. A changed value, including a signed
zero, prevents promotion. Partial or failed updates cannot promote a trial.

For a sparse correction the free-DOF mask and the full CSR stencil must
match before reusing the reduction. This also proves the reduced index
order. Only owned canonical FP64 operands with the planned layout use
the nvmath fast reset. Drivers without it keep the checked reset. Changed
coefficients require refactorization. Singular pivots, nonfinite values
and residual failures retain the same rejection rules.

Explicit FP64 readback writes directly into the final independent NumPy
array. The transfer completes before validation or publication. This removes
one host copy per FP64 field without retaining pinned memory. Device-to-host
payload and the observation schedule are unchanged.

## Reproduce the installed Step comparison on Colab

Use a separate developer environment with the
[official Colab CLI](https://github.com/googlecolab/google-colab-cli)
(`google-colab-cli==0.8.1` for this run). Check `colab usage` after signing
in. The normal AgentFEM installation needs none of these tools. The worker
targets a free Linux T4 with CUDA 13 PyTorch. It builds a wheel from a fixed
public revision, verifies the installed import and runs the existing
qualification programs. All dependencies go into a temporary directory.

```bash
V=validation/portability
REV=1701e27df560f3f9278a488e47b0fcf99be3aac3
curl -fL "https://codeload.github.com/haoming-luo/agentfem/tar.gz/$REV" -o base.tar.gz
python "$V/run_colab_gpu.py" --revision "$REV" --archive base.tar.gz --output preview
```

Review `preview/qualify.py`. This default preview is local. The generated
worker includes the synthetic `verify_gpu_restart.py` control. To reproduce
the four-operator comparison in Bash, prepare a second preview.

```bash
comparison=(
  --compare src/agentfem/backends/_cudss.py
  --compare src/agentfem/constitutive/_device_batch.py
  --compare src/agentfem/constitutive/_j2_batch.py
  --compare src/agentfem/time/_resident_state.py
)
python "$V/run_colab_gpu.py" --revision "$REV" --archive base.tar.gz \
  "${comparison[@]}" --output paired-preview
```

The worker checks the original installed files before applying those
sources to a separate copy. Only the generated worker and explicitly
supplied Python sources leave the checkout. The worker fetches the public
archive independently and checks its SHA-256. Omit the comparison flags
for an unchanged release candidate by setting `comparison=()`.

```bash
python "$V/run_colab_gpu.py" --revision "$REV" --archive base.tar.gz \
  "${comparison[@]}" --output receipt --run
```

Use `--dispatch-only --learn` on a revision containing automatic sampling
to run just the four serial controls. With an older comparison base,
apply the reviewed sources with `--compare` and add `--candidate-only`.
The controller checks the full device sequence, including warm-up,
the first point of timing overlap and the independent decision.
Add `--extended` to include the nonlinear, mixed, plastic, sliding and
changed-load controls before the four size controls. If a cold library
would be deferred, the harness records that CPU solve, explicitly probes
the library, and checks the warm path independently. The probe duration
appears in `qualification_probe_ms` and earns no timed sample. Only the
acceptance harness forces such a probe.

The restart control runs two processes in the same temporary installation.
The first writes a checkpoint after increment five and a rejected trial,
then completes the calculation. The second reopens it, checks the saved
station and finishes the three remaining increments with new factors.
Every restored station is checked against displacement, nodal reactions,
stress, both plastic strain fields and internal energy. To run this part
alone, use an unused directory and replace `cpu` with `cuda` for the T4.

```bash
python "$V/verify_gpu_restart.py" write --device cpu --directory restart
python "$V/verify_gpu_restart.py" read --device cpu --directory restart
```

`--run` uses one `colab run` invocation only when the CLI reports zero
balance, zero usage rate and no active assignment. A changed usage format
stops the request. The controller disables assignment retries. It never
takes over an existing notebook. `--implicit-only` skips the explicit runs.
For a failed or interrupted comparison, `--candidate-only` requires the
reviewed source flags, keeps each CPU control and skips the unmodified
wheel run. Its receipt cannot be used as a paired timing.
Keep the generated worker, log and `report.json` together. A partial log
does not qualify a revision. Require a successful exit, complete digest,
matching sources, actual devices, accepted and rejected iterations and
verified wave timings. No simulation inputs or account credentials belong
in a checked-in receipt.

For a build with automatic dispatch, `--dispatch-only` runs three elastic
cubes and a 128-increment wave. Use it on its own or with an audited
`--candidate-only` overlay. It skips unrelated restart, scaling and PDE
controls. Each line beginning with `AFM_DISPATCH` records one completed
workload. The controller checks the final receipt against the actual sparse
solver and plan lifetime or the explicit windows and graph replays. A valid
CPU decision can pass the numerical checks. Claim GPU acceptance only for
rows with a verified GPU decision and device calls.

The [T4 evidence](https://github.com/haoming-luo/agentfem/blob/154a3018e54cc00117cf9d5f0cd48b904480fd94/evidence/performance/2026-12-27-colab-step-t4.json)
uses separate kernels on the existing test VM through the CLI runtime
client. The installed comparisons record the implicit changes and two
rejected explicit variants. See `explicit_contact.direct` for the final
readback comparison. The separate restart run lost its connection after
the baseline. A new single-candidate request returned HTTP 503 before
allocation. Neither counts as a completed candidate run.

### Scaling and plan lifetime

Run the same controls locally from the installed package. Use a single
rank and record the BLAS thread count. The graph probe takes four assembled
J2 tangents from each mesh and compares 24 reductions, with two warm-up
pairs and eight timed pairs. It requires matching offsets, columns and
values byte for byte. The scale probe includes assembly and solution.

```bash
python "$V/verify_gpu_graph.py" --output host-graph.json
python "$V/verify_gpu_scale.py" --device cpu --output cpu.json
```

On a CUDA machine, use `--device cuda` to measure all paths in the same
process for each physics family. The linear control includes model creation
through result extraction. Cyclic J2 includes all eight load stations and
history extraction. The explicit wave includes 128 increments and output.
Nonlinear checks also compare seven continuous material histories against
eight separate CPU solves per history.

For one disposable T4, add `--scale` to the reviewed preview and execution
commands. The worker receives the synthetic validation files in
`SCALE_FILES`. It emits the full qualification receipt before the three
optional sweeps. Each sweep uses the candidate if a comparison is supplied.
The controller checks the job, wheel and validation source hashes, devices,
mesh sizes and repeat counts. `--candidate-only` still compares CPU and
GPU on that candidate. Comparing two revisions requires both runs.

The [Linux T4 record](gpu_roadmap.md#which-problems-pay-for-the-gpu-setup)
includes all 294 runs across the three families, including warm-ups.
For cyclic plasticity, time CPU material plus cuDSS separately from
CUDA material plus cuDSS. At 5,214 free DOFs the combined path was
faster by median time. At 8,801 the solve-only path was faster.
Changing the material provider and the linear solver together can hide
this difference.

Read `brackets` in `wave.json`, `implicit.json` and `linear.json`.
After the warm-up a winner must lead by more than 5% in all six pairs.
The two sizes bound an observed reversal. Intermediate mixed results stay
in the raw samples. An empty list establishes no transition. Keep
solve-only and combined material plus solver results separate. Use
`setup_ms` and `analysis_ms` as parts of `plan_ms`, and `reset_rhs_ms`
as part of `solve_ms`. The byte counters measure host operands.
Only a device trace can establish actual interconnect traffic.

### Changing operators and joint PDE controls

With `refresh_each_step`, linear first-order and implicit dynamic problems
assemble the operator, constraints and load at each increment. A single
run may retain a cuDSS analysis. A new reduced graph triggers planning.
Only identical FP64 entries on a matching graph allow numeric reuse.
A failed run, a partial return or completion releases the borrowed plan.
With `reuse`, changing a coefficient field or moving mesh coordinates
invalidates a prepared serial matrix. Changing the RHS alone remains valid.

Run `python "$V/verify_gpu_transient.py" --output refreshed.json` on an
installed CUDA build with PETSc/MUMPS as the independent CPU reference.
Euler, Newmark and generalized alpha each use eight loads and four
successive operators. Compare with the uniform-field ODE and require
one analysis, four factorizations and four exact hits per method.

Add `--pde` on the joint 0.6.2 build to reuse the PDE suite's mixed
diffusion, split fourth-order, Stokes, damped wave and nonlinear
three-field controls. The last control rejects a trial, checks both
accepted fields, saves, recreates the model and resumes. Check the
integral of the three fields and every component against the continuous
CPU run. The Colab runner accepts the same flag with `--implicit-only`
to avoid repeating the explicit sweep. Keep the three public PDE control
files from the selected base revision. Include both teams' changes in
the staged source tree before preparing comparison overlays.

## Run on a borrowed NVIDIA workstation

Use an isolated installation of this branch on Linux. Test native
Windows separately. Use a compatible NVIDIA driver, CUDA-enabled PyTorch, nvmath-python
with its CUDA dependencies and [cuDSS](https://docs.nvidia.com/cuda/cudss/latest/index.html).
These packages are optional and must match the host's CUDA stack. Keep
the candidate's usual DOLFINx environment. Run one process with one
visible GPU. No cluster account, training data or customer files are needed.
Record the commit, driver version, device and solver versions with each run.
Check the imported module path in the JSON before accepting results.

From the repository root, use fresh output filenames. Start small to check
the installation before increasing the matrix size.

```sh
python validation/portability/verify_gpu.py --device cpu --output cpu.json
python validation/portability/verify_gpu.py --device cuda --cells 6 --points 32768 --repeats 5 --output gpu-smoke.json
python validation/portability/verify_gpu.py --device cuda --cells 16 --points 131072 --repeats 9 --output gpu-scale.json
```

- Verify a nonsymmetric block solve, a new RHS, changed values on the same
  graph and a different graph with unchanged nonzero count. For a
  hexahedral unit cube compare displacements, reaction and strain energy
  with uniform tension and the normal CPU path.
- Compare `sparse_corrections` (24 changing tangents) with `sparse_repeated`
  (four tangents, six successive signed loads each). The second control
  compares symbolic reuse alone with exact factor reuse. It requires 24
  solves, four factorizations and 20 numeric hits. Count corrections as
  `factorizations + numeric_reuses`. The `reuses` counter records symbolic
  hits that performed a numeric factorization. Refinement may require extra solves.
- `sparse_tension` compares the same two reuse policies on a plane-stress
  rectangle. A roller supports the left edge and one corner fixes vertical
  translation. Under signed right traction `s`, compare with
  `u = (s/E) (x, -nu y)`, axial support resultant `-s A` and strain energy
  `s² V / (2 E)`. Require displacement error below 1e-12 m, relative force,
  energy and free residual errors below 1e-9. Both series use 24 loads.
  The changing series must have zero numeric hits. The repeated series
  must have 20. The default mesh has 636 free DOFs. Use `n=24` or `n=48`
  in `verify_gpu_operators.sparse_tension` for larger tests.
- `factor_invalidation` records the driver class and exercises a changed RHS,
  an entry outside the free block, a one-ULP change inside it, a changed
  constraint mask and a failed matrix update. The last test requires the
  plan to reject a subsequent solve.
- Compare mixed elastic/plastic points including a prior state, all stress
  and tangent components, plastic strain and increments. Check a synthetic
  energy network against its CPU evaluation and a finite-difference tangent.
  The neural batch is capped at 32,768 points.
- Check both linear and tabulated hardening against scalar point updates.
  For both laws, verify eight loading, unloading and reloading increments,
  an intentional rejection and state restoration against the independent
  uniaxial reference.
  Compare four runs of the same case. Vary the material and linear solver
  independently (CPU, CUDA material only, cuDSS only, both). The cycle
  timer includes the rejection and verification. Check every history.
- `factored` and `factored_table` measure the packed path. Both expand
  and check all tangent entries outside timing. Include a partial tile,
  for example 65,537 points. Inspect the first call, warm samples, buffer
  allocations, history hits and measured PyTorch peak allocation.
  The PyTorch allocator does not account for cuDSS or total device memory.
- Run the insulated creep specimen through eight intervals. Verify rejected
  trials restore both fields, then compare temperatures with an independent
  scalar heat-balance root. Check creep strain, reactions and energy histories.
- The script refuses optimized Python, reused report filenames and unavailable
  hardware. Only a completed CUDA run sets `nvidia_verified`. A simulated
  driver in unit tests exercises integration and failure paths only.

The first call is warm-up. Subsequent timings alternate order and include
host transfers. The linear timer starts with mesh creation and ends with
host results. The material timers measure batch updates only. Speed goals
(2x linear, 5x material) are independent JSON fields for each workload.
Preserve the samples even when the GPU is slower. Repeat on both target
operating systems before changing any defaults.

## Apple M5 development evidence

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python validation/portability/verify_gpu.py --device mps --repeats 9 --output metal.json
```

The installed candidate ran the FEM reference on CPU. MPS was limited
to exploratory FP32 constitutive calculations. At 32,768 points the
256-feature synthetic energy network took 15.99 ms on CPU and 11.08 ms
on MPS (median of nine, both FP32, including stress and tangent). The
J2 expression took 13.04 ms on MPS versus 11.66 ms on CPU at different
precisions. No production MPS dispatch is enabled.

In a separate FP64 CPU benchmark, the nonuniform bending fixture in
`tests/test_p1_platform.py` used 96 tetrahedra, 384 integration points and
eight increments. Median model creation through solve dropped from 781.64 ms
at baseline `9c358c31` to 82.11 ms with the installed batch implementation
(9.52x). This comparison used A/B/B/A process order, one warm-up and four
timed runs per process, with OMP and OpenBLAS thread counts set to one.
Newton iteration counts matched. Maximum absolute differences were
4.34e-18 for displacement, 1.05e-12 or less for stress, and 6.51e-19
or less for equivalent plastic strain. This is a single CPU workload.
The bending fixture still needs its own NVIDIA run. The T4 results below
cover an explicit impact test.

### Tabulated hardening on the same bending fixture

A second installed-wheel comparison used `40e4ae4d` as the baseline. It
already includes linear-hardening batching. The table used the same elastic
constants and the following seven pairs of equivalent plastic strain and
yield stress in MPa, with constant extrapolation.

```python
constitutive.TabulatedIsotropicHardening(
    (0., .0001, .0005, .001, .002, .003, .006),
    (200., 204., 209., 216., 220., 222., 232.),
)
```

The M5 ran one warm-up per process in A/B/B/A order with one math-library
thread. Times are medians for model construction through solve and history
extraction. No visualization or file output was timed.

| FP64 CPU workflow | Before | After | Timed runs per build |
| --- | ---: | ---: | ---: |
| Tabulated J2 | 901.70 ms | 85.51 ms | 8 |
| Linear J2 control | 83.47 ms | 83.18 ms | 12 |

For the tabulated law, all eight Newton iteration counts matched. Maximum
absolute differences were below 9e-19 for displacement, 4.7e-13 MPa for
stress and 1e-18 for equivalent plastic strain. The isolated 8,193-point
table update took 421.96 ms before and 3.29 ms after (ten samples each).
The full solve includes assembly and equilibrium iterations. These timings
describe CPU execution only.

### Factored tangent compared with the batched baseline

The same table and eight-increment bending test were repeated against
`052818fe`, which already includes the batched CPU return. These are
end-to-end CPU medians in milliseconds, using the protocol above. Each
build ran 18 timed solves on the small mesh and 14 on each larger mesh.
The Linux x86-64 container ran under emulation on the same Mac during
a separate compilation job. Compare builds within each environment only.

| Mesh | Points | Mac M5 dense → factored | Linux container dense → factored |
| --- | ---: | ---: | ---: |
| 96 Tet4 | 384 | 85.4 → 80.0 | 70.2 → 68.7 |
| 768 Tet4 | 3,072 | 280.2 → 218.0 | 361.4 → 277.6 |
| 128 Hex8 | 1,024 | 223.6 → 202.5 | 282.9 → 235.1 |

The Newton iteration sequence was identical for each pair. Mean process
peak RSS on the Mac fell from 225.8 to 178.6 MiB across the two processes
per build.

An independent eight-case cyclic suite compared Tet4 and Hex8, force and
displacement control, and both hardening laws. Every run rejected one
trial, verified restoration, then completed its eight increments. The
installed Mac pack in no-JIT mode matched its JIT control across 531
kernel signatures and 307,618 scalar responses. Native Windows and NVIDIA
execution of this cyclic suite still require hardware qualification.

A separate Mac test refined the axisymmetric tension specimen in
`test_tabulated_j2_axisym.py` to 32 × 32 quadrilaterals (4,096 points).
The dense baseline initially missed the transverse stress check at this
resolution. Both versions therefore used tighter Newton tolerances
(absolute and relative 1e-12) and unchanged analytical checks. Both
matched the scalar solution and the same eight iteration counts. Median
time per solve including model construction and history extraction fell
from 499.5 to 405.2 ms (12 timed solves each).

## Explicit J2, time integration and contact

The explicit composite tetrahedron uses the same batched return mapping
as the implicit J2 path. For the built-in linear and tabulated laws,
the elastic stability check needs only a two-mode eigenproblem and the
four remaining deviatoric eigenvalues. The two modes span the volumetric
direction and the deviatoric part of the trial stress direction. Keep
the computed trace, including roundoff. This tests the same bounds as
the full elastic-normalized 6 × 6 tangent without constructing it at
every point. A custom provider or envelope retains the general check.

The default remains NumPy. With `AGENTFEM_J2_DEVICE=cuda`, the installed
explicit material uses the single-rank device workspace above. The host
checks stability and dissipation and assembles the element forces. A
trial cannot publish history until it commits. Rollback uses detached
arrays in memory and the checkpoint on disk keeps its existing schema.

For deformable Q1 contact, the assembler consumes tractions and potential
directly from the same penalty law used by public result queries. It
still projects onto the current surface and checks the path at each
increment. A previous surface coordinate can certify proximity on the
updated patch. It cannot supply a cached pressure or skip a collision.

Two checks cover different boundaries. Run from a checkout with the
candidate installed. Use fresh paths for the JSON reports.

```sh
python -m pytest -q -o pythonpath= tests/test_composite_tet_material.py -k explicit_batched
python validation/portability/verify_coupled_explicit.py --device cpu --output impact-cpu.json
```

On an NVIDIA host with CUDA-enabled PyTorch, repeat with the device
explicitly selected. The first command uses POSIX environment syntax.

```sh
AGENTFEM_J2_DEVICE=cuda python -m pytest -q -o pythonpath= tests/test_composite_tet_material.py -k explicit_batched
python validation/portability/verify_coupled_explicit.py --device cuda --output impact-cuda.json
```

- The element test compares loading, reversal, rejection and retry to
  the scalar law on the CPU. A CUDA run must reuse its allocation and
  accepted history, and return every completed trial.
- The second command exercises the shared FP64 kernels on 1,025 bars
  with eight cells each. The tensor version holds motion, plastic history,
  bond damage and plane contact on the device for 224 increments. It includes
  setup and final readback in timing. Compare against a scalar Verlet
  trajectory and NumPy, require matching contact activity, check impulse
  balance and require release. `--device torch-cpu` exercises tensor
  arithmetic without qualifying an NVIDIA device.

### Reproduce the FP64 impact test on a free GPU

From the checkout, run `python validation/portability/export_impact_notebook.py impact.ipynb`.
This packages a fixed list of Python sources and the same validation driver.
Review the notebook before uploading it. In a fresh Colab session select T4
if it is available for free, run all cells, download `agentfem-impact.json`
and disconnect. The report includes timings and source hashes. No package
installation, customer data, mounted drive or repository access is needed
on the host. Missing CUDA stops the test.

For repeated runs, the [official Colab CLI](https://github.com/googlecolab/google-colab-cli)
can execute this same reviewed notebook, return the JSON and release a
dedicated session. It is optional developer tooling. Use an authenticated
CLI and an unused session name. Verify that the T4 is available within
your free quota before requesting it. Keep the session private and
download the result before releasing it.

```bash
colab new -s afm-impact --gpu T4
colab exec -s afm-impact -f impact.ipynb
colab download -s afm-impact agentfem-impact.json ./agentfem-impact.json
colab stop -s afm-impact
```

For the implicit controls export with `--operators`, provide the matching
optional runtime libraries listed in the notebook and retrieve
`agentfem-operators.json`. Inspect the driver, counters, errors and input
hashes before interpreting timings. The [paired T4 measurements](gpu_roadmap.md#same-device-acceptance-on-tesla-t4)
used the notebook interface. The CLI procedure has not been tested here.

The `evidence/performance/2026-12-25-explicit-impact-t4.json`
contains both Colab runs with PyTorch 2.14.1+cu130. Each row gives the median
of three alternating measurements after warm-up on one runtime. Both
backends include setup, 224 increments and readback of all published
arrays. Verification runs outside the timer.

| Cells | Host NumPy (ms) | CUDA (ms) | Ratio | Largest absolute field difference |
| ---: | ---: | ---: | ---: | ---: |
| 8,200 | 615.73 | 332.08 | 1.85x | 1.68e-14 or less |
| 65,536 | 6,530.32 | 373.88 | 17.47x | 1.97e-14 or less |

The two sizes use independent eight-cell rods. Each rod has a softening
bond at one end and strikes a plane at the other. The tensor loop reuses
motion and residual buffers and advances plasticity, cohesive history and
contact without intermediate host transfers. The explicit stress update
omits the Newton tangent where no tangent-based stability test is requested.
The element path above retains its stability check. An independent Verlet
calculation uses scalar J2 updates and an envelope-based unloading law.
The impulse check includes the final half-step of bond traction.

These ratios compare with the NumPy reference on that Colab CPU.
Deformable surface search, external materials, file output and the full
solver remain outside the measurement.

### Coupled three-dimensional impact on shared nodes

This section records the 2026-12-25 prototype. Its scope and timing
apply only to that revision. See [installed explicit dynamics](#installed-explicit-dynamics)
for the current Step option, supported operators and newer measurements.

The private `ResidentSolid` path advances two deformable solids. It reuses
the platform's J2 return, penalty response, explicit kinematics, triangle
projection and stable node incidence. It introduces no Step option or new
installation requirement. It does not turn on GPU execution for existing
projects.

- A window advances FP64 displacements, velocities, accelerations, plastic
  strains and equivalent plastic strains. One ordered nodal reduction
  accumulates element forces and both sides of the contact residual.
  Gap and force histories are opt-in. They stay on the device until the
  window ends.
- A host plan bounds possible triangles using the distance to the nearest
  reference centroid, a radius bound and four times the motion allowance.
  Both sides can move by the allowance. A closest competitor can approach
  by twice that distance while the reference candidate recedes by as much.
  The device recomputes the normal, projection and barycentric transfer at
  each increment. It admits a unique interior foot only when competing
  distances are provably larger. Edge minima, ties, excessive motion and
  invalid kinematics reject the entire window. The plan allows up to 512
  initial and 64 retained candidates per point.
- A precision-preserving contraction replaces tiny CUDA batched products
  with at most 64 temporary values per element. CPU and larger blocks
  retain matrix multiplication. Optional CUDA Graph replay captures the
  same increment after three actual steps. Capture is scoped to one
  private window. A changing time increment never reuses a stale graph.
- Scope is initially unstrained, unforced, lumped-mass Tet4 with small
  strains, linear or tabulated isotropic hardening and frictionless nodal
  springs on oriented triangles. The elastic and frozen-normal time-step
  bound is a preflight. It cannot certify nonlinear stability, resolve
  tunneling or establish small-strain validity. External material providers,
  friction, general edge and vertex contact, MPI and project I/O stay on
  their existing paths.

Run `python validation/portability/export_impact_notebook.py --solid solid.ipynb`
or use `validation/portability/verify_resident_solid.py --device cuda --size 40 --output result.json`
with an installation. A small tabulated test compares with independent
tetrahedral gradients, pointwise material calls, exhaustive closest-feature
search, least-squares barycentric weights and scatter-add. It rejects an
over-budget trial after yielding, then checks a shorter continuation from
the same accepted state. The mesh sweep checks all contact flags, signed
gaps, contact forces, final fields, plastic history and momentum. Repeats
and graph replay must equal eager CUDA element by element. CPU agreement
uses relative tolerance 2e-10 and absolute tolerance 2e-12.

`evidence/performance/2026-12-25-resident-solid-t4.json`
use PyTorch 2.14.1+cu130 on one free Colab host. Medians of three
alternating trials in milliseconds include planning, upload, 112 increments,
capture when enabled and readback, after a warm-up per path. The ratio
compares replay with the faster host median in each row. The last column
is the largest absolute field difference versus NumPy, including every
trial gap and force in the accepted window.

| Cells | Queries | NumPy | Torch CPU (1 thread) | CUDA | CUDA Graph | Ratio | Max abs. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,180 | 144 | 387.59 | 423.15 | 372.58 | 110.60 | 3.50x | 3.52e-15 |
| 37,452 | 1,600 | 5961.76 | 3773.29 | 488.66 | 349.44 | 10.80x | 2.65e-14 |
| 96,780 | 4,096 | 13025.16 | 10328.06 | 821.84 | 853.14 | 12.11x | 2.93e-14 |

A separate paired check used the 37,452-cell mesh on the same T4. With
graph replay fixed, substituting `torch.bmm` for `tiny_product` in the
validation process raised the median from 287.97 to 1,697.88 ms (5.90x).
The maximum absolute difference was 2.04e-14. The extra control in the
record used one warm-up and three alternating trials per operator.
It is separate from the mesh sweep. At 96,780 cells eager CUDA was slightly
faster than replay. No automatic hardware policy follows from one device.

The installed Apple M5 comparison against `de488c70` used an unchanged
external Hex8 material and two checkpoint windows of 520 and 1,000 steps.
All accepted records and six final arrays matched, including 24 state
variables per point. Alternating 20-step blocks after two warm-up blocks
per window averaged 38.54 ms/step before and 38.77 after. This CPU-only
control establishes no speedup for external damage or a complete repair run.

### Damage and search on the host

The normal cohesive law and the device check share the secant damage
expression. A closed mixed-mode interface batches its sliding tangent
in blocks of at most 8,192 points. On an M5, a 32,768-point 3D trial
with all points sliding took 5.92 ms against 170.00 ms at `e7f0d56f`
(median of 14 runs per build, two processes each in A/B/B/A order).
Traction, damage, history and energy matched exactly. The largest tangent
difference was 5.69e-14 or less. The test uses the law and displacement
ranges in `test_sliding_damage_batches_keep_point_order_and_full_tangent`,
with all normal jumps negative and all tangential jumps positive.

In the native Hex8 path each leased worker can retain one history buffer.
Storage grows with the tile and history width up to 159 × 1,024 doubles
per worker. Each trial repacks inputs and initializes output sentinels.
Closing the pool releases the storage. In the moving Q1 search, a
successful exterior clearance pass can hand off its boxes once. The next
pass checks both endpoint meshes and the ordered connectivity and visits
the tree for the new queries. Changes or older libraries force a refit.
Uncertain paths still go to the reference check.

In a separate M5 check with an external Hex8 damage law, 255,041 cells
and 24 history entries per cell, both builds resumed the same two
checkpoints. For each segment the builds alternated every 20 increments,
with the first 40 excluded from timing. Reversing process launch and
execution order reversed the sign of the measured time difference.
Across both orders the means changed from 39.13 to 38.91 ms per step
before damage and from 38.12 to 38.02 ms during damage. Treat both
as unchanged. All 1,520 accepted work and energy records matched, as
did the final fields and history in both segments. A separate 64-step
check matched both contact residuals, path gaps and potential bit for bit.
The benchmark used no application-specific changes.

### Installed CPU comparison against 76c1726e

On Apple M5, two isolated Python 3.11 installations used the `build`
fixture in `tests/test_composite_tet_material.py`. One warm-up and three
timed runs per process in baseline, candidate, candidate, baseline order
gave six timings per build. Medians include mesh construction through
`solve_result()` for 15 increments. They exclude import and file export.

| Element | Cells | Material points | Before (ms) | After (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tet10 | 6 | 24 | 52.18 | 11.35 |
| Tet11 | 6 | 288 | 509.22 | 14.77 |
| Tet10 | 162 | 648 | 1,183.42 | 49.17 |
| Tet11 | 162 | 7,776 | 13,783.83 | 157.18 |

Set both `independent` and `mean` to false for Tet10 and true for Tet11.
For three subdivisions per side, divide the fixture's corner force by
nine and its time increment by three in both builds. Compare only within
rows. Maximum absolute differences across all four pairs were 5.42e-20
for displacement, 1.78e-15 for stress and 1.39e-17 for material state.
The baseline called Python for each point. An external Hex8 damage
provider already running in batches saw less than 0.3% change in either
of two sampled intervals (520 and 1,000 increments). These data do not
establish a CUDA speedup.

## Explicit Hex8 qualification

The J2 and cuDSS switches do not accelerate an external strain-history law.
Explicit dynamics has a different critical path. On each increment the
material and the moving contact surfaces can run concurrently. A reduction
on just one side can move the wait to the other side.

Use the following **developer check** from the source tree. The CPU run
needs NumPy and a C++17 compiler. Set `CXX` to the compiler executable if
necessary. The CUDA run also needs CUDA-enabled PyTorch and a compatible
CUDA toolkit with `nvcc` on PATH. On Windows use an x64 Developer prompt.

```sh
python validation/portability/verify_explicit_gpu.py --device cpu --cells 65537 --rounds 7
python validation/portability/verify_explicit_gpu.py --device cuda --cells 255041 --rounds 9 --output cuda-hex.json
```

The default input is synthetic. No customer files or solver installation
are required. A CUDA request must actually launch kernels. It first runs
the existing per-cell checks, including inversion and ill conditioning.
The batch compares the following quantities.

- Mean deformation gradient, first Piola stress, hourglass energy, combined
  forces, damping power, stability bound, signed and absolute damping work,
  and stable node sums against NumPy. Per-field relative tolerance is
  5e-12, with absolute tolerance 5e-13 times the maximum reference magnitude.
- Polar rotation and strain increment on admitted rows against independent
  SVD and symmetric eigensolves (absolute tolerance 128 binary64 epsilons).
  The CPU SIMD path and the device use the same guarded series and stopping
  criteria. Host scalar and CUDA rejection masks must agree exactly. Rows
  outside the fast domain are counted and carry no fast response.
- A local `--frame file.npz` additionally requires exact agreement of the
  host arithmetic with six captured fields. See `prepare` in the script
  for the input schema. Keep private frames on their approved machines.

The stress is supplied. The check excludes the external material update,
spectral repair, time integration, contact, output and restart. Production
continues to resolve every rejected point before committing state. The
single-thread host replay is a numerical reference. Compare the installed
multithread solver separately. The two CUDA timings include synchronization.
The resident timing reuses inputs and allocations. The round trip copies all
inputs and results every iteration. The report includes byte counts and
source hashes. Neither measurement represents a complete increment.

For promotion, require an installed end-to-end run with unchanged time
increment, mass, loading, contact, precision, output cadence and material
identity. Compare accepted state, damage onset and progression, energy,
reactions, failed-step rollback and restart. Measure complete elapsed time
separately from checkpoint windows. Keep static geometry and incidence
resident and account for movement of stress and history across the provider
boundary before deciding where to run an operator.
