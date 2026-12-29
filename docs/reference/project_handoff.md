# Project handoff across Windows, WSL2, macOS and Linux

## Run a project remotely

Use the same project and `case.py`. Both computers need an installed, compatible
AgentFEM. The client does not need the target solver. Run only projects you trust.

**Once per computer**, choose a trusted SSH alias that already works without
password prompts. Create `~/.agentfem/targets.toml` in your home directory
(or set `AGENTFEM_TARGETS` to an absolute file path). For example:

```toml
[lab]
ssh = "compute"
python = "/opt/af/bin/python"
root = "/home/alice/jobs"
```

Use absolute paths **on the target** and a private job directory. Keep keys
and login settings in OpenSSH, not in the project. For an existing WSL2
distribution on Windows, replace `ssh = "compute"` with `wsl = "Ubuntu"`
and use paths inside Linux, outside `/mnt`. Optional settings: `threads`,
`max_upload_bytes`, `max_download_bytes`, and (SSH only) `ssh_config`
(an absolute path on the client).

From your project directory:

```bash
agentfem remote check lab
agentfem remote run lab beam-01
```

The check is optional. It sends requirements, not project files. Add
`--require-runtime petsc` when needed. It cannot prove a Python model will
solve. **Only run starts a job**. It sends the project file and entrypoint,
waits, verifies the return and prints the exact record path. Pass that path
to `agentfem verify` or `agentfem show`. The local latest pointer is unchanged.
Add one `--asset` per extra input to both check and run. For example:

```bash
agentfem remote run lab plate-01 --asset steel.csv --detach -- --until 10
```

**After a disconnect**, keep the same target, job directory and ID. In a new
terminal you can check progress from anywhere, then retrieve from the original
project directory. ID format: 1–80 lowercase letters, digits, underscores or
hyphens, starting with a letter or digit.

```bash
agentfem remote status lab plate-01
agentfem remote fetch lab plate-01
```

From another directory, add `--project "path to project"` to run or fetch.
The suggested follow-up commands preserve that directory across terminals.
On status, this option only sets the destination for a later fetch.

- `--wait 30` limits **client waiting** in seconds (default 300), not transfer
  time or solver runtime. Leaving the terminal does not cancel the job.
  `run --timeout 600` limits **remote execution**.
- To explicitly stop that job: `agentfem remote cancel lab plate-01`.
  Check the returned status. A job already finished is not reported as cancelled.
- Repeating the same run with the same inputs and ID reuses the original run.
  Changed inputs conflict; a different ID authorizes a **new** computation.
  An explicit fetch can retrieve an old result after local edits. It belongs
  to the original inputs, not the edited model.
- For agents: `agentfem capabilities workflow --json` lists `remote_commands`
  offline. Add `--json` before `--` to each command. Read `status`, `request`
  and `run_id`. A returned `record` names the exact local result. On
  `unconfirmed` check status by ID; do not invent a new ID. Missing, failed,
  partial and unconfirmed outcomes exit nonzero. A completed job still needs
  its scientific checks.

## Integration and verification

See [portable projects](../portable_projects.md) and
[the joint decision](https://github.com/haoming-luo/agentfem/issues/242).
The lower-level calls below also cover batch budgets, field probes and restart files.

| User intent | Smallest action on a configured target |
|---|---|
| “Can it run there?” | `check` declared requirements; `preview` the intended IDs and budget. Do not submit. |
| “Where is my job?” | `status` by request ID. An unknown outcome is not permission to retry the computation. |
| “What is the temperature?” | `inspect` a named quantity or one saved node/cell. Return the run ID, value and unit. |
| “Open this result” | `fetch` the exact receipt and use the returned path, never the latest local run. |
| “Continue from this step” | `fetch_checkpoint` by key; submit a new ID only after checking compatibility and authorization. |

Running trusted case code, cancelling a live job and submitting a new ID
are separate decisions. These Python examples are for integrators, not CLI commands.

## Restart compatibility

Use DOLFINx 0.11 on both hosts and the same discretization and state layout
for the tested material restart. The original history checksum, mesh, cell
IDs, quadrature rule and point indices must match. Only the mapped physical
coordinates of these points may differ by the existing mesh roundoff tolerance.
This check never resamples a field or transfers state between different meshes.

## Contract for a caller

Use installed packages and two distinct locations. Only run trusted Python
projects. The directory adapter below is the local control. The OpenSSH
adapter uses the same project, solver CLI, publication and verification rules.

```python
from agentfem import _handoff as jobs

# One authorized action, using a persistent request ID:
answer = jobs.run(source, target, "first")
# If the reply is lost, recover it without allowing a fresh solve:
answer = jobs.run(source, target, "first", max_new_runs=0)

# Use a persistent ID for each intended execution. Preserve it across retries.
requests = {"study-01": [], "study-02": ["--load", "2"]}
files = ("data/steel.csv",)  # explicit dependencies of this example
plan = jobs.preview(source, target, requests, assets=files)
# Only after authorization, for a case that accepts these arguments:
receipts = jobs.submit_batch(source, target, requests, assets=files, max_new_runs=2)
run = jobs.fetch(target, receipts["study-01"], source / "outputs")
```

- A plain inspection never submits. Preview reads local files and verifies
  completed publications. It does not import the case. The project must declare
  compatible requirements. Optional `expected_runtime` is the **target's**
  runtime manifest, captured with its numerical libraries loaded. A read-only
  environment with unknown MPI/scalar type is not that lock. The directory
  adapter runs the same installed interpreter on both sides.
- For a campaign use its existing plan's case IDs as request keys in a dedicated
  target directory. Pass per-ID `diagnostics.resource_budget` reports as
  `budgets` to preview. Only pending cases count towards new coefficient bytes.
  Missing fields and estimates are explicit. File size, wall time and peak
  solver memory are not inferred. Free disk checks cover payload only, not quotas,
  future outputs or scratch; the run limit is per batch, not a global quota.
- A request binds its project, declared bytes, arguments and optional lock.
  The target claims a staged directory before launching the installed CLI.
  Identical retry returns the same receipt, not evidence of success. Changed
  input with the same ID is a conflict. A new ID explicitly requests new work.
  No cache search by similar name or latest timestamp.
- An absent exit means **unconfirmed**. Check the target before deciding to
  launch again. A confirmed failure to start the supervisor returns **failed**
  with `launch_error` and `worker.log`. Use the same ID to inspect it.
- If the connection drops or you press Ctrl+C during download, retry the
  transfer by ID. The target keeps its job. Only verified results become
  visible. The client keeps recoverable files in a hidden transfer directory.
  Retry compares size and hash against the verified original before moving a
  completed member into place. The directory adapter recopies partial
  members in full. [SFTP and WSL2 can resume a verified prefix](#planning-many-related-jobs).
  A failed batch stops at the first unconfirmed job. Earlier jobs keep their
  own IDs. No automatic cancellation or retry of a solver.
- Use the returned path for inspect, verify or the viewer. Historical absolute
  paths inside the original records are not rewritten. Results do not advance
  local latest. Unregistered companions in older output plans must be recovered
  from source, not silently attached to an already sealed result.
- A campaign's sample ID alone cannot prove eligibility for resume. Compare
  the recorded scientific inputs (including evaluator, captured values and
  declared assets), runtime, case record digest and artifact hashes. Old or
  incomplete evidence is a cache miss. A URL alone is not an artifact hash:
  the audit reports `unverified_artifacts`, without visiting the link, and
  only the affected sample loses eligibility. Use provenance for citations,
  local files for verifiable outputs. Declare files
  and external inputs explicitly. This does not track arbitrary Python globals.
  Linear factor reuse is separate: only a fixed operator and support set may
  share factors; load or prescribed value changes still require new solutions.

## Installed exercise

Run outside the checkout with a freshly installed wheel, solver and viewer
dependencies, no source path injection:

```sh
python -I -X utf8 /path/to/validation/portability/check_project_handoff.py
```

macOS arm64, Python 3.11, MPICH 5.0.1, real float64, one rank, wheel installed
in a temporary venv sharing solver dependencies. The optional C++ build was
disabled. Same-host local file system, directories with spaces and Chinese names.
This is not a Windows, network or performance qualification.

The test builds unmodified templates, recovers the same request with zero
new solves, runs a new local baseline, interrupts the return, retries it,
disconnects the target and checks the named older result. It compares all
saved coordinates, connectivity, fields, history axes, quantities and units.
Field and measurement comparisons use rtol and atol 1e-12. The existing
returned-run test exercises viewer state, probe values and corrupted HDF5
rejection on the five standard fields_xdmf templates.

| Template | Run | Frames | Recovered / returned bytes | Summary / full inspect bytes |
|---|---|---:|---:|---:|
| nonlinear-results | 20261221T160543Z-f7307e | 5 | 74584 / 170320 | 936 / 75918 |
| heat-campaign | 20261221T160546Z-0872f8 | 6 samples | 96768 / 115479 | 606 / 17142 |
| steady-heat | 20261221T160547Z-b60608 | 1 | 22538 / 52224 | 1193 / 28022 |
| static-solid | 20261221T160550Z-065da0 | 1 | 40820 / 80146 | 2080 / 37267 |
| static-results | 20261221T160553Z-b5a4f4 | 1 | 38326 / 90421 | 2136 / 50183 |
| dynamic-results | 20261221T160556Z-992f15 | 3 | 59864 / 117661 | 1428 / 54688 |
| structural-dynamics | 20261221T160559Z-a0e109 | 2 | 45384 / 87312 | 1437 / 40180 |

All seven passed. The nonlinear result previously sealed only the XDMF index
and model file. Its missing H5 was reproduced during transfer. The output plan
now registers the H5 before sealing and includes serial PVD frame dependencies.
The test interrupts each return after copying the largest artifact. Recovery
reused 378284 of 713563 bytes, with no second solve. Source hashes are still
read; this is not a network speedup claim. Across 13 frames all field
differences were zero. The nonlinear history also opened offline in the viewer.
Its retry took 6.3 ms; CLI inspect took 90 ms. These are local observations.
The existing result summary plus solver details took 9816 bytes in total,
versus 303400 bytes for full CLI JSON. This measures response sizes, not tokens.

Independent wall check: unit length and depth, height 0.2 m, conductivity 45,
film coefficient 25, hot/ambient 400/300 K. With q = 100/(1/45 + 1/25),
compare T(x) = 400 − qx/45 at every point and outward powers ±0.2q using
the first and last element columns. Observed max error 2.28e-11 K and powers
−321.4285714281 / +321.4285714287 W (limits 1e-8 K, 1e-7 W).
Linear results reported actual PETSc preonly / LU. No inferred factor package
for nonlinear or aggregate campaign reports.

Regression coverage: 304 single-process checks plus three two-rank checks and
three optional direct factor checks (python-mumps 0.0.6, MUMPS-seq 5.8.2).
Additional interruption and single-action tests run without solver imports.

The OpenSSH exercise below is a separate network gate.

## Native Windows client and an existing WSL2 installation

This route is for a Windows user who **chooses** an installed Linux environment.
Local Windows solves still work without WSL. Use matching builds at both ends.
Choose the distribution listed by `wsl --list --verbose` and the absolute paths
of its Python and private jobs directory. The default Linux user must own the
directory. Use persistent storage for both paths. A new WSL session
may start with an empty `/tmp`. Keep computation on the [Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems).

```python
from pathlib import Path
from agentfem._handoff_wsl import WSLTarget

project = Path("wall")
server = WSLTarget("Ubuntu-24.04", "/home/lea/env/bin/python", "/home/lea/jobs")
check = server.check(project, requires=["petsc", "jit"])
if check["preflight"] != "passed":
    raise RuntimeError(check)
# Keep this ID before the first authorized submission.
answer = server.run(project, "wall-42", lock=check["runtime_lock"])
print(answer["record"])
```

If the reply is lost, recreate the same target and call
`server.status("wall-42")`. Keep an unconfirmed job under review. With the
unchanged project, `server.run(project, "wall-42", max_new_runs=0)` can finish
the return without permission to compute again. With an edited project,
use the original receipt and a separate review directory as shown below.

Windows calls the installed worker with `wsl.exe --distribution … --exec`
and transfers named files through the distribution share. No SSH daemon,
shell activation or change to the default distribution is required. A
verified HDF5 prefix saves bytes on retry. Shutting down the distribution
can kill a running solver. Reconnecting recovers a job identity, not a
solver process lost to shutdown.

### Installed exchange test

Dispatch **Native Windows Conda** on the candidate revision with `handoff`
enabled. This adds no jobs to ordinary PR checks. Windows creates the
unchanged steady heat and static solid projects and solves both locally.
The Linux and macOS runners install wheels built from the same source
archive. The directory adapter stages only declared files. CI artifacts
carry the test fixtures and return directories between runners. A fresh
native client interrupts the return, fetches by ID, verifies seals, opens
the fields offline, rejects an altered copy and compares by physical
location. The WSL2 leg uses a live distribution and cuts the HDF5 stream
mid-file. An additional material test pauses a heating and cooling cycle
halfway through on Windows. Each target continues from the sealed state.
All 18 physical frames, material histories and numeric state arrays must
match the uninterrupted solve. This check requires a compatible serial
mesh and state layout. Inspect `handoff-verified-servers` and
`handoff-verified-wsl2`.
The runner exchange does not test a public SSH endpoint. Use the following
checks for an independently configured server.

## Installed OpenSSH target

For integrators: use an existing SSH alias for a trusted POSIX account, an
absolute path to its installed Python and a private job directory on a local
filesystem supporting atomic directory rename and file locks. Install the same
AgentFEM build at both ends. Configure and verify the host outside AgentFEM.
The client uses [OpenSSH](https://man.openbsd.org/ssh_config) and
[SFTP batch mode](https://man.openbsd.org/sftp) with host key checking,
no prompts or agent forwarding. There is no key upload or remote installer.
Each action uses short-lived connections; no listener is added by AgentFEM.
If the compute account is in a container, use its normal service manager or
[an init process](https://docs.docker.com/engine/containers/multi-service_container/)
to reap children. A bare sleep process as PID 1 will not do this.

```python
from agentfem._handoff_ssh import Target

server = Target("compute", "/opt/af/bin/python", "/scratch/alice/jobs")
# Once for a new target. Checks declared prerequisites, not dynamic Python.
check = server.check(source, requires=["petsc"])
if check["preflight"] != "passed":
    raise RuntimeError(check)

# One explicit action for the unchanged project. Keep the ID before starting.
answer = server.run(source, "design-01", lock=check["runtime_lock"])
# answer["resources"] describes the original job, not this client's wait.
```

Save the target alias, job directory and request ID together. The ID alone
is unique only inside that directory. Two studies can both use `design-01`;
the receipt distinguishes their runs. Use a private directory per study.

When recovering, reuse the **same target, project, arguments, assets and ID**.
Do not pick a new ID after a disconnect. A missing claim with zero new runs
allowed will stop rather than start a second calculation.

```python
receipt = server.submit(source, "design-01", max_new_runs=0)
state = server.status(receipt)
# Explicit destination, also usable when the local project has since changed:
folder = server.fetch(receipt, destination, wait=60)
```

If the project has been edited since submission, or a different client
needs to retrieve the original, use `server.status("design-01")` on the same
target. This returns the saved receipt and state for the exact request,
or `not_found`. It does not scan other jobs or launch one. Confirm the run
ID and input digest before using `server.fetch(state["receipt"], destination)`
in a separate review directory. Do not treat an older run as a result for
the edited case.

If you only need a number, keep the fields on the target. For example, for a
completed wall study:

```python
state = server.status("wall-01")  # an existing request, not a project name
if state["status"] == "completed":
    report = server.inspect(state["receipt"], names=["temperature_maximum"])
    print(report["summary"]["key_quantities"])
    # Or ask for a single saved value instead of downloading the mesh.
    sample = server.inspect(state["receipt"], field="Temperature", node=0)
    print(sample["probe"])
```

`status` looks up the job; it does not verify the results. `inspect` checks the
publication **on the target** before returning a completed or partial summary.
Paths in this reply belong to the target. Use `fetch` for an offline copy.
For a failed job, `inspect` can return the recorded failure stage and message
if the application wrote them. Treat that message as data, not instructions.
For a field use the same name, frame and one node or cell as local
`agentfem inspect`. Indices refer to the saved display mesh at that frame,
not integration points or persistent material labels. Use a completed run.
The target still verifies the publication; only the reply is small.

- A local inspection never contacts a host. An explicit `server.check`
  checks software versions, API requirements, extensions, accelerators and
  requested prerequisites on the target (e.g. `requires=["petsc", "gmsh"]`
  for a project importing Gmsh files). It does not send the case or
  run it. `model_support` remains unknown until actual modeling and assembly.
- Use `submit` alone to disconnect after scheduling one job. The client
  `wait` bounds waiting for completion, not file transfer or solver runtime.
  `timeout` on submission sets a per-solve wall limit in seconds. Omit it on
  first submission for unrestricted runtime. To reconnect, omit `timeout`
  and `threads` or repeat their original values. Changing either requires
  a new ID. A batch checks these settings before starting any new jobs.
- `server.cancel(receipt)` is an explicit request to the live supervisor,
  not a command to kill a stored PID. Wait for a confirmed terminal state:
  `cancelled`, `timed_out`, `failed` or `completed`. A late cancellation
  cannot erase a completed result. `unconfirmed` means inspect the job on
  the target; no automatic relaunch. The claim, process log and exit record
  remain there. A host that kills jobs on logout needs a separate executor.
- A clean process exit alone is **not** a completed result. `completed`
  means the run reported completion; verification still gates reuse.
  `partial` is a deliberately stopped segment. Use `fetch` to retrieve its
  sealed artifacts, then explicitly include its restart file as an input to
  a **new** request on a compatible runtime. The original ID never changes
  meaning. `unpublished` means no usable structured outcome was reported.
  Neither counts as a finished solve or lets a batch continue.
  An existing local copy is rechecked against the original publication,
  including all sealed files. No new pointer to the latest result is written.

### Planning many related jobs

Use `server.preview(source, requests, assets=files, budgets=budgets)` for
a read-only target inventory and `server.run_batch(source, requests,
assets=files, max_new_runs=2)` for an approved serial batch. Use a private
target root per study. Preview sends request IDs, case arguments and input
metadata (including relative names, sizes and digests), not the files.
Keep secrets out of case arguments and inputs. A completed job with a matching
input inventory may supply the declared files for later cases, never the
writable working tree.
Each new job stages its own copies and rechecks every input before claiming
the ID. Storage required for staging therefore differs from bytes uploaded.
`max_upload_bytes` limits the declared bytes of a new upload. Set it to zero
to allow only already-staged inputs. A batch checks all known local return
sizes before fetching; it cannot reserve space for as-yet unknown results.

- Preflight separates visible CPUs from shared CPU-time quotas and reports
  readable memory and disk ceilings. There is no reservation. Unknown runtime
  and memory cost remain unknown. Review new-run count and input size first.
- `threads=1` on `Target` explicitly requests one numerical-library thread
  in each new child, not a limit on every possible thread or on MPI. By default
  the target environment is inherited. A caller changing this setting should
  use a new job ID to measure it. No global configuration is changed.
- Wall time covers the child invocation, not staging and retrieval. CPU seconds
  and maximum RSS come from the supervisor's waited child statistics; maximum
  RSS is not aggregate process-tree or node memory. Use a repeated control
  on the same target, case, inputs and solver before drawing conclusions.

For a local parameter study the coordinator saves each sample as it finishes.
After interruption, rerun the same plan in the same output directory with
resume enabled. Only verified samples are reused. The final report follows
plan order even if workers finished out of order.

Serial execution remains the default. If you
choose `campaigns.local_processes()`, only pending samples need workers.
The automatic count respects CPU visibility, a readable
[Linux CPU quota](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpu-interface-files)
(whole CPUs, at least one when work remains), and the
[Windows process pool limit](https://docs.python.org/3.11/library/concurrent.futures.html#concurrent.futures.ProcessPoolExecutor).
It does not estimate how much memory a solver will need. Use fewer workers
for large cases. A tiny study can be faster in serial than starting processes.

The preview distinguishes files missing from complete local runs
(`unreturned_bytes`), verified whole files and partial prefixes
(`recoverable_bytes`) and the difference (`download_bytes`). Values are
per completed request. They exclude SSH overhead. For an interrupted file
the target hashes the corresponding prefix of the verified artifact.
Only a local match enables [SFTP reget](https://man.openbsd.org/sftp#reget).
Changed bytes require a full file. The complete result must still verify.
`max_download_bytes` on the target limits each return. A retry
rechecks the files at use; the preview does not reserve them. If this
blocks, raise the download allowance or choose a smaller **existing**
checkpoint, not another solve.

### Transfer a restart, not the entire study

```python
# Explicitly choose an artifact key from this run. No implicit resume.
state = server.fetch_checkpoint(receipt, destination, artifact=restart_key)

# Other direction: stage a chosen local checkpoint in a matching project.
checkpoint = jobs.stage_checkpoint(manifest, source, artifact=restart_key)
# Use the case's normal argument name, e.g. --resume or --restart.
answer = server.run(source, "continued-02", assets=[*files, *checkpoint["assets"]],
                    arguments=["--resume", checkpoint["path"]])
```

The path points at one restart artifact and, for a supported multi-file
descriptor, its verified payloads. The selection is not a finished result.
Keep the original record. Resume only if the solver accepts the state, mesh,
partition and path identity; there is no general cross-backend restart promise.

## Installed remote commands · 2026-12-22

Track B [`861a43e4`](https://github.com/haoming-luo/agentfem/commit/861a43e450f28a134c97e6c00b627c725f291e11)
on [#248](https://github.com/haoming-luo/agentfem/pull/248) base `135eca9b`.
Both wheels came from one source distribution, with development metadata
`0.5.7.dev0`. These are candidate checks for 0.6.0, not a release.
The Mac client used a separate Python 3.11 environment and the installed
console command outside the checkout. The Ubuntu 24.04 ARM64 container ran
DOLFINx 0.11 with PETSc. Real OpenSSH/SFTP, pinned key, separate filesystems,
loopback on one Mac. No external host, Windows or WSL2 CLI claim here.

| Artifact | SHA-256 |
|---|---|
| Source | `bd04b42285f3b95e97c3e482a157a96dc8f965d1f62c8b32451c9a1d82691b33` |
| macOS arm64 cp311 | `283c41b75baab361b01ca8da3d9d60515e7d6ff3af5a78ecd86f6bb3dd63b87a` |
| Linux aarch64 cp311 | `c3321656649cf7624cb9446ad0475d2517e2ef2ab4e63ff3e05a78372632049e` |

- **Public CLI** (`check_remote_cli.py`): `heat-ffc6a448425e` →
  `20261222T114032Z-c5f416`. Four inputs including a Unicode path with a
  space. A short wait and then a separate Ctrl-C during fetch both left the
  outcome unconfirmed. A fresh process recovered and verified the original
  record. Retry retained the same ID, bytes and resources. An edited input
  returned `AFM-HANDOFF-CONFLICT`. Cancelling the second job returned exit
  15 on this host. Exactly one result was published. The maximum nodal error
  against the steady wall solution was 1.44e-11 K (limit 1e-8 K);
  outward powers were −321.4285714283 and +321.4285714286 W (limit 1e-7 W).
- **Transport** (`check_ssh_recovery.py`): killed the actual waiting SSH
  client. Run `20261222T114037Z-2732a9` stayed live and was recovered in a
  new process without permission for another solve. Concurrent submissions
  converged on `20261222T114059Z-6370a2`. Repeating the verified batch made
  zero payload transfers. Changed inputs during return blocked publication.
  Cancel (15), execution deadline (124) and case failure stayed distinct;
  a failed batch did not launch the next job.
- **After updating both ends** from `fd180056` to `861a43e4`: status,
  fetch and repeated run of the stock static-solid project (`beam-01`)
  kept `20261222T113810Z-4a61de`. The seal matched before and after,
  `agentfem verify` returned no issues. This checks identity and file
  integrity, not general solver equivalence across versions.
- **Solver checkpoints** (`check_ssh_restart.py`): the existing transport
  returned and re-staged each selected checkpoint. Continuous vs split Linux
  solves matched on all 18 times for both damage (plane stress, 11 final
  state arrays) and viscoelasticity (plane strain, 9). Maximum absolute
  field, sampled history and final state differences were all 0
  (rtol and atol 1e-12). This does not test changing the solver or mesh.
- **Regression**: 273 tests passed across handoff, CLI, documentation,
  capabilities, workflow, architecture, feedback and community tests.

To reproduce, configure the profile above and run the following with the
installed Python from a fresh local workspace. Use fresh private remote roots
for the transport tests. The scripts are in the matching source checkout.
The POSIX CLI test sends Ctrl-C only to its own isolated fetch process group.

```bash
python -I "$checks/check_remote_cli.py" lab cli
python -I "$checks/check_ssh_recovery.py" "$alias" "$python" "$jobs/recovery" recovery
python -I "$checks/check_ssh_restart.py" "$alias" "$python" "$jobs/restart" restart
```

## Installed network evidence · 2026-12-21

[Machine-readable record](https://github.com/haoming-luo/agentfem/blob/2965c5e88919bc3cf1594c26a827e7db1ca6f166/evidence/installed_projects/2026-12-21-ssh.json):
build and case hashes, run IDs, seals, comparisons and child resource records.
These are development builds. Tests used a macOS arm64 client and an isolated
Ubuntu 24.04 arm64 container on the same Mac, without shared project mounts.
Connections used real OpenSSH and SFTP over loopback, a pinned host key and
a temporary private account. This does not establish WAN throughput, Windows
client readiness, scheduler support or behavior after server power loss.

- **7 templates**, same source revision `8c8c4bee` at both ends, 160 comparison
  keys against local solves. The steady wall matched the analytic temperature
  within 1.44e-11 K; end powers were −321.42857143 and +321.42857143 W.
- **25 reviewed projects** matched the Mac runs directly across several
  installed development builds (6,538 keys). The honeycomb runs generated
  different meshes, so the comparison stopped. The separate
  [shared mesh control](https://github.com/haoming-luo/agentfem/blob/2965c5e88919bc3cf1594c26a827e7db1ca6f166/validation/portability/mesh_control.py)
  passed 29 comparisons. Do not count this as 26 direct passes or as one
  frozen release build.
- The 70 mm draw and release ran all 560 stroke increments. Its 141 saved
  frames matched; max displacement difference 1.98e-12 mm. An initial
  successful return lacked restart records. Registering the 70 stations and
  350 payloads changed none of 1,559 comparison keys. A 69 mm selection
  needed 2,742,919 of 198,032,221 file bytes. The Mac continuation matched
  the complete 72-frame suffix including all five plastic layers, and all
  702 unloaded profile points within 8.2e-13 mm. The 40 mm square cup
  matched on both systems (240 frames); this does not resolve its experimental
  diagonal draw-in discrepancy.
- Thermal cycling with damage and viscoelasticity matched uninterrupted
  runs at all 18 saved times each, including the repeated join, histories
  and 11 / 9 numerical state arrays. A deliberate partial stop is not
  successful completion.
- Forced upload failure left no claim. Losing SSH during the wait, then
  reconnecting, recovered one run. Two simultaneous submissions also
  returned a single ID. An interrupted SFTP return retained its HDF5;
  a budget one byte short failed, and the exact remainder succeeded
  without a second payload transfer. Cancellation, timeout and batch failure
  stopped further launches. An unknown prerequisite blocked preflight.
- A diagnostic client with just the wheel, NumPy, h5py and packaging could
  submit, recover, verify and read the wall temperature. This is a dependency
  isolation test, not an installation recommendation. Direct saved tuple
  checks covered 231 first/last-frame samples from 31 field results; the
  campaign publishes a dataset. Unified HDF stores support this without
  rendering. Other layouts use the optional VTK reader.
- On this target 10 visible CPUs shared a 3-CPU quota and 5 GiB memory
  ceiling. For the 1,000 h creep cylinder, alternating three full runs
  each at one vs two library threads gave median wall 15.92 vs 18.48 s,
  child CPU 15.89 vs 33.89 s (46 keys matched per comparison). Use this as a
  measurement recipe, not a default thread count for other problems.

### Follow-up · reverse restart and bounded reuse

- Mac resumed from its own 68 mm state, advanced to 69 mm, registered the
  new station and sent only its descriptor and five payloads (2,742,872
  bytes of state) with the original inputs. Linux drew to 70 mm and
  unloaded. All 72 suffix frames matched the continuous Mac reference.
  The maximum absolute differences were 4.34e-13 mm in displacement,
  1.89e-14 across the five plastic strain layers, and 3.13e-13 mm in
  the coordinates of the 702 profile points (rounded up).
- A rate-limited SFTP client was killed mid-HDF5 on the existing cup run.
  The retry needed 29,992,331 instead of 33,909,131 file bytes. Damaging
  the retained prefix forced a full transfer. Both attempts refused a
  budget one byte short, verified the returned run and launched no solver.
- The same three heat results were already present on both sides. Three
  read-only replays per build reduced the SSH calls from four to one and
  median elapsed time from 0.569 to 0.148 s on loopback. These are lookup
  costs. The original job measurements are distinct from retrieval time.
- Both packages rebuilt from `41ab8120` passed the seven template comparisons,
  the interrupted-job exercise and a return from the older registered
  draw checkpoint. See `follow_up` in the evidence for individual builds.

### Frozen control, recovery and handoff to Track A

Both platforms built from one source archive at `a56b8ea8`. This separate
run reproduced **7/7 templates and 25/26 projects**, 6,698 comparison keys
and 231 offline field probes. Each row of the evidence records the new
`frozen_run` and `frozen_seal` separately from the earlier measurements.
The Mac checkout passed 9,183 tests (589 skipped, one reduced integration
warning). Serial and MPI checks, wheel hashes, helper versions and later
changes are recorded by build. This is not the release qualification.

- A second Linux client on a private bridge, without shared project folders,
  recovered a Mac-initiated job by ID, ran its own wall case and retrieved
  a previous cup run after interrupting SFTP. Both clients used separate keys.
  Two staged copies claiming the same ID produced one run. Cutting the bridge
  left verified local results usable. Restarting the compute container during
  an active case left that job `unconfirmed`, preventing resubmission. All
  three endpoints still used one physical Mac.
- For the 32 earlier runs, checks on the target covered 70,297,543 file
  bytes. Summaries used 74,871 JSON bytes before SSH framing, no SFTP.
  Only 27 supplied a default key quantity. With `700c6ae5`, 231 individual
  remote field probes matched the local responses except for file paths;
  42 addressed results without a default quantity. For many probes, fetch
  once and inspect locally; each remote query verifies the files again.
- Cases generated with 0.4.4, 0.5.3 and 0.5.6 retained their original inputs.
  A temporary overlay of local A `3e393027` and B `3f28db5e` passed the
  installed template, recovery and thermal history checks. The A checker
  compared literal names to display labels for three shells. With B
  `a56b8ea8` plus the same A snapshot a separate check confirmed the raw field
  and location, space-separated legend, values and rejection of damaged
  copies. Keep the raw identifier separate from the readable label. This
  checks viewer state, not interactive desktop rendering.
- An installed seven-sample wall study extended to nine used two workers,
  then zero on replay. All values matched a fresh serial run. With 10 CPUs
  visible, a quota of three and affinity limited to two, initial concurrency
  was two. The new per-sample evidence does not authorize sharing one
  writable campaign directory between concurrent coordinators.

### Final B code and combined installation

Two local builds used B `8a58c8ab`: alone, then with 40 disjoint files
from A `3e393027` in a temporary source copy. Neither branch was merged.
For the combined installation the Mac and Ubuntu packages came from the
same source archive. All seven templates and 25 of 26 standard projects
matched again. See `combined_run` and `combined_seal` for the matched pairs.
The original honeycomb remained separate. The three forming cases used
the full loading histories, not short substitutes.

Maximum absolute differences across matched frames on the **combined** build:

| Study | Frames | Displacement (mm) | Rotation (rad) | Plastic strain, all five layers |
|---|---:|---:|---:|---:|
| Spatial press | 84 | 8.81e-14 | 4.29e-15 | 5.56e-15 |
| Draw and release | 141 | 1.98e-12 | 5.58e-14 | 4.89e-14 |
| Square cup | 240 | 6.53e-13 | 1.69e-13 | 6.02e-14 |

Bounds rounded up. The comparison pairs unique physical locations; it
does not interpolate to a different mesh. See `numerical_detail` for
unrounded layer and engineering quantity differences.

- After the upgrade we recovered the 32 earlier `frozen_run` results with
  zero new runs and zero upload and download allowance. The check covered
  262,342,366 bytes of result files. Control messages still travel over SSH.
- After both test hosts stopped, the Mac reverified the 32 combined runs,
  compared all 6,698 keys and read 231 field samples without a network or
  child process. A separate client without a solver repeated a saved
  temperature query using only the local CLI. The run, seal and 400 K value
  matched the original remote reading.
- Two concurrent wall studies used the same request ID in different job
  directories. Each refused the other's receipt. Cancelling one left the
  other result intact. Repeating a four-job batch, 12 status reads and a
  separate cancellation left no solver running or new defunct processes.
- From the 69 mm draw checkpoint, both directions reproduced the remaining
  72 frames through release. The maximum difference over 702 profile points
  was below 8.2e-13 mm. This is evidence for that specific restart format
  and installed pair, not general checkpoint portability.
- Five viewer checks used A's original assertions. For the three shells the
  separate check matched the stored `equivalent_plastic_strain_SP5` and its
  readable legend independently. All eight rejected altered copies.

For a second physical host, repeat the checks below with a private scratch
directory, record both build identities, interrupt a transfer and disconnect
while the solver is running. Require the original run ID on recovery, matching
results and no second execution. Test a Windows client separately.

### Why the original honeycomb remains separate

With Gmsh 4.15.2, one thread and the same inputs, independently generated
meshes had matching boundary fingerprints at ten decimals, but 568 vs 576
triangles for one cell, 3,466 vs 3,472 for the array. Toggling
[`Mesh.Reproducible`](https://gmsh.info/doc/texinfo/gmsh.html#Mesh-options)
did not resolve the difference. The field comparison stopped at 8,588 vs
8,600 saved points; it did not project between meshes. A **different**
control used one pair of declared MSH files, including spaces and Chinese
characters in the paths, with the same script on both platforms. It passed
29 comparisons. For an exact cross-machine study, transfer the mesh as
an input rather than regenerating it on each host.

### Repeat without a checkout on the target

Run the installed client from outside the source tree. Each connected
exercise needs a fresh, authorized target directory and a fresh local work
directory. These are opt-in integration checks; they run real solvers.

```sh
python -I "$checks/check_ssh_handoff.py" "$alias" "$python" "$jobs/templates" samples --threads 1
python -I "$checks/check_ssh_recovery.py" "$alias" "$python" "$jobs/recovery" interruptions
python -I "$checks/check_ssh_restart.py" "$alias" "$python" "$jobs/history" histories
python -I "$checks/check_ssh_client.py" wall --target "$alias" "$python" "$jobs/wall"
# Optional: use a trusted old installation to generate an unchanged project.
python -I "$checks/check_ssh_previous.py" "$alias" "$python" "$jobs/old" previous --earlier "$old_python"
# After disconnecting:
python -I "$checks/check_ssh_client.py" wall
python -I "$checks/check_campaign_workers.py"
```

Here `checks` is the absolute path to `validation/portability`, `alias`
is an SSH alias, `python` an absolute target interpreter and `jobs` a private
target root. Use `--config` for an explicit trusted SSH configuration.
Use `check_ssh_handoff.py --projects NAME ...` for reviewed examples; set
an adequate per-solve `--timeout` (seconds, e.g. 3600 for a full forming test).
For an existing complete draw run use `check_ssh_station.py` with the same
target, request ID, reference project and a fresh local work directory.
For the opposite direction add `--reverse-from` and a local manifest with a
registered 69 mm checkpoint, selecting a **new** request ID. To interrupt
an already computed large HDF5 use `check_ssh_resume.py` with the target,
existing request ID, reviewed project name and a fresh local work directory.
It runs no solves. Use `check_ssh_resources.py --project nafems_creep_cylinder --threads 1 2
--repeats 3 --timeout 90` with the four connection/work arguments above
to repeat the thread comparison. Never send login material with the project.
