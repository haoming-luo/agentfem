# Project handoff: local qualification for 0.6.0

Track B, based on `7b3beb43`. Internal integration surface, **not** a new user
command. See [portable projects](../portable_projects.md) and
[the joint decision](https://github.com/haoming-luo/agentfem/issues/242).

## Contract for a caller

Use the installed package and two distinct locations on a trusted machine.
Only run trusted Python projects. This is directory isolation, not a sandbox,
remote transport, background scheduler or cross-backend checkpoint conversion.

```python
from agentfem import _handoff as jobs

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
  environment with unknown MPI/scalar type is not that lock. The current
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
- An absent exit means **unconfirmed**; check the target before deciding to
  launch again. A failed exit retains its log. An interrupted copy is retried
  by ID, not by rerunning. Only a verified, complete directory becomes visible.
  A failed batch stops at the first unconfirmed job. Earlier jobs keep their
  own IDs. No automatic cancellation or retry of a solver.
- Use the returned path for inspect, verify or the viewer. Historical absolute
  paths inside the original records are not rewritten. Results do not advance
  local latest. Unregistered companions in older output plans must be recovered
  from source, not silently attached to an already sealed result.
- A campaign's sample ID alone cannot prove eligibility for resume. Compare
  the recorded scientific inputs (including evaluator, captured values and
  declared assets), runtime, case record digest and artifact hashes. Old or
  incomplete evidence is a cache miss, not proof of equivalence. Declare files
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

| Template | Observed |
|---|---|
| nonlinear-results | 5 frames, U/UMAG/S; run 20261221T155932Z-57f8f0 |
| heat-campaign | 6 rows, X and Y; run 20261221T155934Z-b71044 |
| steady-heat | 217 temperatures, 180 cells; run 20261221T155935Z-e09cbf |
| static-solid | U/UMAG/S/E/MISES, 105 points, 80 cells |
| static-results | U/UMAG/S |
| dynamic-results | 3 frames including velocity and acceleration |
| structural-dynamics | 2 frames; run 20261221T155946Z-be7de8 |

All seven passed. The nonlinear result previously sealed only the XDMF index
and model file. Its missing H5 was reproduced during transfer. The output plan
now registers the H5 before sealing and includes serial PVD frame dependencies.
The nonlinear run above returned 170325 bytes in 5.8 ms; offline CLI inspect
returned 75923 bytes in 83 ms. These are individual local observations.

Independent wall check: unit length and depth, height 0.2 m, conductivity 45,
film coefficient 25, hot/ambient 400/300 K. With q = 100/(1/45 + 1/25),
compare T(x) = 400 − qx/45 at every point and outward powers ±0.2q using
the first and last element columns. Observed max error 2.28e-11 K and powers
−321.4285714281 / +321.4285714287 W (limits 1e-8 K, 1e-7 W).
Linear results reported actual PETSc preonly / LU. No inferred factor package
for nonlinear or aggregate campaign reports.

Outstanding: real host boundary, Windows/WSL and Linux transfer, remote process
status and cancellation, parallel VTK piece inventories, target capability
negotiation, and A-line integration. Neither release nor merge is implied.
