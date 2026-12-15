# AgentFEM Case Instructions

- Keep the physical model visible in `case.py`. Prefer named regions and
  public material, load and Step helpers before writing UFL directly.
- `displacement_max_abs` is the largest absolute displacement coefficient
  in metres, not a tip probe or a vector norm.
- Save artifacts through the active `project.RunContext`. Apply Warp once
  to reference geometry, never to an already deformed result.
- Export with `step.solve_result(output=...)` or `io.ResultWriter` for custom
  loops. Use the recommended artifact; do not hand-write connectivity or XDMF.
- Keep point, cell and quadrature data distinct. Match external cells by
  identity, not array length. Do not smooth across interfaces by default.

- For saved results, use `agentfem show PATH --summary --json` without rerunning.
- Check edits with `agentfem check` without solving. A requested
  `agentfem run --json` includes that check. On exit 0 with `completed` and
  `structured_result: true`, use `result_summary`. Completion is not verification.
- For more detail, use `agentfem show PATH --json` with this run's
  `result_manifest`, not the shared `latest` pointer.
- Report failures or pauses as such. Diagnose a failure with
  `agentfem diagnose PATH --json` using its `execution_record` if available.
