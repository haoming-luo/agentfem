# AgentFEM Case Instructions

- Keep the dynamics Study separate from the Newmark, generalized-alpha
  or central-difference procedure. Check stability and time resolution
  before changing the time increment.
- Read `tip_U2` at accepted times, independently of saved field frames.
  Apply Warp once to reference geometry, never to already deformed output.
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
