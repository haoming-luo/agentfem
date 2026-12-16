# AgentFEM Case Instructions

- Preserve the physical assumptions and outputs in `case.py`. To review
  the model without solving, use `python case.py --review`.
- Read `tip_U2` in metres at the specified point and `fixed_reaction` in
  newtons as support-on-body force. Warp the reference geometry only once.

- For saved results, use `agentfem show PATH --summary --json` without rerunning.
- Check edits with `agentfem check` without solving. A requested
  `agentfem run --json` includes that check. On exit 0 with `completed` and
  `structured_result: true`, use `result_summary`. Completion is not verification.
- For more detail, use `agentfem show PATH --json` with this run's
  `result_manifest`, not the shared `latest` pointer.
- Report failures or pauses as such. Diagnose a failure with
  `agentfem diagnose PATH --json` using its `execution_record` if available.
