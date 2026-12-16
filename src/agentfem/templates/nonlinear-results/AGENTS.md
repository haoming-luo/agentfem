# AgentFEM Case Instructions

- Preserve the physical assumptions and outputs in `case.py`. To review
  the model without solving, use `python case.py --review`.
- Run this displacement-controlled case in serial. Plot `loaded_end_reaction`
  against mean boundary displacement at retained accepted stations only.
  This is not a point probe; the load factor is not time.

- For saved results, use `agentfem show PATH --summary --json` without rerunning.
- Check edits with `agentfem check` without solving. A requested
  `agentfem run --json` includes that check. On exit 0 with `completed` and
  `structured_result: true`, use `result_summary`. Completion is not verification.
- For more detail, use `agentfem show PATH --json` with this run's
  `result_manifest`, not the shared `latest` pointer.
- Report failures or pauses as such. Diagnose a failure with
  `agentfem diagnose PATH --json` using its `execution_record` if available.
