# AgentFEM Case Instructions

- Run in one process. Keep `campaign-data/` for resuming the same plan.
  Use a new ledger for a different experiment; never edit it to force reuse.
- Read `sample_count` and the published dataset and audit. The maximum
  temperature check does not validate arbitrary thermal models.

- For saved results, use `agentfem show PATH --summary --json` without rerunning.
- Check edits with `agentfem check` without solving. A requested
  `agentfem run --json` includes that check. On exit 0 with `completed` and
  `structured_result: true`, use `result_summary`. Completion is not verification.
- For more detail, use `agentfem show PATH --json` with this run's
  `result_manifest`, not the shared `latest` pointer.
- Report failures or pauses as such. Diagnose a failure with
  `agentfem diagnose PATH --json` using its `execution_record` if available.
