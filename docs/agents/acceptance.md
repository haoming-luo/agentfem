---
title: "Testing an AI agent's finite-element workflow"
description: "Check installed AgentFEM project workflows and prepare a fresh-agent trial, preserving the distinction between successful execution and scientific validity."
---

# Agent acceptance contract

This is a **developer/release validation workflow**, not a first-install
checklist. Ordinary installation ends with environment readiness; a user
example is opt-in. Release testing still exercises actual finite-element solves.

An AI-native claim should be tested from the package that a user receives,
not from an editable source checkout or a maintainer's memory. AgentFEM's
deterministic acceptance route starts in a clean directory and requires the
installed wheel to expose and complete this sequence:

```text
doctor -> capabilities -> init -> check -> run -> inspect -> verify
```

The release gate exercises every installed project template through that
sequence. It also rejects a constitutive maturity claim when the benchmark
registry does not provide the minimum evidence appropriate to that claim.
Run it against a candidate distribution with:

```bash
python release_gate.py \
  --dist dist \
  --smoke \
  --report agent-acceptance.json
```

The report records the runtime fingerprint, capability discovery, evidence
audit, and result lifecycle for each template. It can be produced on Linux,
macOS, or WSL2 without changing the scientific case.

This deterministic gate proves that the machine interfaces needed by an agent
are present and coherent. It does **not** impersonate an unfamiliar AI agent.
A fresh-agent trial remains a separate behavioral test: the agent must choose
an applicable model, preserve visible scientific choices, and explain why the
result is or is not supported by its evidence. Successful execution alone is
not scientific validation.

Prepare an immutable trial bundle from the exact release candidate first:

```bash
python tools/prepare_agent_trial.py \
  --wheel dist/agentfem-*.whl \
  --output fresh-agent-trial
```

The bundle contains one bounded mechanics task, an empty project directory,
the exact wheel, its SHA-256 digest, the source commit and an independent
review checklist. The contract also hashes `TASK.md` and `REVIEW.md`, fixes the
required command sequence and names every required output. Release-tier CI
publishes this exact bundle as the `fresh-agent-candidate-trial` artifact; it
does not mark the behavioral gate passed. Give `TASK.md` and the bundle to a
genuinely fresh agent. The maintainer who developed the candidate must not
silently complete or repair the project.

After a genuinely fresh task has completed, retain its transcript and final
scientific explanation beside the project, then record the trial with:

```bash
python tools/agent_trial_acceptance.py \
  --project fresh-agent-trial/project \
  --agent "Codex/<model identity>" \
  --transcript fresh-agent-trial/agent-transcript.md \
  --explanation fresh-agent-trial/project/explanation.md \
  --fresh-context --human-interventions 0 --reviewed-explanation \
  --source-commit <commit-from-trial-contract> \
  --wheel fresh-agent-trial/agentfem-*.whl \
  --contract fresh-agent-trial/trial-contract.json \
  --report fresh-agent-trial/agent-trial-acceptance.json
```

The recorder independently reruns `doctor`, `capabilities`, `check`, `inspect`
and `verify`. It records the original result named by `verify`, not a copy in
the project root. It refuses a source checkout, inherited project context, missing
or relocated output, altered task or review instructions, human repair
intervention, unverified result, or unreviewed explanation. The reviewer
confirms scientific adequacy; the recorder never pretends that prose quality
can be inferred from a successful solve. Candidate version, source commit,
wheel, task, review, project source, result, transcript and explanation digests
are retained and cross-checked against the immutable trial contract, so an
older, edited or substituted successful trial cannot promote a newer release
candidate.
