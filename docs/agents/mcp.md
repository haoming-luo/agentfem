# Connect AgentFEM with MCP

AgentFEM MCP is AgentFEM's official, lightweight connection to
Codex, Claude, or another Model Context Protocol host. It is not an AI model
or a separate simulation product; AgentFEM remains the finite-element engine.

```text
AI agent → seven typed MCP tools → AgentFEM CLI
         → Study → Model → Step → SimulationResult
         → FEniCSx / PETSc / MPI
```

Read the connected adapter's tool schemas. For a completed run, use
`result_summary` if present. Request the named record only for missing detail.
If the adapter offers no summary option, use its existing read tool; CLI
options are not automatically MCP parameters. A failed or paused run is
not a request to launch a second solve.

For remote work, check the connected tool list first. The
[remote commands](../reference/project_handoff.md#run-a-project-remotely)
are CLI operations. A host with terminal access can use them on an explicitly
selected target. After a disconnect, query the original ID before taking
another action.

## Install for Codex

Install AgentFEM first and confirm `agentfem doctor`. Then choose the project
root the agent may access:

```bash
codex mcp add agentfem \
  --env AGENTFEM_MCP_ROOTS=/absolute/path/to/AgentFEMProjects \
  -- uvx --from agentfem-mcp agentfem-mcp
codex mcp list
```

The adapter is published on
[PyPI](https://pypi.org/project/agentfem-mcp/) and discoverable through the
[official MCP Registry](https://registry.modelcontextprotocol.io/?q=io.github.haoming-luo%2Fagentfem)
under `io.github.haoming-luo/agentfem`.

## Open in a desktop client

On macOS or Linux, a supporting desktop client can open the tiny
[AgentFEM 0.1.0 MCPB bundle](https://github.com/haoming-luo/agentfem-mcp/releases/download/v0.1.0/AgentFEM-0.1.0.mcpb)
and ask for the single project folder AgentFEM may use. The bundle installs
only the official connection from PyPI; it does not duplicate or replace the
AgentFEM scientific runtime. The Windows MCP setup still uses WSL2.
For the standalone CLI, see [native Windows setup](../windows_agent_installation.md#native-windows-conda).

The companion
[SHA-256 file](https://github.com/haoming-luo/agentfem-mcp/releases/download/v0.1.0/AgentFEM-0.1.0.mcpb.sha256)
lets an agent verify the download before opening it.

Begin with a concrete request:

> Use AgentFEM to create, validate, run, verify, and briefly explain a 2D
> cantilever. Keep the project and result paths visible.

The adapter discovers the normal AgentFEM executable, including the documented
Complete Runtime and common conda environments. If a desktop host cannot see
it, set `AGENTFEM_COMMAND` to the absolute executable path.

## Why the surface is small

### Focused discovery (development adapter)

The next adapter supports `describe_system(topic="workflow")` and
`describe_system(api="fields.displacement")`. These read one installed contract
without running a case or repeating environment checks. The default remains a
compact runtime summary; request `detail="full"` only for a full audit. Missing
items in a scoped reply do not mean unsupported physics. Concrete Step options
are checked by AgentFEM's provider contract when building the model.

These arguments are not in the published 0.1.0 bundle. Inspect the connected
tool schema first. If the runtime lacks scoped queries, consult its installed
help or explicitly request full discovery; do not upgrade it automatically.
The core CLI additionally supports `capabilities --task "载荷—位移曲线" --json`
for installed task recipes. Use this CLI when the connected adapter has no
task-query argument; core support does not imply that an older adapter exposes
the same option. Both return the core's existing contracts rather than a
second scientific registry.
Tool failures carry MCP `isError` and structured error details. A successfully
read run record may itself report a failed simulation; that is still useful
status evidence, not a reason to resubmit automatically.

`submit_run` already performs preflight. Use `validate_project` for an editing
check, not as a compulsory duplicate immediately before every submission.
Reading existing results does not require creating or running a project.

### One workflow

The adapter exposes seven lifecycle tools: describe the runtime, create a
project, validate it, inspect it, submit a run, read run status, and read a
result. The surrounding agent already has normal file-editing ability; MCP
does not duplicate materials, elements, or every solver option as hundreds of
fragile tools.

Numerical work runs in a separate process so PETSc and MPI do not enter the
agent host's lifetime. Paths must remain under approved roots, no shell command
is accepted, and the server cannot access the network. A successful process is
reported as `completed`; it becomes `verified` or `validated` only when the
AgentFEM result contains the corresponding evidence.

See the [public interface repository](https://github.com/haoming-luo/agentfem-mcp)
for Claude-compatible configuration, security boundaries, release evidence,
and the portable AgentFEM workflow Skill.
