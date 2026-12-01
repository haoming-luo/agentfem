# Delayed creep activation: admission protocol

The HT-06 source audit identifies activation after an initial loading phase.
Implement a generic material option, not a benchmark-specific load callback.
This is a separate increment after the frozen native regression at b6803195.

The [COMSOL HT-06 instructions](https://doc.comsol.com/6.3/doc/com.comsol.help.models.nsm.elastoplastic_creep/elastoplastic_creep.html)
gate the coefficient by physical time while separately specifying a small
time offset. These are different operations. Likewise, MOOSE's
[power-law implementation](https://mooseframework.inl.gov/docs/doxygen/modules/PowerLawCreepStressUpdate_8C_source.html)
uses `start_time` as a subtraction inside its time factor. Our
`activation_time` is intentionally not an alias for that clock-origin parameter.
Exact external replication must also match any regularization offset; the
present option supplies activation only. The COMSOL source is cached/hashed;
MOOSE's official page was read through the web tool, but direct archival
download returned HTTP 403 and no local-original hash is claimed.

## Contract

`activation_time` is a finite nonnegative time in the problem's physical time
unit. The default zero preserves existing execution and checkpoint identity.
It gates creep accumulation only: elasticity, thermal strain and plasticity
remain active. Before activation, existing creep history is retained, not reset.

For backward Euler over `[t0,t1]`, use the active duration
`max(0, t1 - max(t0, activation_time))` and evaluate the rate at physical `t1`.
Do not replace it by elapsed time since activation. A crossing increment uses
the endpoint stress and temperature over that active duration; it is not an
exact integration of a changing load. Place a time station at activation for
load-switch studies and check time refinement normally.

The same rule must apply to scalar, batched and simultaneous plastic/creep
updates. Inactive updates must avoid evaluating an irrelevant singular or
overflowing rate. Nonzero activation belongs in the serialized material
identity so checkpoint input mismatch is detected.

## Frozen checks

- Finite nonnegative input validation, default identity unchanged.
- Zero creep before/at activation; prior state retained and elastic tangent
  correct. Plastic flow remains possible in the joint route.
- At fixed final strain, a crossing update equals the ordinary material update
  over the active interval, with identical absolute endpoint time; compare
  stress/state at relative 1e-11, absolute 1e-12.
- Scalar/batch agreement for power-law and sinh laws, zero and nonzero stress.
- Consistent tangent direction differences away from material yield surfaces:
  relative 1e-5, absolute 1e-7 in the chosen MPa fixture.
- Temperature-dependent rate/expansion and joint plasticity retain the same
  interval semantics. Default-zero regression is unchanged.
- Public structural constant-load path: no pre-activation creep; accepted
  physical time remains continuous; restart matches an uninterrupted path.

Passing these checks does not complete HT-06: its tabulated plasticity, target
file and full cylinder comparison remain separate gates.

## Executed acceptance

The first 38 material-point checks passed, followed by 42 checks including
ordinary/portable structural restart and changed-activation identity rejection.
The broad source impact gate passed 201 tests. The isolated native installation
then passed 217 tests, including thermal expansion before activation, heated
cycles, previous variable-load references, sinh and joint plasticity. Two time-
unit conversion cases were added afterward and belong to the final source gate.

Wheel SHA-256:
`0d28a8120ef095827b3d1e7b21549158ee49b37f007ed7a6c65e5690f6e09e2f`.
All 496 packaged Python files match the current runtime source byte-for-byte.
The wheel is installed only in a temporary acceptance directory; the user's
daily environment is unchanged. Reports are the
`2026-11-30-creep-activation-*.xml` files under `evidence/creep/`.

The rate-change accuracy indicator also uses the active duration and absolute
start of that duration. Inactive windows do not evaluate a fictitious initial
singularity or reject an increment because a disabled creep rate changed.
No numerical tolerance was weakened. Complete source closure is recorded in
the current roadmap when that run finishes.

Final source closure passed: 7,895 tests, 265 conditional skips, zero failures;
`2026-11-30-final-source-regression.xml` also includes the two time-unit cases.

Two-rank installed acceptance also passes eight selected checks per rank,
including a new two-region path: activation at 0.04/0.08 s with observations
at 0.02/0.06/0.1 s. Each region retains zero accumulation until its own
activation, and both ranks accept the same physical clock. Existing rank-local
late-publication failures remain jointly rejected. Evidence:
`2026-11-30-activation-mpi-rank0.xml` and `rank1.xml`. This test was added after
the final source-suite collection and is recorded separately. The distributed
creep path remains experimental; this is not a change to its capability tier.

## Ordinary installed project

The same final wheel ran an unmodified copy of `examples/thermal_creep_life`
outside the repository through the installed `agentfem check`, `agentfem run
--name final-051`, and `agentfem verify .../result.json --json` commands. All
three exited successfully. An initial operator invocation of `python -m
agentfem` failed because the package has no module entry point; the documented
`agentfem` console command was used instead. No case change was needed.

The run completed 128 physical-time windows to 2 s and published 16-cell
standard fields plus co-located history. The saved descriptor reports 2 s;
the installed reader can apply a display-only displacement warp while retaining
stress and creep cell fields. Provenance verification returned no issues and
seal `sha256:0e8a5af6b8fe0825b0391c51c79dc378f18d9eb139c601e77f7e6e59cd4c780e`.
The numerical reference gates are the example's independent synthetic-damage
checks, not the provenance seal itself. No release or daily-environment
replacement was performed.
