# 0.5.2: contact recovery and fixed-plane MPI

An implicit solid J2 calculation can retry a recoverable contact trial without
losing its last accepted material state. If the geometry or model is not
supported, the solver stops with a reason rather than repeatedly cutting the step.

Run the same project on one or more ranks. The verified MPI contact route uses
one fixed frictionless analytical plane, scalar penalty, CG1 tetrahedra and
ordinary strong boundary conditions. Resume using the same contact partition
and rank count. [Scope, reference answer and reproduction instructions](guide/incremental_numerical_controls.md#fixed-plane-j2-contact-on-mpi).

For a first installation, reuse a compatible FEniCSx environment or install
AgentFEM and FEniCSx together. Selecting a mirror changes the package source,
not the steps. [Installation guide](get_started/index.md).

This release does not include the beam or shell development branch.
