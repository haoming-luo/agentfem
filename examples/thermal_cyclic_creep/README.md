# Thermal hold and reversal

Run `agentfem run --name demo` in this directory with a version exposing
`constitutive.CreepPlasticityMaterial`. The case uses only public modeling
interfaces; no project solver, generated adapter or AI runtime is required.
The project declares its required APIs; `agentfem check` checks these against
the installed software before a run.

This small serial 3D example uses **synthetic** parameters, an insulated
heat-transfer solve (800 to 900 K), and axial loading, hold and reversal. It
demonstrates simultaneous creep and Chaboche plasticity through the existing
physical-time implicit Step. Heat and mechanics share a mesh and accepted
physical time; the coupling is one-way, with no mechanical heat feedback.
The model explicitly declares N-mm-MPa-s with kelvin temperature; constitutive
and thermal coefficients are synthetic values in that consistent system, not
SI values silently converted by the solver. Time histories retain seconds.
The uniform heat solution is `T(t)=800+25t` for the declared synthetic heat
capacity/source. The output contains separate CE/CEEQ, PE/PEEQ,
backstress, stress and energy histories, a final visualization and checkpoint.

The selected `gauge` integration point also records co-located `gauge.S`,
`gauge.E`, `gauge.CE`, `gauge.PE`, `gauge.ALPHA` and `gauge.TEMP` histories at
every accepted mechanical time. `cell=0, point=0` selects the original cell
and its reference quadrature point, not its centroid or a nodal probe. This
uses `results.material_point`; recording is independent of visualization cadence.

Open `outputs/<run>/results.xdmf` for the final fields. `result.json` retains
the accepted point histories and declared units; `final.npz` retains the
restart state. The mechanical ledger excludes prescribed thermal energy
transfer. This example demonstrates serial small-strain response, not a
calibrated life prediction; refine physical increments for quantitative use.
