# End moment on a cantilever plate

Use an AgentFEM environment with FEniCSx and the Track B shell field.
From this folder:

```sh
agentfem check
agentfem run --name bending
agentfem inspect
agentfem verify
```

Open the run's `results.xdmf` in the viewer. Use `U` to deform the plate.
Compare the XX component of `S_SP1` and `S_SP3` on the same scale.
The output contains the reference mesh; apply displacement only once.

The plate is 100 × 20 × 2 mm. The left edge is clamped. The right edge
carries a couple of 20 N mm **per mm of edge** about +Y (400 N mm total).
With E = 200,000 MPa and ν = 0 the curvature is 12 M / (E t³).
For the normal pointing along +Z, expect:

| Check | Expected |
| --- | ---: |
| Tip displacement Z | −0.75 mm |
| Tip rotation Y | 0.015 rad |
| Bending moment XX per unit width | 20 N |
| Stress XX at −t/2, 0, +t/2 | −30, 0, +30 MPa |
| Strain energy | 3 N mm |

Reverse the moment to reverse the displacement and stresses without changing
the energy. Double the thickness to divide deflection by eight and stress
by four. The analytical check uses small rotations and ν = 0. The integrity
check (`verify`) checks files, not the analytical solution.
