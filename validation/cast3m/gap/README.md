# THME3 · thermal expansion switches a boundary condition

[CEA example](https://www-cast3m.cea.fr/index.php?exemple=thme3&page=exemples)
· [Pinned deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/thme3.dgibi)
· [Digest](../inputs.csv)

THME3 is the THME2 physical problem under a different solution procedure.
It does not add a new material or a mechanical contact problem. The two
bars start 0.2 mm apart. When the left tip advances **more than 0.1 mm**,
the right tip acquires a prescribed temperature of 500 °C for the next
increment. The right bar cannot influence the left, so the two histories
can be computed in sequence. There is no force transfer.

Each bar has 10 × 1 QUA8 elements for heat and plane-strain elasticity.
The outer ends stay at 20 °C and have zero axial displacement. Transverse
displacement is zero throughout. Integrate the 46 specified increments
by backward Euler, without substeps. Use corner-interpolated temperatures
for thermal strain on QUA8 ([LINEAT](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/lineat.eso)).
The coefficients are constant: AgentFEM solves linear systems, not the
Cast3M NONLINEAIRE procedure itself.

The deck uses the nearest node to x = 0.12 m (x = 0.1202 m) for P9 but
x = 0.12 m for its error-function reference. Keep both coordinates. The
mean absolute relative temperature error in °C over **all** post-switch
samples must not exceed 5%. There is no score if the switch does not fire.

## Reproduce

Copy this project outside the checkout. Run in a serial PETSc installation.

```bash
agentfem check
agentfem run --run-id base --require-verified --json
agentfem run --run-id stiff --require-verified --json -- --young 4e11
agentfem run --run-id negative-alpha --require-verified --json -- --no-expansion
# The third command that runs a simulation must exit 3 (failed closure).
python check.py outputs/thermal-gap/base/result.json \
    outputs/thermal-gap/stiff/result.json outputs/thermal-gap/negative-alpha/result.json
```

| Run | First switch | P9 error, 27 post-switch samples | Verification |
| --- | ---: | ---: | --- |
| base | 83 s | 4.213875% | passed |
| stiff (2E) | 83 s | 4.213875% | passed |
| negative-alpha (α = 0) | none | not applicable | rejected as expected |

At 82 and 83 s the left tip advances 99.443 and 100.046 µm. Doubling E
cannot change free axial expansion; suppressing expansion preserves the
left temperature but keeps P9 at 20 °C. Both controls keep the same thermal
inputs and event rule. All three solves completed.

`check.py` independently assembles one-dimensional quadratic mass and
conductivity matrices. Zero axial stress and zero lateral strains give
axial strain α ΔT (1+ν)/(1−ν). At every one of 47 stations it checks both
tip displacements (1e−12 m) and temperatures 20 mm from each inner end
(1e−8 K). Maximum differences over the three runs were 1.36e−18 m and
1.99e−12 K. This is a discrete cross-check, not a new Cast3M run.

Installed macOS arm64 CPython 3.11 wheel SHA-256:
`a61c43818b4f179a4b54a7973805741c76d12582ab6d67cb88ff4cc64ce7d068`.
Only the four histories are published, not two-dimensional field archives.
