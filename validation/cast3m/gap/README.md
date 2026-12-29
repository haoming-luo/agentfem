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

`--switch-clearance` is the **remaining** gap in metres, not the required
travel. The first sampled instant with `left_tip > gap - switch_clearance`
triggers the switch. Equality does not count. Both lengths are recorded in
`scientific_inputs`; the clearance must be positive and less than the gap.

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
The two project checks require a switch with later samples and test P9
relative to that event. A delayed switch can still pass this temperature
test. Use the independent check below to verify the first crossing.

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

Optional fourth run: increase the clearance from 100 to 101 µm. The required
travel drops from 100 to 99 µm, so the switch should fire one sample earlier.

```bash
agentfem run --run-id earlier --require-verified --json -- --switch-clearance 0.000101
python check.py outputs/thermal-gap/base/result.json \
    outputs/thermal-gap/stiff/result.json outputs/thermal-gap/negative-alpha/result.json \
    outputs/thermal-gap/earlier/result.json
```

| Run | First switch | Later samples | P9 error | Verification |
| --- | ---: | ---: | ---: | --- |
| base | 83 s | 27 | 4.213875% | passed |
| stiff (2E) | 83 s | 27 | 4.213875% | passed |
| negative-alpha (α = 0) | none | 0 | not applicable | rejected as expected |
| earlier (101 µm) | 82 s | 28 | 4.142246% | passed |

At 81, 82 and 83 s the left tip advances 98.836, 99.443 and 100.046 µm.
Doubling E cannot change free axial expansion; suppressing expansion
preserves the left temperature but keeps P9 at 20 °C. All four solves
completed. In a separate copy, halving the imposed temperature rise
(500 → 260 °C at the hot end) limited the travel to 66.838 µm and failed
the closure check, as expected.

`check.py` independently assembles one-dimensional quadratic mass and
conductivity matrices. Zero axial stress and zero lateral strains give
axial strain α ΔT (1+ν)/(1−ν). The checker integrates this strain at all
47 stations, finds the first strict crossing independently and starts the
right bar from that station. It checks both tip displacements (1e−12 m),
both temperatures 20 mm from the inner ends (1e−8 K) and the P9 score.
Maximum differences over the four runs were 1.362e−18 m and 1.99e−12 K.
This is a discrete cross-check, not a new Cast3M run.

Installed macOS arm64 CPython 3.11 wheel SHA-256:
`717ecb89b2d5ec31896afa366d10a45e801b78bb53673460a87ad3a163845595`.
Only the four histories are published, not two-dimensional field archives.
