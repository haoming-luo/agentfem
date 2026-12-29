# THER4M · mixed quadratic diffusion and three heat loads

[CEA example](https://www-cast3m.cea.fr/index.php?exemple=ther4m&page=exemples)
· [Pinned deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther4m.dgibi)
· [Digest](../inputs.csv)

A 1 × 4 × 6 m block conducts heat at 100 W/(m K). The base stays at
10 °C. Solve three **separate** steady problems: a top film at 15 W/(m² K)
and 200 °C, an inward top flux of 20 W/m², or a volume source of 100 W/m³
on the nodes of the upper layer. Other exposed surfaces are insulated.

The mesh has 101 nodes, 16 PY13, 2 CU20, 2 PR15 and 4 TE10 cells, and two
QUA8 top faces. At z = 2 and 4 m on the y ≥ 2 m side, one quadrilateral
meets two triangles. Their diagonal midpoint is not on the quadrilateral's
node list. `shared_nodes` ties identical IDs only; the temperature traces
need not coincide between nodes. The default matching mode must reject
this mesh. A one-dimensional continuum profile is not the discrete solution.

| Load | Probe | Printed °C | AgentFEM °C | Base heat removal (W) |
| --- | --- | ---: | ---: | ---: |
| Film | C4 (1, 4, 6) | 102.14 | 102.124887 | 5932.158398 |
| Flux | D4 (0, 4, 6) | 11.243 | 11.243220 | 80 |
| Source | D4 | 20.432 | 21.348699 | 890 |

The [deck's only numerical gate](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther4m.dgibi#L288-L305)
is |T(D4) − 20.4| / 20.4 ≤ 5% for the source in °C. The error is 4.65%.
This passes that gate but differs from the printed value. No fresh Cast3M
run is claimed.

## Why 890 W, not 800 W?

[CHALVS](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/chalvs.eso#L83-L138) converts the scalar
on VOLSOU to a nodal field. [CHAME2](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/chame2.eso#L166-L217)
maps those IDs to the model and [CHAME3](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/chame3.eso#L128-L140)
interpolates with the element shapes. Set 41 upper-layer nodes to 100,
the others to zero. Notably (0.5, 3, 4) is a tetrahedron diagonal node
outside VOLSOU. Quadratic interpolation can change sign in adjacent cells.

The seven upper cells contribute 800 W. Three terms come from below:

- The brick has mean source fraction ∫₀¹ t(2t−1) dt = 1/6: 200/3 W.
- Four pyramids have two source corners and the midpoint between them.
  In collapsed coordinates s = (1−z)u with u and z in [0,1], the source
  fraction is s(2s−1). With volume weight (1−z)², mean s = 3/8 and mean
  s² = 1/5. The mean fraction 1/40 gives 20/3 W across the four cells.
- Two tetrahedra each have three source corners and two source edge nodes.
  The mean fraction 3(−1/20) + 2/5 = 1/4 adds 50/3 W.

`check.py` integrates monomial products and gradients independently of
Basix. For a pyramid with 0 ≤ x,y ≤ 1−z the space is P₂ plus
{xy, x²y, xy²}/(1−z); the Q8 base fixes its centre value at −¼ per corner
and +½ per edge midpoint. Compare [TPY13A](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/tpy13a.eso#L72-L245)
after rotating and scaling its diamond base. A separate sensitivity check
used the published 27-point PY13 and [5-point TE10](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources/tte10a.eso)
rules in place of exact moments for those two cell types. The source probe
shifted to 21.35096 °C, not 20.432 °C. A cell-only source reproduces the
printed value to rounding but changes the power. The historical reason
for that value is unresolved.

## Reproduce

Copy the directory outside the checkout and use a serial installation.

```sh
agentfem check
agentfem run --run-id base --require-verified --json
agentfem run --run-id doubled --require-verified --json -- --flux 40
agentfem run --run-id omitted --require-verified --json -- --omit-interface
agentfem run --run-id cells --require-verified --json -- --cell-source
# The last two solves complete but must each exit 3.
python check.py outputs/mixed-heat/base/result.json outputs/mixed-heat/doubled/result.json \
    outputs/mixed-heat/omitted/result.json outputs/mixed-heat/cells/result.json
```

Doubling the prescribed flux doubles the rise in the flux case and removes 160 W.
The uniform-load check also tests both first moments and the signed nodal
loads. On each rectangular Q8 face a corner carries −1/12 of its power and
an edge midpoint +1/3. Shared nodes receive both contributions.
For a negative control replace only the assembled flux by
`args.flux * (1 + 0.5 * (6*t**2 - 6*t + 1))`, with `t = xyz[:, 0] / depth`.
This preserves the 80 W total and the 40 and 160 W·m moments; the largest
nodal mismatch is 8/3 W. Only `flux_nodal_error` should fail.

Omitting the interface nodes gives 19.333994 °C and 696.666667 W;
both source checks fail. Whole upper cells give 20.432199 °C and 800 W;
only the power check fails. All 12 CSV fields are checked at all nodes,
including reactions, against exact discrete moments (1e−8 W absolute,
maximum below 2.29e−10 W). The runs use identical geometry and material.
