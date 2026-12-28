# GDEP5 · tensile curve under large extension

Use the [pinned deck](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/gdep5.dgibi)
identified by [digest](../inputs.csv). The material block specifies
**plasticity**, despite the elastic heading. This revision supplies the
rational curve through TRAC. The [CEA web example](https://www-cast3m.cea.fr/index.php?exemple=gdep5&page=exemples)
uses ECRO instead, with a separate conversion to plastic strain.

Three full-integration Hex8 bricks fill a 1 × 1 × 3 m bar. Both end
faces have prescribed axial displacement; three additional point constraints
remove rigid motions. The original law prescribes 3 m at load factor 1 but
stops at **0.2**, or 0.6 m. Retain the 100 increments of 0.002.

The supplied engineering points are (0, 0), (0.002, 420 MPa) and
(0.2, 618 MPa). Convert the **points**, then interpolate linearly in
log strain and true stress. The elastic modulus is the initial slope of
this converted curve. The isotropic hardening modulus uses plastic strain,
not total strain. Both deck limits are 1%:

- Compare Cauchy von Mises stress with the reference at the measured
  PEEQ plus elastic axial strain recovered from Cauchy stress. Divide
  the largest absolute difference by the largest sampled reference.
- Integrate the signed difference by trapezoids on the same abscissae.
  Take the absolute value and divide by the area under the full input curve.

## Reproduce

Copy this project outside the checkout and use one rank with PETSc.

```bash
agentfem check
agentfem run --run-id base --require-verified --json
agentfem run --run-id half --require-verified --json -- --travel .3
agentfem run --run-id engineering --require-verified --json -- --engineering
# The engineering control must exit 3: converged, both criteria failed.
python check.py outputs/tensile-bar/base/result.json \
    outputs/tensile-bar/half/result.json outputs/tensile-bar/engineering/result.json
```

| Run | Final force (MN) | Final Mises (MPa) | Stress error | Area error |
| --- | ---: | ---: | ---: | ---: |
| base | 618.000 | 740.556 | 0.139548% | 0.111392% |
| half | 533.476 | 586.170 | 0.110440% | 0.042591% |
| engineering | 500.268 | 599.635 | 19.142368% | 12.263419% |

Halving the travel does not halve the stress: the bar still yields.
The negative control omits the conversion in the material only.
Neither control changes the acceptance curve.

## Independent check and scope

AgentFEM uses its existing multiplicative Hencky J2 model, not Cast3M's
updated Lagrangian algorithm. In monotone uniaxial tension its Kirchhoff
stress τ follows the elastic and hardening segments versus ln λ. With
λ = 1 + u/3, elastic strain e = τ/E and plastic strain p = ln λ − e,
the lateral stretches are exp(−νe − p/2). Thus J = exp((1−2ν)e).
At full travel τ reaches 741.6 MPa, while Cauchy stress τ/J is slightly
lower. Force is τ times the initial area divided by λ. The optional F(U)
plot in the input is not a deck acceptance criterion.

`check.py` reads the three result manifests and their histories. It checks
the two scores, end displacement, both signed reactions and every component
of F, Cauchy stress and PEEQ at all 24 points over 101 stations. Across all
runs the largest differences were 0.00370 Pa, 0.000251 N, 1.12e−16 m,
2.56e−14 in F and 3.11e−14 in PEEQ. The absolute limits are 1 Pa, 1 N,
1e−12 m and 1e−10 for the dimensionless fields. This is a reproduction
of the numerical tests, not a new Cast3M run.

Installed macOS arm64 CPython 3.11 wheel SHA-256:
`a61c43818b4f179a4b54a7973805741c76d12582ab6d67cb88ff4cc64ce7d068`.
