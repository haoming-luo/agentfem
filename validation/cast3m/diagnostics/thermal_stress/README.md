# LE11 · reconcile a direct corner stress and a recovered nodal stress

Run `python check.py` in a serial installation with JIT. The geometry is
in metres and the prescribed temperature rise is r + z in K. Both end
faces have zero axial displacement. A = (1, 0) and B = (1.4, 0) in (r, z).
The [CEA check](https://www-cast3m.cea.fr/index.php?exemple=elas11&page=exemples)
is −105 MPa ±2% at A. The [2026 archive](https://github.com/Pyrucast/pyrucast/blob/fc0372b3aacc1e3c6377f8b55f67d971361bc3e1/validation/01_elasticity/elas11/castem2026.json)
is a second comparison, not the acceptance target. No new Cast3M run.

Same 2 × 10 topology throughout. Each row changes one choice relative
to the previous row. These effects need not be additive in another order.

| Change | Axial stress A (MPa) | Radial displacement B (µm) |
| --- | ---: | ---: |
| Original Q9, direct corner | −104.643453 | 766.816718 |
| 3 × 3 Gauss integration | −104.644075 | 766.816501 |
| Q8 displacement | −103.369595 | 767.084117 |
| Linearize mid-edge temperatures | −103.485733 | 766.364552 |
| Interior chord midpoints, exterior arcs unchanged | −103.517082 | 766.757966 |
| Local Q8 projection, physical axisymmetric weights | −103.435923 | 766.757966 |
| Archive | −103.435923 | 766.757966 |

The largest shift is the displacement interpolation (+1.274481 MPa).
The final projection contributes +0.081159 MPa; it cannot change the
displacement. Both the original and aligned routes satisfy the CEA check.
Reversing the temperature rise reverses both observables and fails that
check, even though the solver converges. No change to the solver is needed.

The [pinned Cast3M sources](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39/sources)
specify the QUA8 stiffness/stress integration (`elquoi.eso`), mapped
corners and internal midsides (`g2po4c.eso`, `changs.eso`), temperature
linearization (`theta.eso`, `lineat.eso`) and the element-local normal
equations (`ch1ch2.eso`). The script solves the weighted fit directly,
with weights proportional to quadrature weight × radius × |det J|.
A has only one incident cell so there is no interelement averaging.

Independent control: NumPy nodal polynomials from a Vandermonde matrix
(tensor quadratic basis, removing the biquadratic cross term for Q8),
complex-step derivatives, dense axisymmetric BᵀCB assembly and equivalent
thermal load. The first control used 6 × 6 quadrature; the rest used 3 × 3.
The script checks all five pairs of stress readings and displacements
against those independent results at 1e−9 relative tolerance.

Installed macOS arm64 CPython 3.11.15 wheel SHA-256
`85d0658c7c19f0730f6fc4f90593db6ae77ec7175dde89b809b908152416eb71`.
The [registered input](../../inputs.csv) is elas11.dgibi. The earlier
AgentFEM case SHA-256 was
`8ab08c1c70d490f66867ab31b0605fbd4be6cd7946fef5458822764bd5fc4e47`.
