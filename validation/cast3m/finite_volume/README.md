# Cast3M finite-volume heat checks

**10 input hashes matched; no finite-volume replications claimed.** These
[decks](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi)
are the ten `equ_chaleur…VF…` entries in [inputs.csv](../inputs.csv).
Use the active `complet=FAUX` branches, not the refinement numbers in comments.

| Filename between `equ_chaleur` and `.dgibi` | Field and boundary data | PENT face scheme | nraff | Order p | Final error |
|---|---|---|---|---|---|
| 2D_VF | Harmonic xy polynomial, temperature at corner A, flux except two adjacent faces | DIAMANT | 0–3 | >1.5 | V < 1e−3 |
| 2D_VF2 | Different xy coefficients, temperature on one face near A, flux elsewhere | DIAMAN2 | 2–3 | >1.5 | V < 1e−3 |
| 2D_VFcyl | 2 ln r, annular sector, inner temperature, outer gradient 1, sides insulated | DIAMAN2 | 25–28 | >1.1 | V < 1e−2 |
| 3D_VFcyl | Same radial field, one extruded layer, insulated ends | DIAMAN2 | 25–28 | >1.1 | V < 1e−2 |
| 3D_VF2 | Harmonic xyz polynomial, temperature on f1, flux elsewhere | DIAMAN2 | 4–5 | >1.1 | V < 1e−2 |
| 3D_VF | exp(s), tensor diffusion with source (6+3s) exp(s), temperature/flux/mixed | MPFA | 1–4 | R | U < 1e−2 |
| 3D_VFconv | exp(s), same tensor, centred advection, zero source, changed mixed data | MPFA | 1–4 | R | U < 1e−2 |
| 3D_VFSYM | sin(πx) sin(πy) sin(πz/10), identity tensor, prescribed temperature | VFSYM | 0–5 | R | U < 1.6605e−2 |
| VF2_dirneummixte | exp(−x−y), tensor diffusion, one temperature face, one flux face, rest mixed | MPFA | 0–1 | R | V < 4e−3 |
| VF2_dirneuvfsym | Same field and tensor, temperature on left, flux elsewhere | VFSYM | 0–1 | R | V < 4e−3 |

Here s = x+y+z. All compare **cell centres**. V is volume-weighted RMS;
U is the unweighted relative Euclidean error. Fit p over all listed levels
using log(error) against log((volume / cell count)^(1/d)); R requires
`ENTIER(p+0.5)=2`. Each level also requires a maximum absolute value ≤1e−5
after one update: the RETN residual for DIAMANT/DIAMAN2, the second KRES
correction for MPFA/VFSYM. L∞ temperature error is printed, not gated.

One boundary trap: [dirneummixte lines 278–299](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/equ_chaleurVF2_dirneummixte.dgibi#L278)
omit the exponential factor in the single bottom QIMP flux. Keep that input
distinct from the exact normal flux −(1+x) exp(−x) on y=0.

[Cell topology, measures and residual assembly](../../../docs/reference/scientific_function_reference.md#agentfem-workflow-cell_neighborhood_topology)
are reusable. A least-squares cell gradient or FE heat solve does not reproduce
these face stencils, boundary closures or the `LAPN VF` balance.

**Independent FE control only.** [equ_chaleur2D](../equ_chaleur2D/README.md)
shares the first polynomial in local coordinates but imposes temperature
on all edges. Installed macOS wheel at `a64cdae6`: [field readback](../check_patch.py)
on `base` and `shift` gave Q2 nodal RMS 3.42e−15 and 3.98e−15 (147 nodes).
`omitted` removed xy and failed all ten Q2 checks, exit 3, as expected.
