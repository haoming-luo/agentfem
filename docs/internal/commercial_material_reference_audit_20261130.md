# Next commercial-reference comparisons: equation audit

Original official HTML pages for HT-05 and HT-06 are retained outside the
repository with hashes in `evidence/creep/sources-051.json`. These findings
select the next numerical work; neither is an executed commercial cross-check.

## HT-05: cyclic viscoplasticity

The [COMSOL example](https://doc.comsol.com/6.3/doc/com.comsol.help.models.nsm.lemaitre_chaboche_viscoplastic_model/lemaitre_chaboche_viscoplastic_model.html)
uses an overstress flow law, isotropic softening, and a recovery coefficient
that evolves with accumulated inelastic strain. It cites Lemaitre and Chaboche,
*Mécanique des matériaux solides*, second edition, 2001.

Our `ChabocheCombinedHardening` is a rate-independent return with constant
recovery coefficients and nonnegative isotropic saturation. Adding a Norton
branch does not turn that model into the published unified viscoplastic law.
Do not fit its parameters to impersonate the reference. A future comparison
needs the exact rate/softening/recovery contract, independently checked local
integration and event-aligned loading; it is not a 0.5.1 acceptance shortcut.

## HT-06: combined plasticity and creep

The [COMSOL cylinder example](https://doc.comsol.com/6.3/doc/com.comsol.help.models.nsm.elastoplastic_creep/elastoplastic_creep.html)
uses tabulated isotropic hardening, radial temperature history, delayed creep
activation and pressure reversal. Its target file is named
`elastoplastic_creep_target.txt`. The page warns that recovered coarse-grid
plastic-strain values can decrease even though accumulated point history does
not. Compare point history and recovered nodal values separately.

At the initial audit, the table object existed but the combined creep route's
plain J2 branch supported only linear hardening. The Chaboche branch requires
a positive backstress modulus; a tiny artificial modulus would change the
model. The resulting development tasks were a reusable tabulated-J2 return,
tangent checks at/away from table knots, and activation without resetting the
physical clock. Those generic capabilities are now verified below. The original
target table and its terms are still needed before freezing the full cylinder
comparison gates. Do not substitute digitized plot values for that table.

The subsequent [activation increment](creep_activation_protocol_20261130.md)
now supplies the generic physical-time gate, including joint plasticity,
adaptive accuracy and restart tests. The target-table gap remains. The later
[tabulated-J2 increment](tabulated_j2_protocol_20261130.md) now verifies the
generic return map, structural equilibrium and coupled restart; it does not
promote the full commercial cylinder comparison.
The source also uses a 1 ms regularization offset in the time-hardening law.
That offset is not activation, and is not silently supplied by the new option.
Match the published time-factor definition before attempting its exact curves.

## Product decision

Keep the independently verified Norton, relaxation, thermal-cycle and life
workflows available now. Queue these two references by their actual missing
capabilities; do not delay current fixes for another material-fitting exercise.
The source cache is evidence, not an installed runtime dependency.

Bounded follow-up during closure rechecked the official application 12397
page and exact target filename. Public search still exposes the documentation,
not the target table. Two direct requests for the download index terminated
with a connection reset; the browser-indexed page did not expose a downloadable
target link. This is an acquisition gap, not a failed numerical comparison.
No account was created, no login bypass attempted and no plotted coordinates
were substituted for the original data. Keep this outside the current release
gate while the independent generic material/structure checks remain available.
