# Field components: output/reader consistency gate

The axisymmetric structural check exposed an interpretation risk: the solver
uses tensor order `(r, theta, z)`, whereas the generic viewer's default tensor
labels are Cartesian. Numerical arrays are correct, but a label such as YY
cannot identify hoop stress unambiguously. Resolve this in the standard output
and reader, not in a case-owned postprocessor.

Use the existing field `processing` metadata for explicit component names.
For a declared axisymmetric Study, the result writer may supply its known
meridional vector and tensor basis when no explicit names are present. Do not
infer tensor-six ordering, arbitrary history meaning or material identity from
a field's name. A padded display-vector component is labelled as padding, not
as an additional solved displacement.

Store declarations in HDF5 metadata so XDMF Attribute nodes retain one DataItem
child and remain readable by independent readers. The optional declaration is
fixed for a time-series writer. Validate names/counts before publishing a frame.
Legacy artifacts without declarations keep their existing reader behavior;
explicit XML component declarations remain supported.

Acceptance:

- Actual axisymmetric triangular and quadrilateral results retain the same
  numerical S/U/PE arrays; axial ZZ matches the independent uniaxial reference,
  RR and hoop are correctly named and near zero.
- Arbitrary named state components survive writing/reading without being
  guessed as a standard stress tensor.
- Invalid counts/names fail before a frame is published; an existing accepted
  frame remains readable after a later rejected input.
- Names remain consistent across saved frames; XML declarations and HDF
  declarations must not silently contradict each other.
- VTK and the independent XDMF reader continue to read ordinary files; no
  numeric array conversion, node merging, smoothing or solver changes occur.
- Metadata inspection opens each referenced heavy-data file at most once per
  inspection, not once per field/frame. Do not load result arrays to read labels.

The first shared reader/writer and axisymmetric gate passed 71 tests with no
failures (`evidence/creep/2026-11-30-field-components-broad.xml`). This admission
currently covers the serial unified XDMF writer. Distributed DOLFINx and
composite-tetrahedral writers are separate routes; this evidence does not claim
that they publish these new declarations. Explicit labels take precedence over
the Study basis, and legacy unlabeled arrays retain their previous behavior.

The same field-label checks pass in the isolated native installed candidate's
102-test selection. The ordinary tabulated-J2 project also passes installed
check/run/verify without a project-owned writer. Candidate identity is in
`evidence/creep/2026-11-30-coaxial-native-candidate.json`; later source edits
are not covered by that frozen candidate.
