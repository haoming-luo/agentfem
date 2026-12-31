# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed Hex20 parity control, not a claim of agreement with slender-beam theory.

CEA input: https://www-cast3m.cea.fr/index.php?exemple=dyna8&page=exemples
Run with "petsc|windows|emulate report.json"; compare with "--compare a.json b.json ...".
The Windows and emulation modes use the adjacent verify_installed.py JIT guard.
"""

import json
import math
from pathlib import Path
import sys


# Same clamped 10×1×1 S2 solid, computed independently by
# validation/cast3m/diagnostics/dyna8/solid.py (not the six beam targets).
_SOLID = (8.471963456765659, 16.51678775211641, 51.02866234235588,
          65.70212406386553, 90.11612234757808, 130.4885179246055,
          135.2400889115441, 197.6815561115517, 216.61392319497023)
_FAMILIES = "YZYTZXYTZ"  # X axial, Y/Z bending, T torsion
_BANDS = ((0., 50.), (50., 100.), (100., 150.))
_THEORY = (8.391, 16.78, 52.52, 59.75, 105., 129.6)


def _tip_families(yz, tip):
    """Project each end trace onto rigid translations and unit-RMS twist about X."""
    import numpy as np

    y, z = (yz - yz.mean(axis=0)).T
    twist = y @ tip[:, 2, :] - z @ tip[:, 1, :]
    motions = np.vstack((tip.mean(axis=0), twist / (len(y)*np.sqrt(np.mean(y*y + z*z)))))
    peak = np.max(abs(tip), axis=(0, 1))
    if not np.all(np.max(abs(motions), axis=0) > .5*peak):
        raise AssertionError("Unresolved tip motion")
    return "".join("XYZT"[i] for i in np.argmax(abs(motions), axis=0))


def measure(mode):
    if mode != "petsc":
        from verify_installed import guard
        guard(mode)
    import dolfinx
    import numpy as np
    import ufl
    from agentfem import __version__, constitutive, dynamics, elements, fields, mesh, models, operators, studies

    if dolfinx.has_petsc != (mode == "petsc"):
        raise RuntimeError("Requested assembly route unavailable.")
    solid = mesh.cuboid((0., 0., 0.), (10., 1., 2.), (10, 1, 1))
    study = studies.modal_solid(dimension=3)
    model = models.create(mesh=solid, study=study)
    motion = model.field(fields.displacement(solid, element=elements.hex20_displacement_element()))
    steel = model.material(constitutive.isotropic_elastic(young=210.e9, poisson=.3, density=7800.))
    model.fix(motion, on=mesh.face(solid, axis="x", value=0.))
    full = ufl.dx(degree=4)
    stiffness = operators.elastic_stiffness(motion, steel, study=study, measure=full)

    def modes(count, density, **options):
        mass = operators.mass_operator(motion, density=density, measure=full)
        return model.step(target=motion, K=stiffness, M=mass, modes=count, **options)

    basis = dynamics.search_modes(modes(9, steel.density), method="lanczos", frequencies_hz=0.)
    hz = basis.frequencies
    # Same geometry and stiffness: quadrupling density must halve every frequency.
    heavy = dynamics.search_modes(modes(9, 4*steel.density), method="lanczos", frequencies_hz=0.)
    np.testing.assert_allclose(2*heavy.frequencies, hz, rtol=1.e-9, atol=0.)

    # Check the ordinary modal Step separately from band extraction.
    # It uses the same pencil and must not depend on the dense search limit.
    shifted = {}
    for target in (None, 68.):
        result = modes(2, steel.density, target_frequency=target).solve_result()
        response = np.asarray(result.quantity("frequencies"))
        nearest = np.argsort(abs(hz**2 - (target or 0.)**2))[:2]
        np.testing.assert_allclose(response, np.sort(hz[nearest]), rtol=1.e-9, atol=0.)
        shifted[str(target)] = response.tolist()

    bands = []
    pair = modes(2, steel.density)
    for low, high in _BANDS:
        found = dynamics.search_modes(pair, method="interval", frequencies_hz=(low, high),
                                      interval_selection="lowest")
        if (found.metadata["selected_positions"] != [0, 1]
                or not found.metadata["selected_clusters_complete"]):
            raise AssertionError("Wrong positions or incomplete modal cluster in this band")
        inside = hz[(hz > low) & (hz <= high)]
        np.testing.assert_allclose(found.metadata["candidates_hz"], inside, rtol=2.e-7, atol=0.)
        np.testing.assert_allclose(found.metadata["omitted_hz"], inside[2:], rtol=2.e-7, atol=0.)
        np.testing.assert_allclose(found.frequencies, inside[:2], rtol=2.e-7, atol=0.)
        bands.append(found.metadata["candidates_hz"])
    np.testing.assert_equal([len(b) for b in bands], [2, 3, 2])
    xyz, shapes = basis.nodal_values(motion)
    end = np.isclose(xyz[:, 0], 10.)
    tip = shapes[end]
    np.testing.assert_equal(tip.shape, (8, 3, 9))
    families = _tip_families(xyz[end, 1:3], tip)

    selected = np.array([f for band in bands for f in band[:2]])
    targets = np.array(_THEORY)
    errors = abs(selected - targets) / targets
    row = dict(version=__version__, platform=sys.platform, assembly=mode, spectrum_hz=hz.tolist(),
               tip_families=families, bands_hz=bands, selected_hz=selected.tolist(), shifted_hz=shifted,
               max_residual=float(max(basis.residual_norms)), theory_hz=targets.tolist(),
               relative_errors=errors.tolist(), theory_passed=(errors < .01).tolist())
    _validate(row)
    return row


def _validate(row):
    """Check each receipt independently: two identical mistakes are not parity."""
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    def matches(actual, expected, rtol):
        return len(actual) == len(expected) and all(
            finite(x) and math.isclose(x, y, rel_tol=rtol) for x, y in zip(actual, expected)
        )

    hz = row["spectrum_hz"]
    if not matches(hz, _SOLID, 1.e-9):
        raise AssertionError("Spectrum differs from the independent solid modes")
    if "shifted_hz" in row:  # Earlier reports predate the sparse modal step.
        for target in (None, 68.):
            pair = sorted(_SOLID, key=lambda f: abs(f*f - (target or 0.)**2))[:2]
            if not matches(row["shifted_hz"][str(target)], sorted(pair), 1.e-9):
                raise AssertionError("Wrong shifted modes")
    if "tip_families" in row and row["tip_families"] != _FAMILIES:
        raise AssertionError("Unexpected tip modes")
    if not finite(row["max_residual"]) or not 0 <= row["max_residual"] <= 1.e-7:
        raise AssertionError("Invalid eigenpair residual")
    bands = row["bands_hz"]
    if len(bands) != len(_BANDS):
        raise AssertionError("Expected three frequency bands")
    for (low, high), band in zip(_BANDS, bands):
        inside = [f for f in hz if low < f <= high]
        if not matches(band, inside, 2.e-7):
            raise AssertionError(f"Wrong candidates in ({low}, {high}] Hz")
    selected = [f for band in bands for f in band[:2]]
    if row["selected_hz"] != selected:
        raise AssertionError("Expected the two lowest poles per band")
    if row["theory_hz"] != list(_THEORY):
        raise AssertionError("Changed beam targets")
    errors = [abs(f-t)/t for f, t in zip(selected, _THEORY, strict=True)]
    if not matches(row["relative_errors"], errors, 0.):
        raise AssertionError("Inconsistent theoretical errors")
    verdict = [e < .01 for e in errors]
    if (any(type(v) is not bool for v in row["theory_passed"])
            or row["theory_passed"] != verdict or verdict != [True] + [False]*5):
        raise AssertionError("Unexpected theoretical verdict")


def compare(paths):
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if len(reports) < 2:
        raise ValueError("Supply a reference and at least one other report.")
    for row in reports:
        _validate(row)
        if row["version"] != reports[0]["version"]:
            raise AssertionError("Version mismatch")
    for key, tol in (("spectrum_hz", 1.e-9), ("bands_hz", 2.e-7)):
        arrays = [r[key] if key == "spectrum_hz" else [f for b in r[key] for f in b] for r in reports]
        for i, column in enumerate(zip(*arrays, strict=True), 1):
            if not math.isclose(min(column), max(column), rel_tol=tol):
                raise AssertionError(f"{key}[{i}]: {min(column)} vs {max(column)} Hz")
    print(f"{len(reports)} reports: nine poles agree; one of six theoretical checks passes.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(sys.argv[2:])
    else:
        route, output = sys.argv[1:]
        if route not in ("petsc", "windows", "emulate"):
            raise ValueError("Choose petsc, windows or emulate.")
        payload = measure(route)
        Path(output).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print("Hex20 spectrum and band selection verified. Theory: 1/6 passed; 5/6 failed.")
