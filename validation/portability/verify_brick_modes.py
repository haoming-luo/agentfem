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

    def modes(count, density):
        mass = operators.mass_operator(motion, density=density, measure=full)
        return model.step(target=motion, K=stiffness, M=mass, modes=count)

    basis = dynamics.search_modes(modes(9, steel.density), method="lanczos", frequencies_hz=0.)
    hz = basis.frequencies
    # Same geometry and stiffness: quadrupling density must halve every frequency.
    heavy = dynamics.search_modes(modes(9, 4*steel.density), method="lanczos", frequencies_hz=0.)
    np.testing.assert_allclose(2*heavy.frequencies, hz, rtol=1.e-9, atol=0.)

    bands = []
    pair = modes(2, steel.density)
    for low in (0., 50., 100.):
        high = low + 50.
        found = dynamics.search_modes(pair, method="interval", frequencies_hz=(low, high),
                                      interval_selection="lowest")
        inside = hz[(hz > low) & (hz <= high)]
        np.testing.assert_allclose(found.metadata["candidates_hz"], inside, rtol=2.e-7, atol=0.)
        np.testing.assert_allclose(found.frequencies, inside[:2], rtol=2.e-7, atol=0.)
        bands.append(found.metadata["candidates_hz"])
    np.testing.assert_equal([len(b) for b in bands], [2, 3, 2])
    xyz, shapes = basis.nodal_values(motion)
    tip = shapes[np.isclose(xyz[:, 0], 10.)]
    np.testing.assert_equal(tip.shape, (8, 3, 9))
    # Distinguish the omitted second strong-axis bend from the axial pole.
    for pole, axis in ((5, 2), (6, 0)):
        v = tip[:, :, pole-1]
        if abs(v[:, axis].mean()) <= .5*np.max(abs(v)):
            raise AssertionError(f"Unexpected tip motion at pole {pole}.")

    selected = np.array([f for band in bands for f in band[:2]])
    targets = np.array([8.391, 16.78, 52.52, 59.75, 105., 129.6])
    errors = abs(selected - targets) / targets
    np.testing.assert_equal(errors < .01, [True, False, False, False, False, False])
    return dict(version=__version__, platform=sys.platform, assembly=mode, spectrum_hz=hz.tolist(),
                bands_hz=bands, selected_hz=selected.tolist(), max_residual=float(max(basis.residual_norms)),
                theory_hz=targets.tolist(), relative_errors=errors.tolist(),
                theory_passed=(errors < .01).tolist())


def compare(paths):
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if len(reports) < 2:
        raise ValueError("Supply a reference and at least one other report.")
    reference = reports[0]
    for row in reports:
        if row["version"] != reference["version"] or len(row["spectrum_hz"]) != 9:
            raise AssertionError("Version or pole count mismatch.")
        for i, (a, b) in enumerate(zip(reference["spectrum_hz"], row["spectrum_hz"], strict=True), 1):
            if not math.isfinite(b) or b <= 0. or not math.isclose(a, b, rel_tol=1.e-9):
                raise AssertionError(f"Pole {i}: {a} vs {b} Hz")
        if [len(b) for b in row["bands_hz"]] != [2, 3, 2] or not 0 <= row["max_residual"] <= 1.e-7:
            raise AssertionError("Unexpected band counts or eigenpair residual.")
        for i, band in enumerate(row["bands_hz"]):
            for value, expected in zip(band, reference["bands_hz"][i], strict=True):
                if not math.isclose(value, expected, rel_tol=2.e-7):
                    raise AssertionError(f"Band {i+1}: {value} vs {expected} Hz")
        if row["selected_hz"] != [f for band in row["bands_hz"] for f in band[:2]]:
            raise AssertionError("Expected the two lowest poles per band.")
        if row["theory_passed"] != [True, False, False, False, False, False]:
            raise AssertionError("Unexpected theoretical verdict.")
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
