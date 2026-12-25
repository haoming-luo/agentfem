# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Check installed dispatch, pointwise fallback and binary identity without a source overlay."""
from hashlib import sha256
from importlib import machinery, metadata
import json
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch

import numpy as np


def binary_identity(module):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path(sys.prefix).resolve())
    assert any(path.name.endswith(s) for s in machinery.EXTENSION_SUFFIXES)
    return {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def check_sheet(measurements=None):
    """Admit aligned points only. Verify both routes against the 3D return."""
    from agentfem import _hill_surface
    from agentfem.constitutive import Hill48Plasticity, _surface_material as surface
    from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput

    law = Hill48Plasticity(young=206000., poisson=.3,
                           ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.),
                           plastic_strain=(0., .005, .04), yield_stress=(167., 185., 230.))
    old = np.repeat(np.eye(3)[None], 5, axis=0)
    new = old.copy()
    new[:, 0, 0] = [1., 1.001, 1.008, .998, 1.004]
    state = np.repeat(law.state_schema.initial_state()[None], 5, axis=0)
    state[[1, 3], 2] = [.001, -.002]
    request = MaterialPointArrayBatchInput(old, new, state, law.state_schema, 1., .1)
    reference = surface._reference_surface_batch(law, request, 1.e-13)
    with patch.object(_hill_surface, "batch", wraps=_hill_surface.batch) as native, \
            patch.object(surface, "_reference_surface_batch",
                         wraps=surface._reference_surface_batch) as fallback:
        mixed = law._plane_stress_batch(request, 1.e-13)
    native.assert_called_once()
    fallback.assert_called_once()
    accepted = native.call_args.args[4][:, 52] > 0.
    np.testing.assert_array_equal(accepted, [True, False, True, False, True])
    np.testing.assert_array_equal(fallback.call_args.args[1].state_old, state[~accepted])
    errors = {}
    for key, x, y, tol in zip(("F", "P", "tangent", "state"), mixed, reference,
                              (1.e-11, 1.e-7, 2.e-3, 1.e-11), strict=True):
        y = y.reshape(x.shape)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(x, y, rtol=1.e-8, atol=tol)
        errors[key] = float(np.max(np.abs(x-y)))
        if measurements is not None:
            measurements.update({f"hill48-{key}-{i}": float(v)
                                 for i, v in enumerate(x[accepted].flat)})
    return {**binary_identity(_hill_surface), "native": int(accepted.sum()),
            "reference": int((~accepted).sum()), "max_abs": errors}


def check_determinants(measurements=None):
    from agentfem import _hex_native, _small_matrix as algebra

    # One diagonal Jacobian, one requiring LU because two products nearly cancel.
    delta = 2.**-20
    matrices = np.array([np.diag([2., 3., 4.]), [[1., 1., 0.], [1., 1.+delta, 0.], [0., 0., 1.]]])
    assert algebra._native_determinants is _hex_native.determinants
    with patch.object(algebra, "_native_determinants", wraps=_hex_native.determinants) as native, \
            patch.object(np.linalg, "det", wraps=np.linalg.det) as lu:
        result = algebra.determinants_3x3(matrices)
    native.assert_called_once()
    lu.assert_called_once()
    np.testing.assert_array_equal(lu.call_args.args[0], matrices[1:])
    np.testing.assert_allclose(result, [24., delta], rtol=1.e-13, atol=0.)
    if measurements is not None:
        measurements["native-determinant"] = float(result[0])
    return {**binary_identity(_hex_native), "native": 1, "lu": 1}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["windows"], ["emulate"], ["petsc"]):
        raise SystemExit("Usage (assertions enabled): verify_native_dispatch.py windows|emulate|petsc")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation/portability"))
    from verify_installed import guard
    if sys.argv[1] != "petsc":
        guard(sys.argv[1])
    extra = {"measurements": {}} if sys.argv[1] == "petsc" else {}
    print(json.dumps({"abi": sysconfig.get_config_var("SOABI"), "platform": sysconfig.get_platform(),
                      "version": metadata.version("agentfem"), "hill48": check_sheet(**extra),
                      "determinants": check_determinants(**extra), **extra}))
