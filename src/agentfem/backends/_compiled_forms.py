# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind install-owned FFCx forms on serial DOLFINx 0.11 without a compiler."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import sys
import sysconfig

import basix
import dolfinx
from dolfinx import fem
from dolfinx.fem.forms import CompiledForm, get_integration_domains
import ffcx
import numpy as np
import ufl


class UnsupportedForm(ValueError):
    """Preserve a machine-readable refusal without falling back to compilation."""

    agentfem_code = "AFM-FORM-UNSUPPORTED"

    def __init__(self, reason):
        super().__init__(f"{self.agentfem_code}: {reason} Run this project on a JIT-enabled target.")


def directory():
    # No search in project directories, PYTHONPATH or downloaded results.
    return Path(sys.prefix) / "share" / "agentfem" / "forms-v1"


def identity():
    return {
        "schema": 1, "platform": sys.platform, "machine": platform.machine(),
        "extension": sysconfig.get_config_var("EXT_SUFFIX"),
        "dolfinx": dolfinx.__version__, "ufl": ufl.__version__,
        "ffcx": ffcx.__version__, "basix": basix.__version__, "scalar": "float64",
    }


def signature(expr):
    # One marked exterior region; the numeric marker is a runtime binding.
    # Canonicalize only that marker, never coefficient order or quadrature.
    sides = [i for i in expr.integrals() if i.integral_type() == "exterior_facet"]
    if not sides:
        return expr, None
    if len(sides) != 1 or not isinstance(sides[0].subdomain_id(), int):
        raise UnsupportedForm("Expected one marked exterior integral.")
    side = sides[0]
    normalized = ufl.Form([
        i.reconstruct(subdomain_id=1) if i is side else i for i in expr.integrals()
    ])
    return normalized, side


def _manifest():
    root = directory().resolve()
    try:
        record = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("AFM-FORM-PACK: install the matching precompiled forms.") from exc
    if record.get("runtime") != identity():
        raise RuntimeError("AFM-FORM-ABI: install forms matching this Python and DOLFINx build.")
    return record


def probe():
    """Check each kernel and the advertised groups, independently of JIT."""
    record = _manifest()
    forms = record["forms"]
    for key in forms:
        _load(key)
    groups = record.get("groups", {})
    if (not isinstance(groups, dict) or groups.keys() != set(SCOPES)
            or not all(isinstance(keys, list) and keys for keys in groups.values())
            or set().union(*groups.values()) != forms.keys()):
        raise RuntimeError("AFM-FORM-PACK: incomplete installed forms.")


# The builder and both capability readers consume this same catalogue.
# These are approximation spaces on first-order geometry, not CAD import types.
PLANE = ("triangle", "quadrilateral")
SOLID = ("tetrahedron", "hexahedron")
CATALOG = {
    "serial_q1_steady_heat_convection_float64": ("heat", ("quadrilateral",), 1),
    "serial_p1_q1_steady_heat_float64": ("heat", PLANE + SOLID, 1),
    "serial_p1_q1_plane_elasticity_float64": ("elasticity", PLANE, 1),
    "serial_p2_q2_plane_elasticity_float64": ("elasticity", PLANE, 2),
    "serial_p1_q1_solid_elasticity_float64": ("elasticity", SOLID, 1),
    "serial_p2_q2_solid_elasticity_float64": ("elasticity", SOLID, 2),
    "serial_p1_q1_transient_heat_float64": ("transient_heat", PLANE + SOLID, 1),
}
SCOPES = tuple(CATALOG)


@lru_cache(maxsize=None)
def _load(key):
    root = directory().resolve()
    record = _manifest()
    entry = record["forms"].get(key)
    if entry is None:
        raise UnsupportedForm("No installed kernel matches this element and weak form.")
    name = entry["module"]
    if not re.fullmatch(r"libffcx_forms_[0-9a-f]+", name):
        raise RuntimeError("AFM-FORM-PACK: invalid extension name.")
    binary = (root / (name + record["runtime"]["extension"])).resolve()
    if binary.parent != root or not binary.is_file() or (
        hashlib.sha256(binary.read_bytes()).hexdigest() != entry["sha256"]
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: reinstall the precompiled forms.")
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    symbols = [s for s in dir(module.lib) if s.startswith("form_")]
    if symbols != [entry["symbol"]]:
        raise RuntimeError("AFM-FORM-PACK: unexpected form symbol.")
    return module, getattr(module.lib, entry["symbol"])


def bind(expr, space):
    if space.mesh.comm.size != 1 or space.mesh.geometry.x.dtype != np.float64:
        raise UnsupportedForm("Requires one rank and real float64 geometry.")
    normalized, side = signature(expr)
    key = normalized.signature()
    mod, kernel = _load(key)
    if any(a.ufl_function_space() != space for a in expr.arguments()):
        raise UnsupportedForm("Expected one argument space.")
    coefficients = {c: c for c in normalized.coefficients()}
    if any(not isinstance(c, fem.Function) or c.function_space.mesh is not space.mesh
           for c in coefficients):
        raise UnsupportedForm("Expected fields on the integration mesh.")
    regions = {} if side is None else _exterior_domains(side, space)
    constants = {c: c for c in normalized.constants()}
    if (any(c.x.array.dtype != np.float64 for c in coefficients)
            or any(c.value.dtype != np.float64 for c in constants)):
        raise UnsupportedForm("Expected float64 coefficients and constants.")
    compiled = CompiledForm(normalized, kernel, mod, "", np.float64)
    form = fem.create_form(
        compiled, [space] * len(expr.arguments()), space.mesh,
        regions, coefficients, constants,
    )
    return form, key


def _exterior_domains(side, space):
    kind = fem.IntegralType.exterior_facet
    tags = side.subdomain_data()
    if tags is None or tags.topology != space.mesh.topology._cpp_object:
        raise ValueError("AFM-FORM-REGION: expected tags on the solution mesh.")
    domains = get_integration_domains(kind, tags, [side.subdomain_id()])
    if not domains or not domains[0][1].size:
        raise ValueError("AFM-FORM-REGION: no exterior facets selected.")
    return {kind: [(1, domains[0][1])]}
