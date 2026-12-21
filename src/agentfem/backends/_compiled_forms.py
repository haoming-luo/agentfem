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


def binding_digest(entries):
    """Detect accidental key/export swaps, including expressions without UFCx signatures."""
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def _inventory(payload):
    """Index the exact manifest bytes. No filesystem or readiness result is cached here."""
    record = json.loads(payload)
    if not isinstance(record, dict):
        raise RuntimeError("AFM-FORM-PACK: invalid installed forms.")
    if record.get("runtime") != identity():
        raise RuntimeError("AFM-FORM-ABI: install forms matching this Python and DOLFINx build.")
    forms = record.get("forms")
    groups = record.get("groups")
    if (not isinstance(forms, dict) or not isinstance(groups, dict) or groups.keys() != set(SCOPES)
            or not all(isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys)
                       and len(keys) == len(set(keys)) for keys in groups.values())
            or set().union(*groups.values()) != forms.keys()):
        raise RuntimeError("AFM-FORM-PACK: incomplete installed forms.")

    exports = {}
    hashes = {}
    for key, entry in forms.items():
        kind = "expression" if key.startswith("expression:") else "form"
        name = entry.get("module") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not re.fullmatch(rf"libffcx_{kind}s_[0-9a-f]+", name):
            raise RuntimeError("AFM-FORM-PACK: invalid extension name.")
        symbol = entry.get("symbol")
        if not isinstance(symbol, str) or not symbol.startswith(kind + "_"):
            raise RuntimeError("AFM-FORM-PACK: invalid kernel symbol.")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or hashes.setdefault(name, digest) != digest:
            raise RuntimeError("AFM-FORM-INTEGRITY: inconsistent binary digest.")
        table = exports.setdefault(name, {})
        if symbol in table:
            raise RuntimeError("AFM-FORM-PACK: duplicate kernel symbol.")
        table[symbol] = key
    # Original packs have one symbol per binary and no binding digest.
    if ("bindings_sha256" in record or len(exports) != len(forms)) and (
        record.get("bindings_sha256") != binding_digest(forms)
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: kernel bindings changed.")
    modules = {name: (hashes[name], tuple(sorted(table.items()))) for name, table in exports.items()}
    return forms, modules


def _manifest(root):
    try:
        return _inventory((root / "manifest.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise RuntimeError("AFM-FORM-PACK: install the matching precompiled forms.") from exc


def probe(*, load=True):
    """Recheck every binary once per inspection, including previously imported files."""
    root = directory().resolve()
    forms, modules = _manifest(root)
    for name, (digest, exports) in modules.items():
        path = _checked_binary(root, name, digest)
        if load:
            _import_module(path, name, digest, exports)
    return {"kernels": len(forms), "modules": len(modules)}


# The builder and both capability readers consume this same catalogue.
# These are approximation spaces, not CAD import types. Curved solid
# forms use degree-two geometry; shell gradients are section evaluation only.
PLANE = ("triangle", "quadrilateral")
SOLID = ("tetrahedron", "hexahedron")
CATALOG = {
    "serial_shell_equilibrium_float64": ("shell_equilibrium", PLANE, 2),
    "serial_shell_gradient_float64": ("shell_gradient", PLANE, 2),
    "serial_q2_stvk_float64": ("stvk", ("quadrilateral",), 2),
    "serial_q1_shell_float64": ("linear_shell", ("quadrilateral",), 1),
    "serial_q2_curved_solid_float64": ("curved_solid", ("hexahedron",), 2),
    "serial_q1_steady_heat_convection_float64": ("heat", ("quadrilateral",), 1),
    "serial_p1_q1_steady_heat_float64": ("heat", PLANE + SOLID, 1),
    "serial_p1_q1_plane_elasticity_float64": ("elasticity", PLANE, 1),
    "serial_p2_q2_plane_elasticity_float64": ("elasticity", PLANE, 2),
    "serial_p1_q1_solid_elasticity_float64": ("elasticity", SOLID, 1),
    "serial_p2_q2_solid_elasticity_float64": ("elasticity", SOLID, 2),
    "serial_p1_q1_transient_heat_float64": ("transient_heat", PLANE + SOLID, 1),
    "serial_tet15_elasticity_float64": ("tet15_elasticity", ("tetrahedron",), 2),
    "serial_p1_q1_j2_float64": ("small_strain_j2", SOLID, 1),
    "serial_p1_q1_periodic_elasticity_float64": ("periodic_elasticity", PLANE + SOLID, 1),
    "serial_p2_q2_periodic_elasticity_float64": ("periodic_elasticity", PLANE, 2),
    "serial_q6_axisymmetric_creep_float64": ("axisymmetric_creep", ("quadrilateral",), 6),
    "serial_p1_q1_creep_float64": ("creep", SOLID, 1),
    "serial_p1_q1_maxwell_float64": ("maxwell", SOLID, 1),
    "serial_p1_q1_creep_heat_float64": ("creep_heat", SOLID, 1),
    "serial_p1_q1_finite_history_float64": ("finite_history", PLANE, 1),
    "serial_p1_q1_neo_hookean_float64": ("neo_hookean", SOLID, 1),
    "serial_q2_neo_hookean_plane_strain_float64": ("neo_hookean", ("quadrilateral",), 2),
    "serial_p1_q1_reaction_diffusion_float64": ("reaction_diffusion", PLANE + SOLID, 1),
}
SCOPES = tuple(CATALOG)


def space_records():
    """Report actual interpolation orders; quadrature order is not a field degree."""
    for physics, cells, degree in CATALOG.values():
        if physics == "tet15_elasticity":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       enrichment="face_and_cell_bubbles", embedded_superdegree=4,
                       operation="stiffness_and_internal_force")
        elif physics == "axisymmetric_creep":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       quadrature_degree=2*degree, operation="pressure_and_creep_equilibrium")
        elif physics == "finite_history":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       quadrature_degree=2, operation="first_piola_equilibrium")
        elif physics in {"shell_gradient", "shell_equilibrium"}:
            for cell, translation, rotation in (("triangle", 2, "CR1"), ("quadrilateral", 1, "Q1")):
                yield dict(physics=physics, cells=[cell], degree=translation,
                           rotation=rotation, geometry_degree=1, quadrature_degree=degree,
                           operation=("section_gradient_only" if physics == "shell_gradient"
                                      else "flat_shell_and_spatial_tools"),
                           global_equilibrium=physics == "shell_equilibrium")
        else:
            yield dict(physics=physics, cells=list(cells), degree=degree,
                       geometry_degree=2 if physics == "curved_solid" else 1)


def _checked_binary(root, name, digest):
    binary = (root / (name + sysconfig.get_config_var("EXT_SUFFIX"))).resolve()
    if binary.parent != root or not binary.is_file() or (
        hashlib.sha256(binary.read_bytes()).hexdigest() != digest
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: reinstall the precompiled forms.")
    return binary


@lru_cache(maxsize=None)
def _load(key):
    # Recheck the requested file on first use. Hot assembly reuses the binding.
    root = directory().resolve()
    forms, modules = _manifest(root)
    if key not in forms:
        raise UnsupportedForm(f"No installed kernel matches this element and weak form. Key: {key}")
    entry = forms[key]
    name = entry["module"]
    digest, exports = modules[name]
    binary = _checked_binary(root, name, digest)
    module = _import_module(binary, name, digest, exports)
    return module, getattr(module.lib, entry["symbol"])


@lru_cache(maxsize=None)
def _import_module(binary, name, digest, exports):
    """Reuse one handle per verified binary and exact export mapping."""
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    symbols = {s for s in dir(module.lib) if s.startswith(("form_", "expression_"))}
    if symbols != {symbol for symbol, key in exports}:
        raise RuntimeError("AFM-FORM-PACK: unexpected form symbol.")
    for symbol, key in exports:
        # Standard form keys are UFL signatures. Enriched Tet15 uses a stable
        # basis-specific key; expressions instead verify their points at binding.
        if re.fullmatch(r"[0-9a-f]{128}", key):
            kernel = getattr(module.lib, symbol)
            if module.ffi.string(kernel.signature).decode() != key:
                raise RuntimeError("AFM-FORM-PACK: mismatched form signature.")
    return module


def expression_key(expr, points):
    """Use FFCx renumbering and exact point bytes, independent of NumPy print options."""
    from ffcx.naming import compute_signature
    x = np.ascontiguousarray(points, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise UnsupportedForm("Expected finite reference cell points.")
    tag = f"{x.shape}:{hashlib.sha256(x.tobytes()).hexdigest()}"
    # Unlike Form.signature(), FFCx expression keys do not renumber
    # differentiation labels. The global counter changes with model order.
    # Rename labels only for lookup; keep distinct variables distinct.
    from ufl.variable import Label
    labels = ufl.algorithms.analysis.extract_type(expr, Label)
    if labels:
        from ufl.corealg.map_dag import map_expr_dag
        local = {label: Label(i) for i, label in enumerate(sorted(labels, key=lambda v: v.count()))}

        def canonical(node, *operands):
            if isinstance(node, Label):
                return local[node]
            if all(a is b for a, b in zip(node.ufl_operands, operands)):
                return node
            return node._ufl_expr_reconstruct_(*operands)

        expr = map_expr_dag(canonical, expr)
    return "expression:" + compute_signature([(expr, np.empty((0, 0)))], tag)


def _resolve(key, mesh, operation):
    try:
        return _load(key)
    except UnsupportedForm as exc:
        raise UnsupportedForm(
            f"Missing {operation} on {mesh.topology.cell_name()} (key={key})."
        ) from exc


class InstalledExpression(fem.Expression):
    """DOLFINx 0.11 expression with an installed UFCx kernel, not a JIT call."""

    def __init__(self, expr, points):
        from dolfinx.cpp.fem import create_expression_float64

        domain, = ufl.domain.extract_domains(expr)
        mesh = domain.ufl_cargo()
        if (mesh.comm.size != 1 or mesh.geometry.x.dtype != np.float64
                or ufl.algorithms.extract_arguments(expr)):
            raise UnsupportedForm("Expected a serial float64 cell expression without arguments.")
        mod, kernel = _resolve(expression_key(expr, points), mesh, "cell expression")
        fields = ufl.algorithms.extract_coefficients(expr)
        constants = ufl.algorithms.analysis.extract_constants(expr)
        if (any(not isinstance(f, fem.Function) or f.function_space.mesh.ufl_domain() != domain
                or f.x.array.dtype != np.float64 for f in fields)
                or any(c.value.dtype != np.float64 for c in constants)):
            raise UnsupportedForm("Expected float64 data on the integration mesh.")
        self._ufl_expression, self._ufcx_expression = expr, kernel
        self._argument_space, self._code = None, ""
        self._module = mod
        positions = kernel.original_coefficient_positions
        self._cpp_object = create_expression_float64(
            mod.ffi.cast("uintptr_t", mod.ffi.addressof(kernel)),
            [fields[positions[i]]._cpp_object for i in range(kernel.num_coefficients)],
            [c._cpp_object for c in constants], [], None,
        )
        if not np.array_equal(self.X(), points):
            raise RuntimeError("AFM-FORM-PACK: unexpected integration points.")


def compile_integral(expr, space):
    """Bind a scalar or single-space diagnostic on the same mesh as the solution."""
    return fem.form(expr) if dolfinx.has_petsc else bind(expr, space)[0]


def bind(expr, space):
    if space.mesh.comm.size != 1 or space.mesh.geometry.x.dtype != np.float64:
        raise UnsupportedForm("Requires one rank and real float64 geometry.")
    normalized, side = signature(expr)
    from ..forms import _operator_signature
    key = _operator_signature(normalized)
    mod, kernel = _resolve(key, space.mesh, f"rank-{len(expr.arguments())} integral")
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
