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

from ._form_pack import UnsupportedForm, checked_binary, index_bindings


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


def _stable_ids(expr):
    """Keep form and point-evaluation keys independent of global UFL counters."""
    from ufl.algorithms.map_integrands import map_integrand_dags
    from ufl.variable import Label

    if isinstance(expr, ufl.Form):
        constants = expr.constants()
        replacements = {}
    else:
        constants = ufl.algorithms.analysis.extract_constants(expr)
        # FFCx expression signatures do not renumber differentiation labels.
        labels = ufl.algorithms.analysis.extract_type(expr, Label)
        replacements = {v: Label(i) for i, v in enumerate(sorted(labels, key=lambda v: v.count()))}

    # UFL sorts Constant terminals by repr before signature renumbering:
    # c_10 precedes c_9. Equal-width IDs preserve the numerical argument
    # order without advancing the global counter or expanding derivatives.
    if len(constants) > 1 and len(str(constants[0].count())) != len(str(constants[-1].count())):
        start = 10 ** len(str(constants[-1].count()))
        replacements.update({c: ufl.Constant(c.ufl_domain(), shape=c.ufl_shape, count=start+i)
                             for i, c in enumerate(constants)})
    if not replacements:
        return expr

    def rename(node, *args):
        if isinstance(node, (ufl.Constant, Label)):
            return replacements.get(node, node)
        if all(a is b for a, b in zip(args, node.ufl_operands)):
            return node
        return node._ufl_expr_reconstruct_(*args)

    return map_integrand_dags(rename, expr)


def signature(expr):
    expr = _stable_ids(expr)
    # The numeric tag is runtime data. Keep dx(1) distinct from dx: the latter
    # always traverses every owned cell, even if given a region at binding.
    selected = [i for i in expr.integrals()
                if i.integral_type() == "exterior_facet" or i.subdomain_id() != "everywhere"]
    if not selected:
        return expr, None
    if (len(selected) != 1 or selected[0].integral_type() not in ("cell", "exterior_facet")
            or type(selected[0].subdomain_id()) is not int):
        raise UnsupportedForm("Expected one marked cell or exterior facet integral per kernel.")
    region, = selected
    normalized = ufl.Form([
        i.reconstruct(subdomain_id=1) if i is region else i for i in expr.integrals()
    ])
    return normalized, region


@lru_cache(maxsize=1)
def _inventory(payload):
    """Index the exact manifest bytes. No filesystem or readiness result is cached here."""
    record = json.loads(payload)
    if not isinstance(record, dict):
        raise RuntimeError("AFM-FORM-PACK: invalid installed forms.")
    if record.get("runtime") != identity():
        raise RuntimeError("AFM-FORM-ABI: install forms matching this Python and DOLFINx build.")
    # A trusted build can include additional integrals. They must never
    # replace standard capabilities or be loaded from the project itself.
    groups = record.get("groups")
    if isinstance(groups, dict) and EXTRA in groups:
        if "bindings_sha256" not in record:
            raise RuntimeError("AFM-FORM-INTEGRITY: missing binding digest.")
        forms, modules = index_bindings(record, scopes=(*SCOPES, EXTRA))
        extra = set(groups[EXTRA])
        if any(extra.intersection(groups[scope]) for scope in SCOPES):
            raise RuntimeError("AFM-FORM-PACK: overlapping supplemental bindings.")
        return forms, modules
    return index_bindings(record, scopes=SCOPES)


def _supplement(root, base):
    # A new standard pack cannot silently inherit an earlier build's additions.
    return root / f"supplement-{base}.json"


def _supplement_index(payload):
    record = json.loads(payload)
    if not isinstance(record, dict) or record.get("runtime") != identity():
        raise RuntimeError("AFM-FORM-ABI: incompatible supplemental forms.")
    if "bindings_sha256" not in record:
        raise RuntimeError("AFM-FORM-INTEGRITY: missing binding digest.")
    forms, modules = index_bindings(record, scopes=(EXTRA,))
    if not all(re.fullmatch(r"[0-9a-f]{128}", key) for key in forms):
        raise RuntimeError("AFM-FORM-PACK: expected integral signatures.")
    return forms, modules


def _manifest(root):
    try:
        payload = (root / "manifest.json").read_bytes()
        forms, modules = _inventory(payload)
        path = _supplement(root, hashlib.sha256(payload).hexdigest())
        try:
            extra, binaries = _supplement_index(path.read_bytes())
        except FileNotFoundError:
            return forms, modules
        if forms.keys() & extra.keys() or modules.keys() & binaries.keys():
            raise RuntimeError("AFM-FORM-PACK: overlapping supplemental bindings.")
        return forms | extra, modules | binaries
    except (OSError, ValueError) as exc:
        raise RuntimeError("AFM-FORM-PACK: install the matching precompiled forms.") from exc


def probe(*, load=True):
    """Recheck every binary once per inspection, including previously imported files."""
    # A fresh inspection ends the previous lookup session. Failed checks must
    # not leave warm keys usable. Verified native handles remain reusable.
    _load.cache_clear()
    root = directory().resolve()
    forms, modules = _manifest(root)
    for name, (digest, exports) in modules.items():
        path = checked_binary(root, name, sysconfig.get_config_var("EXT_SUFFIX"), digest)
        if load:
            _import_module(path, name, digest, exports)
    return {"kernels": len(forms), "modules": len(modules)}


# The builder and both capability readers consume this same catalogue.
# These are approximation spaces, not CAD import types. Curved solid
# forms use degree-two geometry; shell gradients are section evaluation only.
PLANE = ("triangle", "quadrilateral")
SOLID = ("tetrahedron", "hexahedron")
CATALOG = {
    "serial_p1_q1_thermal_shell_float64": ("thermal_shell", PLANE, 1),
    "serial_p2_q2_thermal_shell_float64": ("thermal_shell", PLANE, 2),
    "serial_p2_q2_orthotropic_heat_float64": ("orthotropic_heat", PLANE + SOLID, 2),
    "serial_shell_equilibrium_float64": ("shell_equilibrium", PLANE, 2),
    "serial_shell_gradient_float64": ("shell_gradient", PLANE, 2),
    "serial_q2_stvk_float64": ("stvk", ("quadrilateral",), 2),
    "serial_q1_shell_float64": ("linear_shell", ("quadrilateral",), 1),
    "serial_dkt_shell_float64": ("linear_shell", ("triangle",), 1),
    "serial_q2_curved_solid_float64": ("curved_solid", ("hexahedron",), 2),
    "serial_q1_steady_heat_convection_float64": ("heat", ("quadrilateral",), 1),
    "serial_p1_q1_steady_heat_float64": ("heat", PLANE + SOLID, 1),
    "serial_p1_q1_plane_elasticity_float64": ("elasticity", PLANE, 1),
    "serial_p2_q2_plane_elasticity_float64": ("elasticity", PLANE, 2),
    "serial_p1_q1_solid_elasticity_float64": ("elasticity", SOLID, 1),
    "serial_p2_q2_solid_elasticity_float64": ("elasticity", SOLID, 2),
    "serial_p1_q1_transient_heat_float64": ("transient_heat", PLANE + SOLID, 1),
    "serial_tet15_elasticity_float64": ("tet15_elasticity", ("tetrahedron",), 2),
    "serial_hex20_elasticity_float64": ("hex20_elasticity", ("hexahedron",), 2),
    "serial_p1_q1_thermal_volume_float64": ("thermal_volume", SOLID + ("prism", "pyramid"), 1),
    "serial_p1_q1_thermal_skin_float64": ("thermal_skin", PLANE, 1),
    "serial_p1_affine_trace_float64": ("affine_trace", ("triangle",), 1),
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
EXTRA = "supplemental_integrals_v1"


def space_records():
    """Report actual interpolation orders; quadrature order is not a field degree."""
    for physics, cells, degree in CATALOG.values():
        if physics == "tet15_elasticity":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       enrichment="face_and_cell_bubbles", embedded_superdegree=4,
                       operation="stiffness_and_internal_force")
        elif physics == "hex20_elasticity":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       quadrature_degree=2*degree, operation="stiffness_and_consistent_mass")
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
    binary = checked_binary(root, name, sysconfig.get_config_var("EXT_SUFFIX"), digest)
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
    expr = _stable_ids(expr)
    return "expression:" + compute_signature([(expr, np.empty((0, 0)))], tag)


def _resolve(key, mesh, operation):
    try:
        return _load(key)
    except UnsupportedForm as exc:
        raise UnsupportedForm(
            f"Missing {operation} on {mesh.topology.cell_type.name} (key={key})."
            + (" See agentfem capabilities --task missing-forms --json."
               if operation.endswith("integral") else "")
        ) from exc


class InstalledExpression(fem.Expression):
    """DOLFINx 0.11 expression with an installed UFCx kernel, not a JIT call."""

    def __init__(self, expr, points):
        from dolfinx.cpp.fem import create_expression_float64

        domain, = ufl.domain.extract_domains(expr)
        mesh = domain.ufl_cargo()
        arguments = ufl.algorithms.extract_arguments(expr)
        if mesh.comm.size != 1 or mesh.geometry.x.dtype != np.float64 or len(arguments) > 1:
            raise UnsupportedForm("Expected a serial float64 cell expression with at most one argument.")
        # One argument tabulates the element basis, one column per local DOF.
        space = arguments[0].ufl_function_space() if arguments else None
        if space is not None and (not isinstance(space, fem.FunctionSpace)
                                  or space.mesh.ufl_domain() != domain):
            raise UnsupportedForm("Expected an argument space on the integration mesh.")
        mod, kernel = _resolve(expression_key(expr, points), mesh, "cell expression")
        fields = ufl.algorithms.extract_coefficients(expr)
        constants = ufl.algorithms.analysis.extract_constants(expr)
        if (any(not isinstance(f, fem.Function) or f.function_space.mesh.ufl_domain() != domain
                or f.x.array.dtype != np.float64 for f in fields)
                or any(c.value.dtype != np.float64 for c in constants)):
            raise UnsupportedForm("Expected float64 data on the integration mesh.")
        self._ufl_expression, self._ufcx_expression = expr, kernel
        self._argument_space = None if space is None else space._cpp_object
        self._code = ""
        self._module = mod
        positions = kernel.original_coefficient_positions
        self._cpp_object = create_expression_float64(
            mod.ffi.cast("uintptr_t", mod.ffi.addressof(kernel)),
            [fields[positions[i]]._cpp_object for i in range(kernel.num_coefficients)],
            [c._cpp_object for c in constants], [], self.argument_space,
        )
        if not np.array_equal(self.X(), points):
            raise RuntimeError("AFM-FORM-PACK: unexpected integration points.")


def compile_integral(expr, space):
    """Bind a scalar or single-space diagnostic on the same mesh as the solution."""
    if dolfinx.has_petsc:
        from ..forms import _shared_domains
        return fem.form(_shared_domains(expr))
    return bind(expr, space)[0]


def has_kernel(expr):
    """Check an optional optimization against the same validated inventory as bind."""
    from ..forms import _operator_signature
    normalized, _ = signature(expr)
    entries, _ = _manifest(directory().resolve())
    return _operator_signature(normalized) in entries


class ElementMismatch(RuntimeError):
    """A compiled custom basis differs from the consumer's Basix identity."""


def bind(expr, space):
    if space.mesh.comm.size != 1 or space.mesh.geometry.x.dtype != np.float64:
        raise UnsupportedForm("Requires one rank and real float64 geometry.")
    normalized, region = signature(expr)
    from ..forms import _operator_signature
    key = _operator_signature(normalized)
    mod, kernel = _resolve(key, space.mesh, f"rank-{len(expr.arguments())} integral")
    if any(a.ufl_function_space() != space for a in expr.arguments()):
        raise UnsupportedForm("Expected one argument space.")
    coefficients = {c: c for c in normalized.coefficients()}
    if any(not isinstance(c, fem.Function) or c.function_space.mesh is not space.mesh
           for c in coefficients):
        raise UnsupportedForm("Expected fields on the integration mesh.")
    regions = {} if region is None else _integration_domains(region, space)
    constants = dict(zip(normalized.constants(), expr.constants(), strict=True))
    if (any(c.x.array.dtype != np.float64 for c in coefficients)
            or any(c.value.dtype != np.float64 for c in constants.values())):
        raise UnsupportedForm("Expected float64 coefficients and constants.")
    compiled = CompiledForm(normalized, kernel, mod, "", np.float64)
    try:
        form = fem.create_form(
            compiled, [space] * len(expr.arguments()), space.mesh,
            regions, coefficients, constants,
        )
    except RuntimeError as exc:
        if "Elements are different" in str(exc) and expr.arguments():
            expected = int(kernel.finite_element_hashes[0])
            actual = space.element.basix_element.hash()
            if actual != expected:
                raise ElementMismatch(
                    f"AFM-FORM-ELEMENT: {key} expects Basix {expected}, found {actual}."
                ) from exc
        raise
    return form, key


def _integration_domains(region, space):
    from ..mesh._tags import check_tags

    kind = getattr(fem.IntegralType, region.integral_type())
    tags = region.subdomain_data()
    topology = space.mesh.topology
    dim = topology.dim if kind == fem.IntegralType.cell else topology.dim - 1
    check_tags(tags, topology._cpp_object, dim, region.subdomain_id())
    domains = get_integration_domains(kind, tags, [region.subdomain_id()])
    if not domains or not domains[0][1].size:
        raise ValueError("AFM-FORM-REGION: no integration entities selected.")
    return {kind: [(1, domains[0][1])]}
