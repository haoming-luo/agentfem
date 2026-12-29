# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""DOLFINx lowering for the solver-neutral two-dimensional LEFM integrals."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

import basix
from dolfinx import fem
from mpi4py import MPI
import numpy as np
import ufl

from .assembly import _cell_expression
from .fracture_geometry import (
    CrackSet2D,
    CrackTip2D,
    LinearElasticFractureMaterial2D,
    StressIntensityReport,
)
from .fracture_integrals import (
    InteractionIntegralSamples2D,
    WilliamsField2D,
    interaction_integral,
    interaction_integral_report,
)


_EMPTY_ANNULUS_MESSAGE = "No owned quadrature point lies in the integration annulus."


@dataclass(frozen=True)
class JIntegralPath:
    """Signed terms per unit crack-front length, including symmetry."""

    radius: float
    bulk: float
    face_work: float
    correction: float
    tip: CrackTip2D | None = field(default=None, kw_only=True, repr=False, compare=False)

    @property
    def total(self):
        return self.bulk + self.correction - self.face_work


def _integral_units(units):
    """Label the caller's consistent numbers without assuming SI or converting."""
    from .units import UnitSystem, n_mm_mpa, si

    if units is None:
        return {"length": "length", "stress": "stress",
                "K": "stress*sqrt(length)", "J": "stress*length"}
    if not isinstance(units, UnitSystem):
        raise TypeError("Use an AgentFEM UnitSystem; integral values are not converted.")
    stress = {si().stress: "Pa", n_mm_mpa().stress: "MPa"}.get(units.stress, units.stress)
    force = "N" if stress in ("Pa", "MPa") else units.force
    return {"length": units.length, "stress": stress, "K": f"{stress}*sqrt({units.length})",
            "J": f"{force}/{units.length}"}


def _j_relative_span(j):
    """Normalize by the largest magnitude, not a possibly cancelling mean."""
    scale = np.max(abs(j))
    if not scale:
        return 0.
    lo, hi = j.min(), j.max()
    return float(hi/scale - lo/scale if lo < 0 < hi and scale > np.finfo(float).max/2
                 else (hi-lo)/scale)


def j_integral_summary(paths, *, material=None, units=None):
    """Report signed J terms in input order for one tip, state and convention.

    Supply JIntegralPath records from dolfinx_j_integral_paths or a saved table.
    J = bulk + correction - face_work (force/length), already including symmetry.
    The relative span uses max(abs(J)); one radius cannot measure path variation.
    Only for homogeneous isotropic 2D LEFM, pass the material to also obtain
    nonnegative K_equivalent = sqrt(E' J). This cannot identify a mode or sign.
    An optional UnitSystem labels the supplied values; it never converts them.
    """
    rows = tuple(paths)
    if not rows or not all(isinstance(p, JIntegralPath) for p in rows):
        raise ValueError("Supply at least one JIntegralPath.")
    tip = rows[0].tip
    if any(p.tip != tip for p in rows):
        raise ValueError("All paths must describe the same crack tip.")
    radii = tuple(float(p.radius) for p in rows)
    if len(set(radii)) != len(rows) or not all(isfinite(r) and r > 0 for r in radii):
        raise ValueError("Use distinct positive finite radii.")
    terms = {name: [float(getattr(p, name)) for p in rows]
             for name in ("bulk", "correction", "face_work")}
    j = np.asarray([p.total for p in rows], dtype=float)
    if not np.isfinite(j).all():
        raise ValueError("All signed J contributions and totals must be finite.")
    report = {"integration_radii": radii, **terms, "J": j.tolist(),
              "balance": "J = bulk + correction - face_work",
              "J_relative_span": _j_relative_span(j) if len(j) > 1 else None,
              "units": _integral_units(units), "tip": tip.summary() if tip else None}
    if material is not None:
        if not isinstance(material, LinearElasticFractureMaterial2D):
            raise TypeError("Use a linear elastic fracture material for equivalent K.")
        if np.any(j < 0):
            raise ValueError("Negative J has no real equivalent K; omit material for signed J.")
        k = np.sqrt(material.effective_modulus)*np.sqrt(j)
        if not np.isfinite(k).all():
            raise ValueError("Nonfinite equivalent K.")
        report.update(material=material.summary(), K_equivalent=k.tolist())
    return report


def dolfinx_patch_weight(space, *, point, layers, tolerance=1.e-10):
    """Unit virtual extension on successive nodal patches around a single tip.

    Each layer adds all cells touching the current support. A further
    transition layer carries the gradient. Use a continuous nodal scalar
    space; the topological cutoff need not be monotone inside a P2 cell.
    """
    d = space.mesh
    p = np.asarray(point, dtype=float)
    el = space.ufl_element()
    if (not isinstance(layers, (int, np.integer)) or isinstance(layers, bool)
            or layers < 0 or p.shape != (d.geometry.dim,) or not np.isfinite(p).all()
            or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("Specify one finite mesh point, nonnegative layers and positive tolerance.")
    if el.reference_value_shape or el.discontinuous or not space.element.interpolation_ident:
        raise ValueError("Use a continuous nodal scalar space for the extension weight.")
    q = fem.Function(space, name="tip_weight")
    a = q.x.array
    xy = space.tabulate_dof_coordinates()[:, :len(p)]
    a[:] = np.linalg.norm(xy-p, axis=1) <= tolerance
    owned = space.dofmap.index_map.size_local
    if d.comm.allreduce(int(np.count_nonzero(a[:owned])), op=MPI.SUM) != 1:
        raise ValueError("Select exactly one shared crack-tip node.")
    cells = space.dofmap.list
    for _ in range(layers):
        a[cells[(a[cells] > 0).any(axis=1)]] = 1.
        if d.comm.size > 1:
            from dolfinx import la
            q.x.scatter_reverse(la.InsertMode.add)
            a[:owned] = a[:owned] > 0
            q.x.scatter_forward()
    if not d.comm.allreduce(bool(np.any(a[:owned] == 0)), op=MPI.LOR):
        raise ValueError("Patch covers the entire mesh; no transition layer remains.")
    return q


def dolfinx_opening_samples(displacement, *, tip, advance, normal, count,
                            symmetry_factor=2., tolerance=1.e-9, vertices_only=False):
    """Distances and full normal jumps on one straight ray behind a symmetric tip.

    Use a continuous blocked Lagrange displacement on the *one* modelled
    lip. Specify the unit growth direction and the unit opening direction.
    Select the nearest distinct nodes on the ray (including midsides);
    coincident nodes from two lips require an explicit side selection instead.
    vertices_only excludes higher-order edge/interior DOFs by topology.
    """
    V = displacement.function_space
    d = V.mesh
    dim = d.geometry.dim
    x, a, n = (np.asarray(v, dtype=float) for v in (tip, advance, normal))
    if (any(v.shape != (dim,) or not np.isfinite(v).all() for v in (x, a, n))
            or not np.allclose(np.stack((a,n)) @ np.stack((a,n)).T, np.eye(2),
                               atol=1.e-10, rtol=0.)
            or not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1
            or not isfinite(tolerance) or tolerance <= 0 or symmetry_factor not in (1, 2)):
        raise ValueError("Specify orthonormal directions, a positive node count and tolerance.")
    if (V.dofmap.index_map_bs != dim or V.ufl_element().discontinuous
            or not V.element.interpolation_ident):
        raise ValueError("Use a continuous nodal displacement with one block per node.")
    owned = V.dofmap.index_map.size_local
    offset = x - V.tabulate_dof_coordinates()[:owned, :dim]
    r = offset @ a
    active = (r > tolerance) & (np.linalg.norm(offset-r[:,None]*a, axis=1) <= tolerance)
    if vertices_only:
        from dolfinx.fem import locate_dofs_topological

        vertices = np.arange(d.topology.index_map(0).size_local, dtype=np.int32)
        d.topology.create_connectivity(0, d.topology.dim)
        dofs = locate_dofs_topological(V, 0, vertices)
        active &= np.isin(np.arange(owned), dofs)
    gap = displacement.x.array.reshape(-1,dim)[:owned][active] @ n
    samples = np.vstack(d.comm.allgather(np.column_stack((r[active], gap))))
    samples = samples[np.argsort(samples[:,0])]
    if len(samples) < count or np.any(np.diff(samples[:count+1,0]) <= tolerance):
        raise ValueError("Not enough unambiguous lip nodes along the requested ray.")
    return samples[:count,0], symmetry_factor*samples[:count,1]


def opening_mode_intensity(distance, opening, *, effective_modulus):
    """Estimate K_I from full positive crack-opening jumps behind a tip.

    Fit jump^2 proportional to r - offset, then average the estimates at
    the supplied stations. Pass E for plane stress or E/(1-nu^2) for local
    plane strain. This estimator assumes an open, K-dominated elastic tip.
    """
    import numpy as np

    r, gap = (np.asarray(v, dtype=float) for v in (distance, opening))
    E = float(effective_modulus)
    if (r.ndim != 1 or r.shape != gap.shape or len(r) < 2
            or not np.isfinite(E) or E <= 0 or not np.isfinite([r, gap]).all()
            or np.any(r <= 0) or np.any(gap <= 0) or np.any(np.diff(r) <= 0)):
        raise ValueError("Need increasing distances, positive full openings and positive modulus.")
    y = gap**2
    centered = r - r.mean()
    slope = centered @ (y - y.mean()) / (centered @ centered)
    if slope <= 0:
        raise ValueError("Opening squared must increase away from the crack tip.")
    offset = r.mean() - y.mean()/slope
    if offset >= r[0]:
        raise ValueError("The apparent tip lies inside the sampling interval.")
    return float(E/8 * np.mean(gap * np.sqrt(2*np.pi/(r - offset))))


def dolfinx_front_j_integral(
    domain, stress, displacement, *, extension, weighted_length,
    symmetry_factor=1., quadrature_degree=6,
):
    """Front-weighted J from a virtual extension field in a 3D elastic body.

    Homogeneous small-strain elasticity, no body force or crack-face loading.
    The extension must vanish on the outer boundary of the integration tube,
    be tangent to the crack plane and point along local crack growth on the
    front. Supply the line integral of its signed normal advance along the
    modelled front. A projection is not a nodal SIF or a mode decomposition.
    """
    from .results import integral

    if (domain.topology.dim != 3 or domain.geometry.dim != 3 or
            stress.ufl_shape != (3, 3) or displacement.ufl_shape != (3,) or
            extension.ufl_shape != (3,)):
        raise ValueError("Front integral requires a 3D solid, stress tensor and vector fields.")
    length = float(weighted_length)
    if not isfinite(length) or length <= 0. or symmetry_factor not in (1, 2):
        raise ValueError("Supply positive weighted front length and symmetry factor 1 or 2.")
    if quadrature_degree < 1 or int(quadrature_degree) != quadrature_degree:
        raise ValueError("Quadrature degree must be a positive integer.")
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": int(quadrature_degree)})
    grad = ufl.grad(displacement)
    W = .5*ufl.inner(stress, ufl.sym(grad))
    flux = grad.T * stress - W*ufl.Identity(3)
    if integral(ufl.inner(extension, extension), measure=dx) <= 0.:
        raise ValueError("No active virtual extension on this mesh.")
    return symmetry_factor*integral(ufl.inner(flux, ufl.grad(extension)), measure=dx)/length


def _energy_flux(stress, gradient, density, direction):
    return ufl.dot(stress, ufl.dot(gradient, direction)) - density*direction


def dolfinx_membrane_j_integrals(shell, *, section, tip, layers, symmetry_factor=1,
                                 tolerance=1.e-10):
    """Layer-count -> J per thickness, and cellwise (exx, eyy, gamma_xy).

    Flat XY, affine triangular DKT midsurface, linear symmetric laminate
    with section axes X,Y. No bending, body forces, eigenstrain or crack
    face tractions. For each nodal patch the next ring carries the gradient.
    Caller must keep loaded boundaries outside that ring. J is global;
    there is no front-wise K reconstruction.
    """
    from .materials import LaminateSection
    from .results import integral, sample_cell_points

    d = shell.space.mesh
    rings = tuple(layers)
    if (not isinstance(section, LaminateSection) or not isinstance(tip, CrackTip2D)
            or not np.isclose(np.linalg.norm(tip.extension_direction), 1.)
            or not rings or len(set(rings)) != len(rings)
            or not isfinite(tolerance) or tolerance <= 0. or symmetry_factor not in (1,2)):
        raise ValueError("Supply laminate, unit tip direction, distinct layers and valid symmetry.")
    if (d.topology.cell_type.name != "triangle" or d.geometry.dim != 3
            or d.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
            or shell.displacement.function_space.ufl_element().embedded_superdegree != 1):
        raise ValueError("Membrane paths require affine DKT triangles.")
    z = d.geometry.x[:,2]
    lo = d.comm.allreduce(float(z.min(initial=np.inf)), op=MPI.MIN)
    hi = d.comm.allreduce(float(z.max(initial=-np.inf)), op=MPI.MAX)
    w = shell.displacement.collapse().x.array.reshape(-1,3)[:,2]
    rot = shell.rotation.collapse().x.array.reshape(-1,3)[:,:2]
    A, B, _ = section.abd()
    t = section.thickness
    bad_motion = (not np.isfinite(w).all() or not np.isfinite(rot).all()
                  or np.any(abs(w)>tolerance) or np.any(abs(rot)>tolerance))
    if (hi-lo > tolerance or np.linalg.norm(B) > tolerance*t*np.linalg.norm(A)
            or d.comm.allreduce(bool(bad_motion), op=MPI.LOR)):
        raise ValueError("Use an XY membrane with no transverse motion or extension-bending coupling.")
    grad = ufl.grad(shell.displacement)
    G = ufl.as_matrix([[grad[i,j] for j in range(2)] for i in range(2)])
    strain = ufl.as_vector((G[0,0], G[1,1], G[0,1]+G[1,0]))
    stress = fem.Constant(d, A/t)*strain
    S = ufl.as_matrix([[stress[0],stress[2]],[stress[2],stress[1]]])
    flux = _energy_flux(S, G, .5*ufl.dot(stress,strain), ufl.as_vector(tip.extension_direction))
    V = fem.functionspace(d, ("P",1))
    values = {}
    for ring in rings:
        q = dolfinx_patch_weight(V, point=(*tip.point, lo), layers=ring, tolerance=tolerance)
        values[ring] = symmetry_factor * integral(
            ufl.dot(flux, ufl.as_vector((q.dx(0),q.dx(1)))), measure=ufl.dx(domain=d))
    eps = fem.Function(fem.functionspace(d, ("DG",0,(3,))), name="membrane_strain")
    samples = sample_cell_points(strain, reference_points=eps.function_space.element.interpolation_points)
    ids = eps.function_space.dofmap.list[:len(samples),0]
    eps.x.array.reshape(-1,3)[ids] = samples[:,0,:]
    eps.x.scatter_forward()
    return values, eps


def laminate_energy_profile(response):
    """Strain energy per volume at section points and its thickness average.

    Uses the actual quadrature weights, including offsets and unequal plies.
    For bending use at least two Gauss points per ply. A local energy density
    divided by its average is a shape indicator, not a local crack integral.
    """
    points = response.section_points
    weights = np.asarray([p.point.weight for p in points])
    density = np.asarray([.5*np.dot(p.strain,p.stress) for p in points])
    if (not len(weights) or not np.isfinite([weights,density]).all()
            or np.any(weights <= 0.) or np.any(density < 0.)):
        raise ValueError("Require valid elastic section energies and positive integration weights.")
    return density, float(np.average(density, weights=weights))


def dolfinx_j_integral_paths(
    domain, stress, displacement, *, tip: CrackTip2D, integration_radii,
    face_tractions=(), symmetry_factor=1., axisymmetric=False,
    strain_energy_density=None, source_density=None, quadrature_degree=8,
):
    """Domain J for a straight crack in a homogeneous small-strain solid.

    Supply (region, applied global traction) pairs on straight crack lips.
    The domain weight is (1-r²/R²)³ inside each path. Keep unrelated edges
    outside its support. In axisymmetry use (r,theta,z) for stress and (r,z)
    for displacement. For eigenstrains supply the elastic energy and signed
    configurational source per volume explicitly. No mode decomposition.
    Radii retain input order and repetitions. Under MPI supply the same
    radii and terms on all ranks, including those outside the disks.
    """
    from dolfinx import default_scalar_type, has_petsc
    from . import assembly
    from ._mpi_collectives import object_allgather
    from .provenance import collective_call

    def prepare():
        plan = _j_path_forms(domain, stress, displacement, tip, integration_radii,
                            face_tractions, symmetry_factor, axisymmetric,
                            strain_energy_density, source_density, quadrature_degree)
        radii, scale, nfaces, forms = plan
        # Preflight even ranks with no support, before any collective form binding.
        signatures = tuple(f.signature() for f in forms(radii[0]**2)) if comm.size > 1 else ()
        return plan, (radii, scale, nfaces, signatures)

    comm = domain.comm
    plan, layout = collective_call(prepare, comm=comm, label="J integral paths")
    if comm.size > 1 and any(item != layout for item in object_allgather(comm, layout)):
        raise ValueError("J integral paths and terms must agree on every rank.")
    radii, scale, nfaces, forms = plan

    # Installed forms are keyed by the original literal radius. Keep that
    # contract (and the scalar path); reuse only within a multi-radius JIT call.
    live = fem.Constant(domain, default_scalar_type(1.)) if has_petsc and len(radii) > 1 else None
    bound = None
    output = []
    for radius in radii:
        if live is not None:
            live.value = radius**2
        if live is None or bound is None:
            terms = forms(radius**2 if live is None else live)
            active = assembly.make_form(next(terms))
            bound = None
        area = fem.assemble_scalar(active)
        if (comm.allreduce(area, op=MPI.SUM) if comm.size > 1 else area) <= 0.:
            raise ValueError("J integral disk has no active quadrature points.")
        if bound is None:
            bound = tuple(map(assembly.make_form, terms))
        values = np.array([fem.assemble_scalar(form) for form in bound], dtype=float)
        if comm.size > 1:
            comm.Allreduce(MPI.IN_PLACE, values, op=MPI.SUM)
        bulk, *work = values.tolist()
        extra = work.pop() if len(work) > nfaces else 0.
        output.append(JIntegralPath(radius, scale*bulk, scale*sum(work), scale*extra, tip=tip))
    return tuple(output)


def _j_path_forms(domain, stress, displacement, tip, integration_radii, face_tractions,
                  symmetry_factor, axisymmetric, strain_energy_density, source_density,
                  quadrature_degree):
    """Prepare rank-local integrands without binding or entering MPI."""
    if domain.topology.dim != 2 or domain.geometry.dim != 2:
        raise ValueError("J paths require a planar or meridian mesh.")
    if not isinstance(tip, CrackTip2D) or not np.isclose(np.linalg.norm(tip.extension_direction), 1.):
        raise ValueError("Provide a crack tip with a unit extension direction.")
    dim = 3 if axisymmetric else 2
    if stress.ufl_shape != (dim, dim) or displacement.ufl_shape != (2,):
        raise ValueError("J tensor or displacement shape incompatible with the selected kinematics.")
    radii = tuple(map(float, integration_radii))
    if not radii or any(not isfinite(r) or r <= 0. for r in radii):
        raise ValueError("Expected finite positive path radii.")
    if symmetry_factor not in (1, 2) or quadrature_degree < 1:
        raise ValueError("Use full or half geometry and a positive quadrature degree.")

    def check_mesh(expr):
        if any(mesh != domain.ufl_domain() for mesh in ufl.domain.extract_domains(ufl.as_ufl(expr))):
            raise ValueError("All J integral fields must be on the integration mesh.")

    for expr in (stress, displacement, strain_energy_density, source_density):
        if expr is not None:
            check_mesh(expr)
    x = ufl.SpatialCoordinate(domain)
    delta = x - ufl.as_vector(tip.point)
    direction = ufl.as_vector(tip.extension_direction)
    gradient = ufl.grad(displacement)
    derivative = ufl.dot(gradient, direction)
    density = strain_energy_density
    weight, scale = 1., float(symmetry_factor)
    correction = 0. if source_density is None else source_density
    if axisymmetric:
        if tip.point[0] <= max(radii):
            raise ValueError("Axisymmetric integration disks must not reach the axis.")
        weight = x[0]
        scale /= tip.point[0]
        hoop_work = stress[1,1]*displacement[0]/weight
        stress = ufl.as_matrix([[stress[i,j] for j in (0,2)] for i in (0,2)])
        if density is None:
            density = .5*(ufl.inner(stress, ufl.sym(gradient)) + hoop_work)
        correction = weight*correction + direction[0]*(hoop_work-density)
    elif density is None:
        density = .5*ufl.inner(stress, ufl.sym(gradient))
    flux = _energy_flux(stress, gradient, density, direction)
    meta = {"quadrature_degree": int(quadrature_degree)}
    dx = ufl.dx(domain=domain, metadata=meta)
    faces = []
    for region, traction in face_tractions:
        if region.domain is not domain:
            raise ValueError("Crack face must be on the integration mesh.")
        traction = ufl.as_vector(traction)
        if traction.ufl_shape != (2,):
            raise ValueError("Expected two traction components in global coordinates.")
        check_mesh(traction)
        faces.append((region.measure(metadata=meta), ufl.dot(traction, derivative)))

    def forms(radius_squared):
        z = ufl.dot(delta, delta)/radius_squared
        active = ufl.And(ufl.gt(z, 0.), ufl.lt(z, 1.))
        yield ufl.conditional(active, 1., 0.) * dx
        q = ufl.conditional(ufl.lt(z, 1.), (1-z)**3, 0.)
        yield weight*ufl.dot(flux, ufl.grad(q)) * dx
        for ds, work in faces:
            yield weight*q*work * ds
        if axisymmetric or source_density is not None:
            yield q*correction * dx

    return radii, scale, len(faces), forms


def dolfinx_interaction_integral_samples(
    domain,
    actual_stress,
    actual_displacement_gradient,
    *,
    tip: CrackTip2D,
    auxiliary: WilliamsField2D,
    inner_radius: float,
    outer_radius: float,
    quadrature_degree: int = 6,
    weight: str = "linear",
    metadata: Mapping[str, object] | None = None,
) -> InteractionIntegralSamples2D:
    """Lower rank-local DOLFINx fields to the common interaction samples.

    ``actual_stress`` and ``actual_displacement_gradient`` are UFL expressions
    in global coordinates. Only owned cells are sampled, so a caller must use
    :func:`dolfinx_interaction_integral` for the MPI-global value.
    """

    if int(domain.topology.dim) != 2 or int(domain.geometry.dim) != 2:
        raise ValueError("The first DOLFINx interaction adapter requires a 2D mesh.")
    if tuple(getattr(actual_stress, "ufl_shape", ())) != (2, 2):
        raise ValueError("actual_stress must be a two-dimensional 2x2 UFL tensor.")
    if tuple(getattr(actual_displacement_gradient, "ufl_shape", ())) != (2, 2):
        raise ValueError(
            "actual_displacement_gradient must be a 2x2 UFL tensor."
        )
    if not isinstance(tip, CrackTip2D):
        raise TypeError("tip must be a CrackTip2D record.")
    if not isinstance(auxiliary, WilliamsField2D):
        raise TypeError("auxiliary must be a WilliamsField2D record.")
    if auxiliary.tip.tip_id != tip.tip_id:
        raise ValueError("Auxiliary field and integration domain must share one tip.")
    if weight not in ("linear", "smoothstep"):
        raise ValueError("Interaction weight must be 'linear' or 'smoothstep'.")
    inner = float(inner_radius)
    outer = float(outer_radius)
    if not isfinite(inner) or not isfinite(outer) or not 0.0 < inner < outer:
        raise ValueError("Radii must satisfy 0 < inner_radius < outer_radius.")
    degree = int(quadrature_degree)
    if degree < 1:
        raise ValueError("quadrature_degree must be positive.")

    points, reference_weights = basix.make_quadrature(domain.basix_cell(), degree)
    cell_map = domain.topology.index_map(domain.topology.dim)
    cells = np.arange(int(cell_map.size_local), dtype=np.int32)
    count = len(cells)
    coordinates = np.asarray(
        _cell_expression(ufl.SpatialCoordinate(domain), points).eval(domain, cells),
        dtype=float,
    ).reshape((-1, 2))
    determinants = np.abs(
        np.asarray(
            _cell_expression(ufl.JacobianDeterminant(domain), points).eval(
                domain, cells
            ),
            dtype=float,
        ).reshape(-1)
    )
    stress = np.asarray(
        _cell_expression(actual_stress, points).eval(domain, cells), dtype=float
    ).reshape((-1, 2, 2))
    gradient = np.asarray(
        _cell_expression(actual_displacement_gradient, points).eval(domain, cells),
        dtype=float,
    ).reshape((-1, 2, 2))
    weights = determinants * np.tile(np.asarray(reference_weights, dtype=float), count)

    rotation = np.asarray((tip.extension_direction, tip.normal), dtype=float).T
    local_coordinates = (
        coordinates - np.asarray(tip.point, dtype=float)
    ) @ rotation
    radius = np.linalg.norm(local_coordinates, axis=1)
    selected = (radius > inner) & (radius < outer)
    if not np.any(selected):
        raise ValueError(_EMPTY_ANNULUS_MESSAGE)
    coordinates = coordinates[selected]
    local_coordinates = local_coordinates[selected]
    radius = radius[selected]
    q_gradient = -local_coordinates / radius[:, None] / (outer - inner)
    if weight == "smoothstep":
        # Cubic cutoff: q=1-3s²+2s³. No jump in grad(q) on either ring.
        s = (radius - inner) / (outer - inner)
        q_gradient *= (6. * s * (1.-s))[:, None]

    def to_local(values):
        return np.einsum(
            "ia,nab,bj->nij", rotation.T, values, rotation
        )

    return InteractionIntegralSamples2D(
        actual_stress=to_local(stress[selected]),
        actual_displacement_gradient=to_local(gradient[selected]),
        auxiliary_stress=to_local(auxiliary.stress(coordinates)),
        auxiliary_displacement_gradient=to_local(
            auxiliary.displacement_gradient(coordinates)
        ),
        q_gradient=q_gradient,
        weights=weights[selected],
        metadata={
            "provider": "dolfinx",
            "tip_id": tip.tip_id,
            "inner_radius": inner,
            "outer_radius": outer,
            "quadrature_degree": degree,
            "owned_cells": count,
            **dict(metadata or {}),
        },
    )


def dolfinx_interaction_integral(
    domain,
    actual_stress,
    actual_displacement_gradient,
    **options,
) -> float:
    """Evaluate one MPI-global DOLFINx interaction integral."""

    try:
        samples = dolfinx_interaction_integral_samples(
            domain,
            actual_stress,
            actual_displacement_gradient,
            **options,
        )
    except ValueError as exc:
        if str(exc) != _EMPTY_ANNULUS_MESSAGE:
            raise
        local = 0.0
        locally_active = 0
    else:
        local = interaction_integral(samples)
        locally_active = 1
    globally_active = int(domain.comm.allreduce(locally_active, op=MPI.SUM))
    if globally_active == 0:
        raise ValueError("No global quadrature point lies in the integration annulus.")
    return float(domain.comm.allreduce(local, op=MPI.SUM))


def dolfinx_interaction_integral_report(
    domain,
    actual_stress,
    actual_displacement_gradient,
    *,
    crack: CrackSet2D,
    tip_id: str,
    material: LinearElasticFractureMaterial2D,
    integration_radii,
    inner_radius_fraction: float = 0.25,
    weight: str = "linear",
    quadrature_degree: int = 6,
    relative_path_tolerance: float = 0.03,
    metadata: Mapping[str, object] | None = None,
) -> StressIntensityReport:
    """Extract mixed-mode SIFs from DOLFINx fields over multiple tip domains."""

    fraction = float(inner_radius_fraction)
    if not isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("inner_radius_fraction must satisfy 0 < value < 1.")
    tip = crack.tip(tip_id)
    mode_i_auxiliary = WilliamsField2D(tip, material, k_i=1.0)
    mode_ii_auxiliary = WilliamsField2D(tip, material, k_ii=1.0)
    radii = tuple(float(item) for item in integration_radii)
    mode_i = []
    mode_ii = []
    for outer in radii:
        common = dict(
            tip=tip,
            inner_radius=fraction * outer,
            outer_radius=outer,
            weight=weight,
            quadrature_degree=quadrature_degree,
        )
        mode_i.append(
            dolfinx_interaction_integral(
                domain,
                actual_stress,
                actual_displacement_gradient,
                auxiliary=mode_i_auxiliary,
                **common,
            )
        )
        mode_ii.append(
            dolfinx_interaction_integral(
                domain,
                actual_stress,
                actual_displacement_gradient,
                auxiliary=mode_ii_auxiliary,
                **common,
            )
        )
    return interaction_integral_report(
        crack=crack,
        tip_id=tip_id,
        integration_radii=radii,
        mode_i_integrals=mode_i,
        mode_ii_integrals=mode_ii,
        material=material,
        relative_path_tolerance=relative_path_tolerance,
        metadata={
            "provider": "dolfinx",
            "inner_radius_fraction": fraction,
            "weight": weight,
            "quadrature_degree": int(quadrature_degree),
            **dict(metadata or {}),
        },
    )


__all__ = [
    "JIntegralPath",
    "j_integral_summary",
    "dolfinx_j_integral_paths",
    "dolfinx_patch_weight",
    "dolfinx_membrane_j_integrals",
    "laminate_energy_profile",
    "dolfinx_opening_samples",
    "opening_mode_intensity",
    "dolfinx_front_j_integral",
    "dolfinx_interaction_integral",
    "dolfinx_interaction_integral_report",
    "dolfinx_interaction_integral_samples",
]
