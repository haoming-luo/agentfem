# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Discrete virtual crack extension with consistently interpolated auxiliary fields."""
from dataclasses import dataclass, field

import basix
from dolfinx import fem, mesh
import numpy as np
import ufl

from .fracture_fem import _integral_units, _j_relative_span, dolfinx_patch_weight
from .fracture_geometry import CrackTip2D, LinearElasticFractureMaterial2D
from .fracture_integrals import WilliamsField2D, discrete_mode_intensity


@dataclass(frozen=True)
class DiscreteMode:
    """K = (raw - work_correction) / sqrt(j_ratio); only j_ratio is dimensionless."""

    intensity: float
    raw: float
    j_ratio: float
    work_correction: float


@dataclass(frozen=True)
class DiscreteTipIntegrals:
    """Energy release directly from u and from its two calibrated modes."""

    modes: tuple[DiscreteMode, DiscreteMode]
    j: float
    j_modes: float
    relative_residual: float | None = field(default=None, kw_only=True, compare=False, repr=False)

    @property
    def k_i(self):
        return self.modes[0].intensity

    @property
    def k_ii(self):
        return self.modes[1].intensity


def _reconstruction(element, points, weights, stabilization):
    """Per-cell weighted projection; regularize only unobservable edge curvature."""
    basis = element.tabulate(0, points)[0, :, :, 0]
    rank = np.linalg.matrix_rank(basis)
    if rank < 3:
        raise ValueError("Recovery needs at least three noncollinear samples.")
    rhs = basis.T * weights[:, None, :]
    lhs = rhs @ basis
    if rank < element.dim:
        if not np.isfinite(stabilization) or stabilization <= 0:
            raise ValueError("Undersampled quadratic recovery needs positive edge stabilization.")
        # Keep linear polynomials exact. Edge order comes from the basis, not a mesh convention.
        for edge, (i, j) in enumerate(basix.topology(element.cell_type)[1]):
            k, = element.entity_dofs[1][edge]
            a, = element.entity_dofs[0][i]
            b, = element.entity_dofs[0][j]
            c = stabilization * lhs[:, k, k]
            lhs[:, k, a] += c
            lhs[:, k, b] += c
            lhs[:, k, k] -= 2*c
    # Some symmetric rules place all samples on a conic. A null mode may
    # survive edge stabilization. Use a unique affine fit on those cells.
    bad = np.linalg.matrix_rank(lhs) < element.dim
    if np.any(bad):
        affine = np.column_stack((points, np.ones(len(points))))
        small = affine.T * weights[bad, None, :]
        if np.any(np.linalg.matrix_rank(small @ affine) < 3):
            raise ValueError("Singular affine recovery; increase the quadrature degree.")
        nodes = np.column_stack((element.points, np.ones(element.dim)))
        lhs[bad] = np.eye(element.dim)
        rhs[bad] = nodes @ np.linalg.solve(small @ affine, small)
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular gradient recovery; use a higher quadrature degree.") from error


def discrete_tip_integrals(*, displacement, tip, material, layers, quadrature=None,
                           stabilization=1.e-3, tolerance=1.e-10, lip_slope=1.e-5,
                           residual_tolerance=1.e-6):
    """Extract signed I/II intensities from a straight, unloaded crack on a serial P1/P2 patch.

    Use an isotropic homogeneous 2D elastic patch, unit thickness, no body
    force, eigenstrain or surface work inside the support. Match the solve's
    quadrature (UFL metadata). The taper may touch only the two free lips,
    within lip_slope * axial distance + tolerance of the negative tip axis.
    For an underintegrated P2 projection, stabilization weakly ties edge
    values to their endpoint means. It is not applied at full rank.
    """
    from . import assembly, constitutive, elements, studies
    from .constitutive.quadrature import _cell_expression
    from .results import integral

    V = displacement.function_space
    d = V.mesh
    element = V.element.basix_element
    if (d.comm.size != 1 or d.geometry.dim != 2 or d.basix_cell() != basix.CellType.triangle
            or V.dofmap.bs != 2 or element.family != basix.ElementFamily.P
            or element.degree not in (1, 2) or element.discontinuous
            or not V.element.interpolation_ident):
        raise ValueError("Use a serial planar triangular P1 or P2 vector displacement.")
    if not np.isfinite(lip_slope) or lip_slope < 0:
        raise ValueError("The free-lip slope tolerance must be finite and nonnegative.")
    scalar = fem.functionspace(d, ("P", element.degree))
    q = dolfinx_patch_weight(scalar, point=tip.point, layers=layers, tolerance=tolerance)
    dofs = V.dofmap.list
    if not np.array_equal(dofs, scalar.dofmap.list):
        raise ValueError("Incompatible vector and scalar patch numbering.")
    xy = scalar.tabulate_dof_coordinates()[:, :2]
    rel = xy - tip.point
    axial, offset = rel @ tip.extension_direction, rel @ tip.normal
    d.topology.create_connectivity(1, 2)
    surface = fem.locate_dofs_topological(scalar, 1, mesh.exterior_facet_indices(d.topology))
    active = surface[q.x.array[surface] != 0]
    if (not len(active) or np.any(axial[active] > tolerance) or
            np.any(abs(offset[active]) > tolerance + lip_slope*abs(axial[active]))):
        raise ValueError("Extension must touch only straight free crack lips; check tip and layers.")

    meta = {"quadrature_degree": 4} if quadrature is None else dict(quadrature)
    points, weights = elements.reference_quadrature('triangle', meta)
    dx = ufl.dx(domain=d, metadata=meta)
    cells = np.flatnonzero(np.any(q.x.array[dofs], axis=1)).astype(np.int32)
    local = dofs[cells]
    jac = _cell_expression(ufl.JacobianDeterminant(d), points).eval(d, cells)
    if np.any(jac.min(axis=1)*jac.max(axis=1) <= 0):
        raise ValueError("Folded or degenerate cell in tip patch.")
    projector = _reconstruction(element, points, abs(jac)*weights, stabilization)
    degree = np.bincount(local.ravel(), minlength=len(xy))
    direction = ufl.as_vector(tip.extension_direction)
    study = studies.static_solid(dimension=2, assumption=material.assumption)
    props = constitutive.isotropic_elastic(young=material.young_modulus,
                                          poisson=material.poisson_ratio, density=1.)

    def terms(u):
        stress = constitutive.stress(u, props, study=study)
        derivative = ufl.grad(u)*direction
        sample = _cell_expression(derivative, points).eval(d, cells)
        variation = fem.Function(V)
        nodal = variation.x.array.reshape((-1, 2))
        np.add.at(nodal, local, projector @ sample)
        nodal *= (q.x.array / np.maximum(1, degree))[:, None]
        return stress, derivative, ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(variation))

    def flux(a, b):
        return ufl.dot(a[0]*b[1] - .5*ufl.inner(a[0], b[2])*direction, ufl.grad(q))

    # Choose the correct trace even when both faces have identical coordinates.
    side_sum = np.zeros(len(xy))
    np.add.at(side_sum, local, offset[local].mean(axis=1)[:, None])
    away = (np.linalg.norm(rel, axis=1) > tolerance) & (degree > 0)
    actual = terms(displacement)
    # The discrete correction is meaningful only for an equilibrated displacement.
    # A nodal interpolation of a singular exact field is not such a solution.
    v = ufl.TestFunction(V)
    forces = fem.assemble_vector(assembly.make_form(ufl.inner(actual[0], ufl.sym(ufl.grad(v)))*dx))
    total = np.linalg.norm(forces.array)
    local_residual = np.linalg.norm(forces.array.reshape((-1, 2))[q.x.array != 0])
    if not np.isfinite(residual_tolerance) or not 0 < residual_tolerance < 1:
        raise ValueError("Use a positive relative residual tolerance smaller than one.")
    if not np.isfinite(total) or local_residual > residual_tolerance*total:
        raise ValueError("The free tip patch is not equilibrated; check loads, solution and quadrature.")
    E = material.effective_modulus
    modes = []
    for ki, kii in ((1., 0.), (0., 1.)):
        field = WilliamsField2D(tip, material, k_i=ki, k_ii=kii)
        w = fem.Function(V)
        for positive, side in ((True, "upper"), (False, "lower")):
            ids = away & ((side_sum >= 0) == positive)
            if np.any(ids):
                w.x.array.reshape(-1, 2)[ids] = field.displacement(xy[ids], side=side)
        aux = terms(w)
        cross = integral(flux(actual, aux) + flux(aux, actual), measure=dx)
        energy = integral(flux(aux, aux), measure=dx)
        # Weak internal work on q * recovered derivative equals (K u) . du.
        # This avoids assembling another global tangent or assuming a DOF map.
        work = integral(ufl.inner(aux[0], actual[3]) + ufl.inner(actual[0], aux[3]), measure=dx)
        self_work = integral(ufl.inner(aux[0], aux[3]), measure=dx)
        value = discrete_mode_intensity(material=material, interaction=cross, auxiliary_j=energy,
                                        interaction_work=work, auxiliary_work=self_work)
        modes.append(DiscreteMode(value, cross*E/2., (energy-self_work)*E, work*E/2.))
    j = integral(flux(actual, actual), measure=dx)
    return DiscreteTipIntegrals(tuple(modes), j, sum(m.intensity**2 for m in modes)/E,
                                relative_residual=float(local_residual/total) if total else 0.)


@dataclass(frozen=True)
class DiscreteTipStudy:
    """Topological patch sensitivity. Layers are counts, not physical radii."""

    layers: tuple[int, ...]
    integrals: tuple[DiscreteTipIntegrals, ...]
    tip: CrackTip2D | None = field(default=None, kw_only=True, repr=False, compare=False)
    material: LinearElasticFractureMaterial2D | None = field(
        default=None, kw_only=True, repr=False, compare=False)

    def at(self, layer):
        """Return the original single-patch result, never a fitted estimate."""
        return self.integrals[self.layers.index(layer)]

    def summary(self, *, diagnostics=False, units=None):
        """Report every patch, using the vector K scale even for vanishing modes.

        With diagnostics, report the signed work and auxiliary normalization
        separately for modes I (opening) and II (shear along the tip extension).
        The relative residual divides the patch internal-force norm by the full
        norm (zero for an unloaded zero field); it is not the energy mismatch.
        An optional UnitSystem labels numbers without converting them.
        """
        k = np.array([(v.k_i, v.k_ii) for v in self.integrals])
        j = np.array([v.j for v in self.integrals])
        jm = np.array([v.j_modes for v in self.integrals])
        if not all(np.isfinite(a).all() for a in (k, j, jm)):
            raise ValueError("Nonfinite discrete tip results.")
        scale = np.linalg.norm(k, axis=1).max()
        closure = np.maximum(abs(j), abs(jm))
        report = {
            "layers": self.layers,
            "K_I": k[:, 0].tolist(), "K_II": k[:, 1].tolist(),
            "J": j.tolist(), "J_modes": jm.tolist(),
            "relative_energy_mismatch": np.divide(
                abs(j - jm), closure, out=np.zeros_like(j), where=closure > 0).tolist(),
            "K_span": np.ptp(k, axis=0).tolist(),
            "K_relative_diameter": float(max(np.linalg.norm(k-row, axis=1).max()
                                             for row in k) / scale) if scale else 0.,
            "J_relative_span": _j_relative_span(j),
        }
        if diagnostics or units is not None:
            report["units"] = _integral_units(units)
        if diagnostics:
            report["tip"] = self.tip.summary() if self.tip else None
            report["material"] = self.material.summary() if self.material else None
            report["relative_residual"] = [v.relative_residual for v in self.integrals]
            report["normalization"] = "K = (raw - work_correction) / sqrt(j_ratio)"
            report["modes"] = {}
            for index, name in enumerate(("I", "II")):
                modes = [v.modes[index] for v in self.integrals]
                terms = {key: [float(getattr(m, key)) for m in modes]
                         for key in ("raw", "work_correction", "j_ratio")}
                if min(terms["j_ratio"]) <= 0 or not np.isfinite(list(terms.values())).all():
                    raise ValueError("Require finite mode terms and positive auxiliary J ratios.")
                report["modes"][name] = terms
        return report


def discrete_tip_study(*, layers, displacement, tip, material, **options):
    """Apply discrete_tip_integrals to every requested layer count on the same solution.

    No support is skipped. K_relative_diameter is the largest pairwise K-vector
    distance divided by the largest vector norm. J_relative_span divides the
    direct J range by max |J|. Neither metric measures agreement with a reference.
    """
    counts = tuple(layers)
    if (len(counts) < 2 or any(not isinstance(n, (int, np.integer)) or isinstance(n, bool)
                              or n < 0 for n in counts)
            or any(a >= b for a, b in zip(counts, counts[1:]))):
        raise ValueError("Use at least two strictly increasing nonnegative integer layer counts.")
    results = []
    for n in counts:
        try:
            results.append(discrete_tip_integrals(displacement=displacement, tip=tip,
                                                  material=material, layers=int(n), **options))
        except ValueError as exc:
            raise ValueError(f"layers={n}: {exc}") from exc
    return DiscreteTipStudy(tuple(map(int, counts)), tuple(results), tip=tip, material=material)
