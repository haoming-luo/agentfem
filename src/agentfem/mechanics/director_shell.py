# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, initially planar Q4 with a unit director and one in-plane point.

A rate-form J2 section uses the tabulated isotropic material data, not the
multiplicative history of a logarithmic MITC4 section. All increments run in
an owned native window; no user code observes the provisional generation.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ..time._resident_state import fingerprint


def _number(name, x, *, zero=False):
    if (not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x)
            or (x < 0 if zero else x <= 0)):
        raise ValueError(f"Invalid director-shell {name}.")
    return float(x)


def _membrane_modes(xy, t, E, nu):
    """Condense four zero-mean incompatible gradients on the initial section."""
    direction = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    # The non-affine displacement is h*xi*eta/4. The Jacobian ratio
    # makes both internal modes orthogonal to a constant stress, even
    # on a trapezoid. Use 2x2 quadrature here only, never in the J2 loop.
    xy = xy - xy[:, :1]
    center = xy.transpose(0, 2, 1) @ (direction / 4)
    det = np.linalg.det(center)
    inverse = np.linalg.inv(center)
    D = E / (1-nu**2)*np.array([[1., nu, 0.], [nu, 1., 0.], [0., 0., (1-nu)/2]])
    K = np.zeros((len(xy), 6, 6))
    for r, s in direction / np.sqrt(3):
        jac = xy.transpose(0, 2, 1) @ (direction*(1+direction[:, ::-1]*[s, r]) / 4)
        j = np.linalg.det(jac)
        # h/4 * xi*eta, plus the two enhanced modes in both directions.
        grad = np.empty((len(xy), 3, 2))
        grad[:, 0] = np.array([s, r]) @ np.linalg.inv(jac) / 4
        grad[:, 1:] = np.array([r, s])[None, :, None]*inverse*(det/j)[:, None, None]
        B = np.zeros((len(xy), 3, 6))
        B[:, 0, ::2] = B[:, 2, 1::2] = grad[:, :, 0]
        B[:, 1, 1::2] = B[:, 2, ::2] = grad[:, :, 1]
        K += (t*j)[:, None, None]*(B.transpose(0, 2, 1) @ D @ B)
    # Static condensation: no additional global or history unknowns.
    return K[:, :2, :2] - K[:, :2, 2:] @ np.linalg.solve(K[:, 2:, 2:], K[:, 2:, :2])


def _prepare(xyz, cells, material, t, rho, hg, shear, tools, damping, target, stabilization):
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or not len(xyz) or np.ptp(xyz[:, 2]) != 0):
        raise ValueError("Expected a flat reference sheet parallel to XY.")
    ids = np.asarray(cells)
    if (ids.ndim != 2 or not len(ids) or ids.shape[1] != 4 or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= len(xyz))):
        raise ValueError("Expected cyclic quadrilateral node indices.")
    x, y = xyz[ids, :2].transpose(2, 0, 1)
    def shift(v):
        return np.roll(v, -1, axis=1)
    dx, dy = shift(x)-x, shift(y)-y
    corner = dy*np.roll(dx, 1, axis=1) - dx*np.roll(dy, 1, axis=1)
    if np.any(corner <= 0):
        raise ValueError("Require convex, counterclockwise, nonsingular Q4 cells.")
    # Reference derivatives at the centre; hx is orthogonal to all affine fields.
    a, b = shift(y)-np.roll(y, 1, axis=1), np.roll(x, 1, axis=1)-shift(x)
    area = .5*np.sum(a*(x-x[:, :1]), axis=1)
    a /= 2*area[:, None]
    b /= 2*area[:, None]
    sign = np.array([1., -1., 1., -1.])
    mode = sign - (x@sign)[:, None]*a - (y@sign)[:, None]*b
    gradient = (a*a+b*b).sum(axis=1)
    E, nu = material.young, material.poisson
    mu = .5*E/(1+nu)
    volume = area*t
    stiffness = hg * mu*volume * gradient / (mode*mode).sum(axis=1)
    twist = hg * mu*volume*t*t/12
    # Integrate N_i det(J) exactly. The flat Q4 determinant is affine;
    # corner[i] is four times its value at vertex i. Equal shares put
    # a uniform pressure at the vertex average instead of the centroid.
    share = (2. + corner/area[:, None])/12.
    conn = np.column_stack((ids, a, b, mode, area, stiffness, twist, area[:, None]*share))
    # Structure uses a cell norm, so cover the lightest corner. Contact
    # and damping already use the same shares as mass and rotary inertia.
    # This estimates the initial spectrum, not nonlinear stability.
    lightest = 4.*share.min(axis=1)
    # For the shear and twist cross terms use (A+B)^2 <= 2(A^2+B^2).
    xy = xyz[ids, :2]
    rel = xy - xy.mean(axis=1, keepdims=True)
    lever = mode[..., None]*rel
    lever -= lever.mean(axis=1, keepdims=True)
    coupling = .25*(lever**2).sum(axis=(1, 2))
    grad = np.stack((a, b), axis=2)
    xi, eta = grad[:, 1]+grad[:, 2], grad[:, 2]+grad[:, 3]
    # Row norm bound on the edge-tied shear map from director changes.
    u = xy[:, [1, 1, 2, 2]] - xy[:, [0, 0, 3, 3]]
    v = xy[:, [3, 2, 2, 3]] - xy[:, [0, 1, 1, 0]]
    tie = (xi[:, None, :, None]*u[:, :, None, :] + eta[:, None, :, None]*v[:, :, None, :])/4
    shear_norm = (tie**2).sum(axis=(1, 2, 3))
    elastic = E/(1-abs(nu)) * volume*gradient
    artificial = hg*mu*volume*gradient
    bend = (elastic+2*artificial)*t*t/12
    transverse = 2*mu*volume*shear
    normal = sum(p.law.penalty for p in tools)
    slip = sum(p.friction.tangential_penalty for p in tools if p.friction)
    # Sum the per-tool penalty bounds, including the friction lever arm.
    extra, correction, limited = 0., None, 0
    if stabilization == "enhanced":
        # Retain a coercive floor after saturation, but never make a
        # slender elastic mode stiffer than its condensed solution.
        values, basis = np.linalg.eigh(_membrane_modes(xy, t, E, nu))
        limited = int(np.count_nonzero(values[:, 0] < stiffness))
        if not np.all(values > 0):
            raise ValueError("Singular enhanced Q4 plane-stress modes.")
        def components(eigenvalues):
            tensor = (basis*eigenvalues[:, None, :]) @ basis.transpose(0, 2, 1)
            return tensor[:, (0, 0, 1), (0, 1, 1)]
        difference = values-stiffness[:, None]
        delta = np.maximum(0., difference)
        correction = np.ascontiguousarray(
            np.column_stack((components(delta), components(np.minimum(0., difference)))))
        extra = delta[:, 1]*(mode*mode).sum(axis=1)
    elif stabilization != "uniform":
        raise ValueError("Choose membrane_stabilization='uniform' or 'enhanced'.")
    kt = np.maximum(elastic+artificial+extra, transverse*gradient+2*artificial)/lightest
    kt += (.25*normal+.5*slip)*area
    kr = (bend + transverse*shear_norm + 2*stiffness*coupling)/lightest + slip*area*t*t/8
    # Half-step dashpot: dt^2 K/4 + dt C/2 <= M, C proportional to sqrt(M).
    drag = .25*damping*np.sqrt(area)*sum(np.sqrt(p.law.penalty) for p in tools)
    kt = (drag+np.sqrt(kt+drag*drag))**2
    # Retain the previous dilatational and through-thickness safety floors.
    membrane = 1.85*E/(1-nu**2) * volume*gradient
    kt = np.maximum(kt, membrane + 1.5*normal*area)
    kr = np.maximum(kr, membrane*t*t/12 + 2*mu*volume)
    mass, rotary = rho*volume, rho*volume*t*t/12
    def estimate():
        return float(np.sqrt(np.minimum(mass/kt, rotary/kr).min()))
    physical = estimate()
    if target is not None:
        factor = _number("mass target dt", target)**2
        mass = np.maximum(mass, kt*factor)
        rotary = np.maximum(rotary, kr*factor)
    def lump(q):
        return np.bincount(ids.ravel().astype(np.intp), weights=(q[:, None]*share).ravel(), minlength=len(xyz))
    weights = np.column_stack((lump(area), lump(mass), lump(rotary)))
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Every Q4 node needs positive finite inertia.")
    return conn, weights, physical, estimate(), correction, limited


def _contact_gauge(xyz, cells, t, mode):
    """Optional local bound for a nodal contact envelope, not section thinning.

    Within each convex element, stop opposing nodal envelopes from meeting
    the opposite side's envelope: twice the radius may not exceed the
    shortest vertex-to-opposite-segment distance. This local bound is not
    a nonlocal self-contact search.
    """
    if mode is None:
        return np.full(len(xyz), t)
    if mode not in ("facet", "dual"):
        raise ValueError("Use contact_thickness_limit='facet', 'dual' or None.")
    p = xyz[np.asarray(cells)]
    width = np.full(len(p), t)
    # The median dual partitions each Q4 into four corner patches.
    # Limit the diameter by the distance to the first non-incident
    # subfacet, including both midpoint-to-centre segments.
    centre = p.mean(axis=1, keepdims=True)
    for direction in (-1, 1):
        a = np.roll(p, direction, axis=1)
        b = np.roll(p, 2, axis=1)
        if mode == "dual":
            a, b = (a+p)*.5, centre
        edge = b - a
        v = p - a
        q = np.clip((v*edge).sum(axis=-1)/(edge*edge).sum(axis=-1), 0., 1.)
        distance = np.linalg.norm(v - q[..., None]*edge, axis=-1)
        width = np.minimum(width, distance.min(axis=1))
    gauge = np.full(len(xyz), t)
    np.minimum.at(gauge, cells, width[:, None])
    return gauge


def _tool(pair, xyz, gauge, damping, limit):
    from ..boundary_models.shell_surface import ShellSurfaceContact, ToolProjector
    from ..boundary_models.rigid import TriangulatedRigidSurface
    from ..boundary_models._surface_response import _built_in_laws
    if (type(pair) is not ShellSurfaceContact or not _built_in_laws(pair)
            or pair.region is not None or pair.force_control
            or pair.rim != "leave" or type(pair.body.surface) is not TriangulatedRigidSurface
            or pair.quadrature_degree != 4 or pair.initial_penetration_limit):
        raise ValueError("Nodal Q4 contact requires a translating triangle tool, rim='leave', "
                         "default face options and an initially clear whole sheet.")
    surface = pair.body.surface
    pos = pair.position(0.)
    # Unlike an incremental narrow band, the initial query must be unbounded.
    projection, _, outside = ToolProjector(pair).evaluate(xyz-pos)
    if (projection.signed_gaps[~outside] < gauge[~outside]/2 - surface.tolerance).any():
        raise ValueError(f"{pair.name}: initial Q4 penetration.")
    order = np.argsort(surface.facet_ids)
    triangles = surface.vertices[surface.triangles[order]]
    f = pair.friction
    options = [pair.law.penalty, f.tangential_penalty if f else 0., f.coefficient if f else 0.,
               1. if pair.side == "top" else -1., damping, limit,
               float(pair.thickness_mode == "isochoric"), surface.tolerance,
               surface.ambiguity_tolerance, *pos]
    return np.ascontiguousarray(triangles, dtype=float), np.array(options, dtype=float)


@dataclass(frozen=True)
class DirectorState:
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray
    layers: np.ndarray
    energy: dict
    contacts: dict


class DirectorShell:
    """Single-rank explicit Q4 plan. Use cyclic connectivity counterclockwise about +Z.

    Kinematic columns are translations and changes in the director, not
    rotation angles. The layers run from bottom to top: membrane mean,
    half-difference, shear stress, accumulated equivalent plastic strain.
    """

    def __init__(self, *, coordinates, cells, thickness, density, material, dt, hourglass, layers=7,
                 fixed=None, initial_velocity=None, shear_factor=5./6,
                 tools=(), contact_damping=0., penetration_limit=None, mass_target_dt=None,
                 contact_thickness_limit=None, membrane_stabilization="uniform"):
        from ..constitutive import Hill48Plasticity
        from ..provenance import content_fingerprint

        if type(material) is not Hill48Plasticity or tuple(material.as_dict()["ratios"]) != (1.,)*6:
            raise ValueError("Director Q4 needs an isotropic J2 table (six unit yield ratios).")
        if not isinstance(layers, Integral) or not (3 <= layers <= 101 and layers % 2):
            raise ValueError("Simpson integration requires 3 to 101 layers, odd.")
        self._dt = _number("dt", dt)
        t = _number("thickness", thickness)
        rho = _number("density", density)
        hg = _number("hourglass stiffness", hourglass)
        shear = _number("shear correction", shear_factor)
        damping = _number("contact damping", contact_damping, zero=True)
        limit = .5*t if penetration_limit is None else _number("penetration limit", penetration_limit)
        xyz = np.asarray(coordinates, dtype=float)
        self._tools = tuple(tools)
        if len({p.name for p in self._tools}) != len(self._tools):
            raise ValueError("Use distinct Q4 contact names.")
        if not self._tools and (damping or penetration_limit is not None or contact_thickness_limit is not None):
            raise ValueError("Contact controls require a tool.")
        conn, weights, base, selected, correction, limited = _prepare(
            xyz, cells, material, t, rho, hg, shear, self._tools, damping, mass_target_dt, membrane_stabilization)
        if self.dt > selected*(1+1.e-14):
            raise ValueError(f"Explicit director dt exceeds initial estimate {selected:g}.")
        gauge = _contact_gauge(xyz, np.asarray(cells), t, contact_thickness_limit)
        if contact_thickness_limit and any(p.thickness_mode != "fixed_nominal" for p in self._tools):
            raise ValueError("Facet-limited envelopes require fixed_nominal thickness.")
        faces = tuple(_tool(pair, xyz, gauge, damping, limit) for pair in self._tools)
        n, m = len(xyz), len(conn)
        self._shape = n, m, int(layers)
        mask = np.zeros((n, 6), bool) if fixed is None else np.asarray(fixed)
        v = (np.zeros((n, 6)) if initial_velocity is None else
             np.ascontiguousarray(initial_velocity, dtype=float))
        if (mask.shape != (n, 6) or mask.dtype != bool or v.shape != mask.shape
                or np.any(mask[:, 5] & ~mask[:, 3:5].all(axis=1))):
            raise ValueError("Invalid Q4 constraint or velocity shape; constrain director x and/or y.")
        if np.any(v[mask]) or np.any(v[:, 5]):
            raise ValueError("Initial velocity must satisfy supports and director tangency.")
        nodes = np.column_stack((xyz, weights, mask @ (1 << np.arange(6)), gauge))
        self.mass = weights[:, 1:].copy()
        self.mass.setflags(write=False)
        mass0 = weights[:, 0].sum()*rho*t
        self._summary = dict(element="director_q4", in_plane_points=1, thickness_layers=int(layers),
            material="corotational_plane_stress_j2", thickness=t, density=rho,
            integration="simpson", shear_factor=shear, hourglass=hg, dt=self.dt,
            mass_target_dt=mass_target_dt, physical_mass=float(mass0),
            mass_factor=float(self.mass[:, 0].sum()/mass0),
            rotary_factor=float(self.mass[:, 1].sum()/(mass0*t*t/12)),
            initial_dt_estimate=selected, physical_dt_estimate=base,
            membrane_stabilization=membrane_stabilization, membrane_floor_clipped_cells=limited,
            contact_thickness_limit=contact_thickness_limit, minimum_contact_thickness=float(gauge.min()),
            maximum_contact_thickness=float(gauge.max()), nodal_area_rule="integrated_q4",
            limited_contact_nodes=int(np.count_nonzero(gauge < t)),
            contact="nodal_envelope", contact_damping=damping, penetration_limit=limit)
        info = material.as_dict()
        table = np.array([info["plastic_strain"], info["yield_stress"]], dtype=float)
        shear_modulus = .5*material.young/(1+material.poisson)
        spec = np.array([material.young, material.poisson, t, shear*shear_modulus, self.dt])
        w = np.full(layers, 2.)
        w[1::2] = 4.
        w[[0, -1]] = 1.
        rule = np.column_stack((np.linspace(-.5, .5, layers), w/w.sum()))
        enhanced = () if correction is None else (correction,)
        self._identity = fingerprint("director_q4.v5" if not enhanced else "director_q4.enhanced.v1",
            nodes, conn, spec, table, rule, v, *enhanced,
            content_fingerprint([pair.summary() for pair in self._tools]),
            *(a for face in faces for a in face))
        try:
            from .. import _hill_surface
            if not hasattr(_hill_surface, "_q4_summary"):
                raise RuntimeError("Update the native shell extension for integrated Q4 areas.")
            self._native = _hill_surface
            self._plan = self._native._q4_create(nodes, conn, spec, table, rule, faces, v, *enhanced)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Director Q4 requires the native shell extension for this version.") from exc
        self._increment = 0

    @property
    def dt(self):
        return self._dt

    @property
    def increment(self):
        return self._increment

    def summary(self):
        """Report accepted values only. Beyond the last knot the yield stress is held constant."""
        idle, limit, peak, cells, points = self._native._q4_summary(self._plan)
        _, m, layers = self._shape
        return dict(self._summary, increment=self.increment, accepted_time=self.increment*self.dt,
                    stationary_intervals=int(idle),
                    hardening=dict(last_plastic_strain=limit, max_equivalent_plastic_strain=peak,
                                   extrapolation="constant_yield_stress", cells=m, points=m*layers,
                                   cells_beyond_table=cells, points_beyond_table=points),
                    backend="native_q4", identity=self._identity)

    def advance(self, count, *, workers=1):
        """Advance a bounded window, preserving the last successful state on failure."""
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
            raise ValueError("Expected a nonnegative integer increment count.")
        if not isinstance(workers, Integral) or isinstance(workers, bool) or not 1 <= workers <= 64:
            raise ValueError("Specify between 1 and 64 Q4 workers.")
        while count:
            size = min(int(count), 512)
            path = np.zeros(1)
            if self._tools:
                times = (self.increment + np.arange(1, size+1))*self.dt
                path = np.array([[tool.position(t) for tool in self._tools] for t in times])
            try:
                self._increment = self._native._q4_run(self._plan, size, path, int(workers))
            except BaseException:
                self._increment, _ = self._native._q4_snapshot(self._plan)
                raise
            count -= size

    def probe(self, u):
        """Noncommitting, unconstrained internal forces from the accepted section."""
        n, m, l = self._shape
        value = np.ascontiguousarray(u, dtype=float)
        if value.shape != (n, 6):
            raise ValueError("Q4 probe requires nodal displacement and director change.")
        f, layers, energy = self._native._q4_probe(self._plan, value)
        return dict(internal=np.frombuffer(f).reshape(n, 6),
                    layers=np.frombuffer(layers).reshape(m, l, 4), hourglass_energy=energy)

    @property
    def state(self):
        _, raw = self._native._q4_snapshot(self._plan)
        n, m, l = self._shape
        data = np.frombuffer(raw)
        motion = data[:18*n].reshape(n,3,6)
        start = 30*n + 6*m
        history = data[start:start+4*m*l].reshape(m,l,4)
        return DirectorState(*motion.transpose(1, 0, 2), history, *self._reports(data))

    def diagnostics(self):
        """Return energy and contact histories without copying nodal and layer fields."""
        _, raw = self._native._q4_snapshot(self._plan, True)
        return self._reports(np.frombuffer(raw))

    def _reports(self, data):
        faces = data[-8-16*len(self._tools):-8].reshape(-1, 16)
        contacts = {}
        for pair, row in zip(self._tools, faces, strict=True):
            contacts[pair.name] = dict(force=row[:3], moment=row[3:6], position=row[6:9],
                active=int(row[9]), penetration=float(row[10]), friction_dissipation=float(row[11]),
                tool_work=float(row[12]), damping_dissipation=float(row[13]), spring_energy=float(row[14]),
                separation_release=float(row[15]))
        keys = "kinetic plastic_work hourglass_energy internal_work external_work projection_loss kinetic_correction".split()
        return dict(zip(keys, map(float, data[-8:-1]), strict=True)), contacts

    def save(self, path, *, path_identity):
        from ..checkpointing import atomic_savez
        i, raw = self._native._q4_snapshot(self._plan)
        data = np.frombuffer(raw)
        if not isinstance(path_identity, str) or not path_identity.strip():
            raise ValueError("Supply the Q4 loading path identity.")
        return atomic_savez(path, index=i, fields=data,
                            digest=fingerprint(self._identity, path_identity, i, data))

    def load(self, path, *, path_identity, max_increment=None):
        if self.increment or not isinstance(path_identity, str) or not path_identity.strip():
            raise ValueError("Restore onto a fresh director shell with loading path identity.")
        # Validate the original scalar before conversion. int(2.9) would pass
        # an intact digest for increment 2 and silently accept a damaged clock.
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected a Q4 checkpoint archive.")
        with archive:
            if sorted(archive.files) != ["digest", "fields", "index"]:
                raise ValueError("Incomplete or ambiguous Q4 checkpoint.")
            index = archive["index"]
            if index.ndim or index.dtype.kind not in "iu":
                raise ValueError("Q4 checkpoint increment must be an integer scalar.")
            i = int(index)
            if not 0 <= i < 2**53 or (max_increment is not None and i > max_increment):
                raise ValueError("Q4 checkpoint increment is outside the requested trajectory.")
            fields, digest = archive["fields"], archive["digest"]
            if (fields.ndim != 1 or fields.dtype != np.float64 or not np.isfinite(fields).all()
                    or digest.ndim or digest.item() != fingerprint(self._identity, path_identity, i, fields)):
                raise ValueError("Q4 checkpoint does not match this trajectory. Check mesh, material, "
                                 "loading and time grid. Restart older equal-area models from zero.")
        self._native._q4_restore(self._plan, i, fields)
        self._increment = i
