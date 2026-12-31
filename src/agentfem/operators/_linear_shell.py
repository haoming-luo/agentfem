# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded experimental faceted elastic shell operator."""

import numpy as np
import ufl

from .core import OperatorForm


def _dkt_curvature(domain, xi, u, director_change, normal):
    """Discrete Kirchhoff interpolation (Batoz, Bathe & Ho, 1980).

    Along an edge the normal slope is linear. The tangential slope
    follows a cubic Hermite trace of transverse displacement. Correct
    only its midpoint; 4*l_i*l_j is the quadratic midpoint basis.
    """
    J = ufl.Jacobian(domain)
    l = (1.-xi[0]-xi[1], xi[0], xi[1])
    corners = ((0., 0.), (1., 0.), (0., 1.))
    gradient = ufl.grad(director_change)
    for i,j in ((0,1), (1,2), (2,0)):
        a, b = ufl.as_vector(corners[i]), ufl.as_vector(corners[j])
        edge = J*(b-a)
        t = edge/ufl.sqrt(ufl.dot(edge, edge))
        midpoint = director_change + ufl.grad(director_change)*(J*((a+b)/2-xi))
        mismatch = ufl.dot(t, midpoint + ufl.grad(u).T*normal)
        gradient -= 6*mismatch*ufl.outer(t, ufl.grad(l[i]*l[j]))
    P = ufl.Identity(3)-ufl.outer(normal, normal)
    return ufl.sym(P*gradient*P)


def _is_dkt_pair(space):
    import basix.ufl
    p = basix.ufl.element("P", "triangle", 1, shape=(3,))
    return space.ufl_element() == basix.ufl.mixed_element([p, p])


def _dkt_domain(argument):
    space = argument.ufl_function_space()
    domain = space.ufl_domain()
    if (not _is_dkt_pair(space) or space.mesh.geometry.dim != 3
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Use the affine triangular DKT shell field.")
    return domain


def dkt_curvature(argument):
    """Small-rotation DKT curvature tensor in the ambient 3-D frame.

    Pass the trial, test or value of fields.shell(..., interpolation="DKT").
    Contract with section axes for material-point integration. The returned
    UFL expression uses tensor shear (twice it for engineering twist).
    """
    from ._mitc4 import reference_coordinates

    domain = _dkt_domain(argument)
    normal = ufl.CellNormal(domain)
    u, rotation = ufl.split(argument)
    return _dkt_curvature(domain, reference_coordinates(argument.ufl_function_space().mesh), u,
                          ufl.cross(rotation, normal), normal)


def _is_q8(argument):
    parts = argument.ufl_function_space().ufl_element().sub_elements
    return len(parts) == 2 and parts[0].embedded_superdegree == 2


def _strains(argument, domain, xi=None, *, warped=False, dkt=False, q8=False):
    normal = ufl.CellNormal(domain)
    tangent = ufl.Identity(3) - ufl.outer(normal, normal)
    u, rotation = ufl.split(argument)
    director_change = ufl.cross(rotation, normal)
    membrane = ufl.sym(tangent * ufl.grad(u) * tangent)
    curvature = ufl.sym(tangent * ufl.grad(director_change) * tangent)
    if domain.ufl_cell().cellname == "quadrilateral" and not q8:
        from ._mitc4 import reference_coordinates, tied_shear
        if xi is None:
            xi = reference_coordinates(argument.ufl_function_space().mesh)
        if warped:
            from ._mitc4 import assumed_membrane, warped_shear
            membrane = assumed_membrane(domain, u, xi, membrane)
            # Differentiate grad(u + z*director_change) on X + z*n at z=0.
            # The change of basis cancels director rotation in rigid motion.
            curvature -= ufl.sym(tangent*ufl.grad(u)*ufl.grad(normal)*tangent)
            shear = warped_shear(domain, u, rotation, xi)
        else:
            shear = tied_shear(domain, u, rotation, normal, xi)
    elif dkt:
        if xi is None:
            from ._mitc4 import reference_coordinates
            xi = reference_coordinates(argument.ufl_function_space().mesh)
        curvature = _dkt_curvature(domain, xi, u, director_change, normal)
        shear = ufl.zero(3)
    else:
        shear = tangent * (ufl.grad(u).T * normal + director_change)
    drilling = ufl.dot(rotation - .5*ufl.curl(u), normal)
    return membrane, curvature, shear, drilling


def _vector(value, name):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite three-vector.")
    return v


def _shell_side(mesh, normal, outward_from, direction=None):
    """A normal hint fixes the physical ply order independently of cell winding."""
    from mpi4py import MPI

    if (normal is None) == (outward_from is None):
        raise ValueError("Specify exactly one of normal or outward_from.")
    owned = mesh.topology.index_map(2).size_local
    x = mesh.geometry.x[mesh.geometry.dofmaps[0][:owned]]
    a, b = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]
    n = np.cross(a, b)
    size = np.linalg.norm(n, axis=1)
    tol = 256*np.finfo(x.dtype).eps
    valid = size > tol*np.maximum(np.sum(a*a, axis=1), np.sum(b*b, axis=1))
    if normal is not None:
        hint = _vector(normal, "normal")
        data = dict(normal=hint.tolist())
    else:
        origin = _vector(outward_from, "outward_from")
        hint = x.mean(axis=1)-origin
        data = dict(outward_from=origin.tolist())
    valid &= abs(np.sum(n*hint, axis=1)) > tol*size*np.linalg.norm(hint, axis=-1)
    if direction is not None:
        axis = _vector(direction, "direction")
        valid &= np.linalg.norm(np.cross(n, axis), axis=1) > tol*size*np.linalg.norm(axis)
        data["direction"] = axis.tolist()
    if x.shape[1] == 4:
        # For a bilinear patch both signed areas and the radial triple
        # product attain their extrema at corners. Test the entire patch.
        c, d = x[:, 3]-x[:, 2], x[:, 3]-x[:, 1]
        normals = np.stack([np.cross(i, j) for i in (a, c) for j in (b, d)], axis=1)
        hints = hint if normal is not None else x-origin
        side = np.sum(normals*hints, axis=2)
        limit = tol*np.linalg.norm(normals, axis=2)*np.linalg.norm(hints, axis=-1)
        valid &= (side > limit).all(axis=1) | (side < -limit).all(axis=1)
        if direction is not None:
            # Both covariant components must vanish for a singular frame.
            # Each is linear in only the other parametric coordinate.
            def nonzero(u, v):
                pair = np.stack([u, v], axis=1)
                proj = pair @ axis
                eps = tol*np.linalg.norm(pair, axis=2)*np.linalg.norm(axis)
                return (proj > eps).all(axis=1) | (proj < -eps).all(axis=1)
            valid &= nonzero(a, c) | nonzero(b, d)
    if not mesh.comm.allreduce(bool(valid.all()), op=MPI.LAND):
        raise ValueError("Degenerate shell facet, tangential normal hint or normal ply direction.")
    return data


def _oriented_normal(mesh, data):
    from dolfinx import fem

    # The same compiled form covers planar hints and star-shaped surfaces.
    hint = data.get("normal")
    offset = np.array(hint) if hint is not None else -np.array(data["outward_from"])
    domain = mesh.ufl_domain()
    side = fem.Constant(mesh, offset) + fem.Constant(mesh, float(hint is None))*ufl.SpatialCoordinate(domain)
    raw = ufl.CellNormal(domain)
    sign = ufl.sign(ufl.dot(raw, side))
    return sign*raw, sign


def dkt_pressure(test, *, pressure, normal=None, outward_from=None, name="F_pressure"):
    """Uniform dead pressure on affine DKT triangles, including nodal moments.

    Positive pressure acts along the facet normal selected by a non-tangential
    global hint `normal`, or away from a point `outward_from`. Use negative
    pressure for the opposite force. This is not a follower load.
    """
    from dolfinx import fem

    domain = _dkt_domain(test)
    p = float(pressure)
    if not np.isfinite(p):
        raise ValueError("DKT pressure must be finite.")
    mesh = test.ufl_function_space().mesh
    data = _shell_side(mesh, normal, outward_from)
    n, _ = _oriented_normal(mesh, data)
    u, rotation = ufl.split(test)
    # At the midpoint of edge v, Hermite w adds v.(d_j-d_i)/8 to
    # (w_i+w_j)/2, with d=rotation x n. All three midpoints weigh 1/3.
    J = ufl.Jacobian(domain)
    edges = (J*ufl.as_vector(v) for v in ((1., 0.), (0., 1.), (-1., 1.)))
    offset = sum(ufl.dot(v, ufl.cross(ufl.grad(rotation)*v, n)) for v in edges)/24
    work = fem.Constant(mesh, p)*(ufl.dot(n, u)+offset)
    return OperatorForm(name=name, expression=work*ufl.dx(domain=domain, degree=2),
                        kind="dkt_pressure", role="vector", family="elastic_shell",
                        metadata=dict(data, pressure=p, configuration="reference"))


def shell_pressure(test, *, pressure, normal=None, outward_from=None, name="F_pressure"):
    """Dead normal pressure on Q1/Q8 quadrilaterals or DKT triangles (with moments)."""
    from dolfinx import fem
    from ._mitc4 import check_space

    domain = test.ufl_function_space().ufl_domain()
    if domain.ufl_cell().cellname != "quadrilateral":
        return dkt_pressure(test, pressure=pressure, normal=normal, outward_from=outward_from, name=name)
    q8 = _is_q8(test)
    check_space(domain, test, test, allow_warp=not q8, q8=q8)
    mesh = test.ufl_function_space().mesh
    data = _shell_side(mesh, normal, outward_from)
    p = float(pressure)
    if not np.isfinite(p):
        raise ValueError("Shell pressure must be finite.")
    n, _ = _oriented_normal(mesh, data)
    work = fem.Constant(mesh, p)*ufl.dot(n, ufl.split(test)[0])
    return OperatorForm(name=name, expression=work*ufl.dx(domain=domain, degree=4 if q8 else 2),
                        kind="shell_pressure", role="vector", family="elastic_shell",
                        metadata=dict(data, pressure=p, configuration="reference"))


def _laminate_response(field, data, xi=None):
    """One constitutive map for both stiffness and physical section output."""
    from dolfinx import fem

    domain = field.ufl_function_space().ufl_domain()
    mesh = field.ufl_function_space().mesh
    n, sign = _oriented_normal(mesh, data)
    axis = fem.Constant(mesh, np.asarray(data["direction"]))
    tangent = axis - n*ufl.dot(n, axis)
    a = tangent/ufl.sqrt(ufl.dot(tangent, tangent))
    b = ufl.cross(n, a)
    basis = (ufl.outer(a, a), ufl.outer(b, b), ufl.outer(a, b)+ufl.outer(b, a))

    def components(x):
        return ufl.as_vector([ufl.inner(q, x) for q in basis])

    warped = data["interpolation"] == "MITC4_PLUS_Q1_Q1"
    e, k, g, _ = _strains(field, domain, xi, dkt=True, warped=warped)
    shear = None
    if "shear_stiffness" in data:
        S = fem.Constant(mesh, np.asarray(data["shear_stiffness"]))
        axes = ufl.as_matrix([[v[i] for i in range(3)] for v in (a, b)])
        shear = axes.T*(S*(axes*g))
    strain, bend = components(e), sign*components(k)
    A, B, D = (fem.Constant(mesh, np.asarray(data["laminate"][key])) for key in "ABD")
    return A*strain+B*bend, B*strain+D*bend, shear, basis, sign


def _laminate_resultants(solution, data):
    force, moment, shear, basis, sign = _laminate_response(solution, data)
    values = {name: sum(vector[i]*q for i, q in enumerate(basis))
            for name, vector in (("SF", force), ("SM", moment))}
    if shear is not None:
        values["SQ"] = sign*shear
    return values


def _shell_expressions(solution, data, *, warped=False):
    if "laminate" in data:
        return _laminate_resultants(solution, data), data["thickness"]
    from ..backends._coefficients import live_scalars
    domain = solution.function_space.mesh
    dkt = data.get("interpolation") == "DKT"
    e, b, g, _ = _strains(solution, domain, warped=warped, dkt=dkt,
                          q8=data.get("interpolation") == "Q8")
    n = ufl.CellNormal(domain)
    P = ufl.Identity(3)-ufl.outer(n, n)
    E, nu, t, k = live_scalars(solution, data["young"], data["poisson"],
                               data["thickness"], data["shear_correction"])

    def elastic(a):
        return (1-nu)*a + nu*ufl.tr(a)*P

    expressions = {"SF": E*t/(1-nu**2)*elastic(e),
                   "SM": E*t**3/(12*(1-nu**2))*elastic(b),
                   "SQ": k*E*t/(2*(1+nu))*g}
    if dkt:
        del expressions["SQ"]  # not an independent shear constitutive law
    return expressions, t


def _drilling_work(trial, test, data):
    from dolfinx import fem

    domain = trial.ufl_function_space().ufl_domain()
    mesh = trial.ufl_function_space().mesh
    n = ufl.CellNormal(domain)
    def mismatch(field):
        u, rotation = ufl.split(field)
        if data["drilling"] == "spin":
            rotation = rotation - .5*ufl.curl(u)
        return ufl.dot(rotation, n)
    penalty = fem.Constant(mesh, data["drilling_scale"]*data["drilling_modulus"]*data["thickness"]**3)
    return penalty/ufl.CellDiameter(domain)**2*mismatch(trial)*mismatch(test)


def shell_drilling_operator(stiffness, *, name="K_drill"):
    """Numerical part already included in laminate K; half its quadratic form is stabilization energy."""
    if stiffness.kind != "linear_shell" or "laminate" not in stiffness.metadata:
        raise ValueError("Use the original laminated shell stiffness.")
    test, trial = stiffness.expression.arguments()
    work = _drilling_work(trial, test, stiffness.metadata)
    return OperatorForm(name=name, expression=work*ufl.dx(degree=2), kind="shell_drilling",
                        role="matrix", family="elastic_shell", metadata=stiffness.metadata)


def laminated_shell_operator(trial, test, *, section, direction, normal=None,
                              outward_from=None, drilling_scale=1.e-6, drilling="spin",
                              shear_correction=5/6, name="K_laminate"):
    """Small-rotation DKT triangle or MITC4 / MITC4+ quad with an ordered laminate.

    Use materials.laminate with bottom-to-top plies. The projection of
    direction defines zero degrees; positive angles rotate towards n x axis.
    Select n with normal or outward_from as in dkt_pressure. Includes section
    offset and membrane-bending coupling. Quads require ply (G13,G23);
    DKT neglects transverse shear. SQ is oriented along the declared side.
    'spin' stabilizes rotation relative to continuum spin. For a planar
    plate with independent, unloaded drilling DOFs use 'normal' to penalize
    only the absolute normal rotation (consistent spring, not objective
    for a prescribed rigid spin). Do not use for free-body dynamics.
    SF and SM are global tensors per unit width, conjugate to membrane
    strain and curvature along the chosen normal.
    """
    from ..materials import LaminateSection
    from ._mitc4 import reference_coordinates

    domain = trial.ufl_function_space().ufl_domain()
    if test.ufl_function_space().ufl_domain() != domain:
        raise ValueError("Shell trial and test must share a mesh.")
    quad = domain.ufl_cell().cellname == "quadrilateral"
    warped = False
    if quad:
        from ._mitc4 import check_space
        warped = check_space(domain, trial, test, allow_warp=True)
    else:
        _dkt_domain(trial)
        _dkt_domain(test)
        if shear_correction != 5/6:
            raise ValueError("DKT has no shear correction.")
    if drilling not in ("spin", "normal"):
        raise ValueError("Choose drilling='spin' or 'normal'.")
    if not isinstance(section, LaminateSection):
        raise TypeError("Provide a materials.laminate section.")
    if direction is None:
        raise ValueError("Specify a reference ply direction.")
    scale = float(drilling_scale)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("drilling_scale must be finite and positive.")
    mesh = trial.ufl_function_space().mesh
    data = _shell_side(mesh, normal, outward_from, direction)
    if drilling == "normal":
        from mpi4py import MPI
        x = mesh.geometry.x[mesh.geometry.dofmaps[0]]
        flat = False
        if normal is not None and not warped:
            v = x[:, 1:]-x[:, :1]
            flat = np.all(abs(v @ np.asarray(normal)) <=
                          1.e-10*np.linalg.norm(v, axis=2)*np.linalg.norm(normal))
        if not mesh.comm.allreduce(bool(flat), op=MPI.LAND):
            raise ValueError("Independent drilling requires a planar plate and its normal.")
    if quad:
        data.update(shear_stiffness=section.shear_stiffness(shear_correction).tolist(),
                    shear_correction=float(shear_correction))
    # Scale the numerical drill penalty by the stiffest ply axial modulus.
    moduli = []
    for ply in section.plies:
        Q = np.asarray(ply.material.stiffness_voigt, dtype=float)
        if (not np.isfinite(Q).all() or not np.allclose(Q, Q.T, rtol=1.e-10, atol=0.)
                or np.linalg.eigvalsh(Q).min() <= 0.):
            raise ValueError("Ply stiffness must be symmetric positive definite.")
        moduli.extend(1./np.diag(np.linalg.inv(Q))[:2])
    data.update(laminate=section.as_dict(), thickness=section.thickness,
                interpolation=("MITC4_PLUS_Q1_Q1" if warped else "MITC4_Q1_Q1" if quad else "DKT"),
                drilling=drilling, kinematics="small_rotation",
                drilling_scale=scale, drilling_modulus=float(max(moduli)))
    xi = reference_coordinates(mesh)
    force, moment, shear, basis, sign = _laminate_response(trial, data, xi)
    de, dk, dg, _ = _strains(test, domain, xi, dkt=True, warped=warped)
    work = sum(force[i]*ufl.inner(q, de)+moment[i]*sign*ufl.inner(q, dk)
               for i, q in enumerate(basis))
    if quad:
        work += ufl.dot(shear, dg)
    work += _drilling_work(trial, test, data)
    return OperatorForm(name=name, expression=work*ufl.dx(domain=domain, degree=2),
                        kind="linear_shell", role="matrix", family="elastic_shell", metadata=data)


def linear_shell_mass_operator(trial, test, *, density, thickness, inertia=None, name="M_shell"):
    """Consistent DKT or Q1 shell mass for a uniform symmetric section.

    'director' (DKT default) puts rho*t³/12 on the two tilting components.
    'isotropic' (Q1 default) also assigns numerical drilling inertia. 'hermite'
    integrates the thin DKT midsurface velocity at the three edge midpoints,
    coupling transverse velocity to nodal rotation without extra rotary mass.
    Director and Hermite mass can be singular; check the constrained space.
    """
    from ._mitc4 import check_space
    from ..backends._coefficients import live_scalars

    domain = ufl.domain.extract_unique_domain(trial)
    dkt = domain.ufl_cell().cellname == "triangle"
    if dkt:
        if _dkt_domain(trial) != _dkt_domain(test):
            raise ValueError("Shell mass trial and test must share a mesh.")
    else:
        check_space(domain, trial, test, allow_warp=True)
    if inertia is None:
        inertia = "director" if dkt else "isotropic"
    rho, h = float(density), float(thickness)
    if not np.isfinite([rho, h]).all() or min(rho, h) <= 0:
        raise ValueError("Positive finite density and thickness required.")
    r, t = live_scalars(trial, rho, h)
    u, theta = ufl.split(trial)
    v, psi = ufl.split(test)
    n = ufl.CellNormal(domain)
    if inertia == "hermite" and dkt:
        from ._mitc4 import reference_coordinates
        xi = reference_coordinates(trial.ufl_function_space().mesh)
        J = ufl.Jacobian(domain)

        def midpoint(w, spin, edge, center):
            # Edge Hermite interpolant, including the same moment arm as dkt_pressure.
            a = J*ufl.as_vector(edge)
            offset = ufl.dot(a, ufl.cross(ufl.grad(spin)*a, n))/8
            return w + ufl.grad(w)*(J*(ufl.as_vector(center)-xi)) + n*offset

        pairs = (((1.,0.), (.5,0.)), ((0.,1.), (0.,.5)), ((-1.,1.), (.5,.5)))
        mass = r*t/3*sum(ufl.inner(midpoint(u,theta,a,c), midpoint(v,psi,a,c))
                         for a,c in pairs)
    elif inertia in ("director", "isotropic"):
        rotary = (ufl.inner(ufl.cross(theta,n), ufl.cross(psi,n))
                  if inertia == "director" else ufl.inner(theta,psi))
        mass = r*t*(ufl.inner(u,v) + (t*t/12)*rotary)
    else:
        raise ValueError("Choose 'director', 'isotropic' or, on DKT only, 'hermite'.")
    return OperatorForm(name=name, expression=mass*ufl.dx(domain=domain, degree=2),
                        kind="linear_shell_mass", role="matrix", family="elastic_shell",
                        metadata={"density": rho, "thickness": h, "inertia": inertia,
                                  "drilling_inertia": "isotropic" if inertia=="isotropic" else "none"})


def linear_shell_operator(trial, test, *, young, poisson, thickness,
                          shear_correction=5/6, drilling_scale=None, name="K_shell"):
    """Small-rotation, isotropic shell on a 3D midsurface.

    Use fields.shell(domain) for global translation and axial rotation.
    Affine triangles use P2/CR1 or optional CST+DKT (no transverse shear).
    Q8 on planar facets uses 3x3 membrane, bending and drilling integration
    with 2x2 shear. Four-node facets use MITC4 shear with
    MITC4+ membrane tying on warped meshes. The section is homogeneous
    and symmetric about its reference midsurface.
    The drilling term is numerical, not an extra material modulus.
    DKT uses a weak regularization of the unused facet-normal rotation.
    """
    if drilling_scale is None:
        children = trial.ufl_function_space().ufl_element().sub_elements
        dkt = (ufl.domain.extract_unique_domain(trial).ufl_cell().cellname == "triangle"
               and len(children) == 2 and children[0].embedded_superdegree == 1)
        drilling_scale = 1.e-6 if dkt else 1.
    if ufl.domain.extract_unique_domain(trial).ufl_cell().cellname == "quadrilateral":
        return _mitc4_plus_operator(trial, test, young=young, poisson=poisson,
                                    thickness=thickness, shear_correction=shear_correction,
                                    drilling_scale=drilling_scale, name=name)
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=False)


def _mitc4_operator(trial, test, *, young, poisson, thickness,
                    shear_correction=5/6, drilling_scale=1., name="K_shell"):
    """Internal elastic four-node candidate. Not admitted for nonlinear shells."""
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=True)


def _mitc4_plus_operator(trial, test, *, young, poisson, thickness,
                         shear_correction=5/6, drilling_scale=1., name="K_shell"):
    """Internal normal-director candidate with 2017 MITC4+ membrane tying."""
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=True, allow_warp=True)


def _section_parameters(young, poisson, thickness, shear_correction, drilling_scale):
    E, nu, t, k, drill = map(float, (young, poisson, thickness,
                                    shear_correction, drilling_scale))
    if (not np.isfinite([E, nu, t, k, drill]).all()
            or min(E, t, k, drill) <= 0 or not -1 < nu < .5):
        raise ValueError("Shell needs positive finite E/t/k/drilling and -1 < nu < 0.5.")
    return E, nu, t, k, drill


def _check_nonlinear_shell(space, *, young, poisson, thickness,
                           shear_correction=5/6, drilling_scale=1.):
    """Nonlinear shell kinematics assume affine triangular facets."""
    _section_parameters(young, poisson, thickness, shear_correction, drilling_scale)
    _check_triangle(space.mesh.ufl_domain(), space.mesh, space)


def _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                  drilling_scale, name, *, quadrilateral, allow_warp=False):
    E, nu, t, k, drill = _section_parameters(young, poisson, thickness, shear_correction,
                                             drilling_scale)
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain:
        raise ValueError("Shell trial/test must share a mesh.")
    mesh = domain.ufl_cargo()
    xi = None
    warped = False
    q8 = quadrilateral and _is_q8(trial)
    if quadrilateral:
        from ._mitc4 import check_space, reference_coordinates
        warped = check_space(domain, trial, test, allow_warp=allow_warp and not q8, q8=q8)
        if not q8:
            xi = reference_coordinates(trial.ufl_function_space().mesh)
    dkt = False
    if not quadrilateral:
        dkt = all(_is_dkt_pair(a.ufl_function_space()) for a in (trial, test))
        if dkt:
            if mesh.geometry.dim != 3 or domain.ufl_coordinate_element().embedded_superdegree != 1:
                raise ValueError("DKT requires affine triangular facets embedded in 3D.")
            if shear_correction != 5/6:
                raise ValueError("DKT has no shear correction.")
            from ._mitc4 import reference_coordinates
            xi = reference_coordinates(trial.ufl_function_space().mesh)
        else:
            _check_triangle(domain, mesh, trial.ufl_function_space(), test.ufl_function_space())
    e, b, g, d = _strains(trial, domain, xi, warped=warped, dkt=dkt, q8=q8)
    ev, bv, gv, dv = _strains(test, domain, xi, warped=warped, dkt=dkt, q8=q8)

    from ..backends._coefficients import live_scalars
    parameters = E, nu, t, k, drill
    E, nu, t, k, drill = live_scalars(trial, *parameters)

    def isotropic(a, v):
        return (1-nu)*ufl.inner(a, v) + nu*ufl.tr(a)*ufl.tr(v)

    density = E*t/(1-nu**2)*isotropic(e, ev)
    density += E*t**3/(12*(1-nu**2))*isotropic(b, bv)
    shear = k*E*t/(2*(1+nu))*ufl.inner(g, gv)
    spin = drill*E*t**3/ufl.CellDiameter(domain)**2*d*dv
    dx = ufl.dx(domain=domain, degree=2)
    work = ((density + spin)*ufl.dx(domain=domain, degree=4) + shear*dx
            if q8 else (density + shear + spin)*dx)
    E, nu, t, k, drill = parameters
    return OperatorForm(name=name, expression=work,
        kind="linear_shell", role="matrix", family="elastic_shell",
        metadata={"young": E, "poisson": nu, "thickness": t,
                  "shear_correction": k, "drilling_scale": drill,
                  "kinematics": "small_rotation",
                  "interpolation": ("Q8" if q8 else "DKT" if dkt else "MITC4_PLUS_Q1_Q1" if warped else
                                    "MITC4_Q1_Q1" if quadrilateral else "P2_CR1"),
                  "scope": ("experimental_bilinear_normal_director" if warped else
                            "experimental_faceted_isotropic_midsurface")})


def _check_triangle(domain, mesh, *spaces):
    if (mesh.topology.dim != 2 or mesh.geometry.dim != 3
            or domain.ufl_cell().cellname != "triangle"
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Shell needs affine triangular surface cells embedded in 3D.")
    for space in spaces:
        children = space.ufl_element().sub_elements
        if (len(children) != 2 or children[0].family_name != "P"
                or children[0].discontinuous or children[0].embedded_superdegree != 2
                or children[1].family_name != "CR" or children[1].embedded_superdegree != 1
                or any(child.reference_value_shape != (3,) for child in children)):
            raise ValueError("Shell needs mixed vector P2 / vector CR1 interpolation.")
