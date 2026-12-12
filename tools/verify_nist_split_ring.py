"""Release-only, uniform circular-ring diagnostic; mm and MPa.

Only intact-ring measurements enter the predictor. This plane-stress
slender-ring limit does not reconstruct the drawing or its plastic history.
"""
import argparse
import json
import numpy as np


def intact_mid_profile():
    """Fig. 8, filled squares only: nominal depth in mm, hoop stress in MPa."""
    return np.arange(8)*.4, np.array([25.,70.,74.,90.,84.,-15.,-214.,-196.])


def _section(depth, stress, thickness, inner_radius, young):
    # Integrate piecewise between actual measurement depths, with constant
    # continuation beyond the last measured point. z is positive outwards.
    depth, stress = np.asarray(depth), np.asarray(stress)
    if (depth.ndim != 1 or depth.size < 2 or depth.shape != stress.shape
            or not np.isfinite(np.r_[depth, stress, thickness, inner_radius, young]).all()
            or np.any(np.diff(depth) <= 0) or min(thickness, inner_radius, young) <= 0):
        raise ValueError("Invalid ring geometry, modulus or measured profile.")
    radius = inner_radius + thickness/2
    edges = np.unique(np.clip(np.r_[0., depth, thickness], 0, thickness))
    a, b = edges[:-1,None], edges[1:,None]
    xi, wi = np.polynomial.legendre.leggauss(5)
    x = (.5*(a+b)+.5*(b-a)*xi).ravel()
    w = (.5*(b-a)*wi).ravel()
    z = thickness/2-x
    V = np.column_stack([np.ones_like(z), z])
    # For a circular material arc the layer length per unit chart length
    # is 1+z/R. Equilibrate both released hoop force and bending moment.
    K = V.T @ ((w*young/(1+z/radius))[:,None]*V)
    N = V.T @ (w*np.interp(x,depth,stress))
    return K, N


def predict_opening(depth, stress, thickness, inner_radius, young):
    K, N = _section(depth, stress, thickness, inner_radius, young)
    radius = inner_radius+thickness/2
    strain, dk = np.linalg.solve(K,-N)
    radius_after = (1+strain)/(1/radius+dk)
    return float(2*radius_after*abs(np.sin(np.pi*radius*dk)))


def shell_opening(n, thickness, radius, young, moment, *, report_surfaces=False, cut_force=0.):
    """Linear elastic recovery of an already formed ring, not a forming solve.

    Model half the circumference and half the 8 mm width by reflection.
    The axisymmetric baseline releases the through-wall bending moment only.
    Optional tangential force (+Y, N/mm width) probes cut-load sensitivity,
    not an inferred experimental load. No displacement fit or
    post-cut quantity supplies the load.
    """
    import ufl
    from basix.ufl import element, mixed_element
    from dolfinx import fem, mesh as dm
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI
    from agentfem import mesh
    from agentfem.operators._linear_shell import linear_shell_operator

    comm = MPI.COMM_SELF
    nx = max(2, round(4*n/(np.pi*radius)))
    x, a = np.meshgrid(np.linspace(0,4,nx+1),np.linspace(0,np.pi,n+1), indexing="ij")
    xyz = np.column_stack((x.ravel(),radius*np.sin(a.ravel()),radius*np.cos(a.ravel())))
    cells = []
    for i in range(nx):
        for j in range(n):
            p = i*(n+1)+j
            cells.extend(((p,p+n+1,p+1),(p+1,p+n+1,p+n+2)))
    domain = mesh.from_arrays(cells=np.array(cells),coordinates=xyz,
        coordinate_element=ufl.Mesh(element("Lagrange","triangle",1,shape=(3,))),comm=comm)
    W = fem.functionspace(domain,mixed_element([element("P","triangle",2,shape=(3,)),
                                                element("CR","triangle",1,shape=(3,))]))
    q, v = ufl.TrialFunction(W), ufl.TestFunction(W)
    op = linear_shell_operator(q,v,young=young,poisson=.3,thickness=thickness)
    fixed = []
    for selector, parts in ((lambda s: np.isclose(s[2],radius), ((0,1),(1,0),(1,2))),
                            (lambda s: np.isclose(s[0],0.), ((0,0),(1,1),(1,2)))):
        f = dm.locate_entities_boundary(domain,1,selector)
        for part,axis in parts:
            fixed.extend(fem.locate_dofs_topological(W.sub(part).sub(axis),1,f))
    pin = dm.locate_entities_boundary(domain,0,lambda s: np.isclose(s[0],0.) & np.isclose(s[2],radius))
    fixed.extend(fem.locate_dofs_topological(W.sub(0).sub(2),0,pin))
    bc = fem.dirichletbc(fem.Function(W),np.unique(fixed).astype(np.int32))
    edge = np.sort(dm.locate_entities_boundary(domain,1,lambda s: np.isclose(s[2],-radius)))
    tags = dm.meshtags(domain,1,edge,np.ones(len(edge),dtype=np.int32))
    ds = ufl.Measure("ds",domain=domain,subdomain_data=tags)(1)
    du, rotation = ufl.split(v)
    work = moment*rotation[0] + cut_force*du[1]
    problem = LinearProblem(op.expression,work*ds,bcs=[bc],
        petsc_options_prefix="nist_release_",petsc_options={"ksp_type":"preonly","pc_type":"lu"})
    u = problem.solve()
    if problem.solver.getConvergedReason() <= 0:
        raise RuntimeError("Split-ring linear release failed.")
    def two_lips(field):
        return 2*float(fem.assemble_scalar(fem.form(field*ds)))/4
    gap = two_lips(ufl.split(u)[0][1])
    if report_surfaces:
        # The reference normal at the cut is -Z; (theta x -Z)_y = theta_x.
        # Evaluate at the same axial locations, without moving the camera,
        # rescaling the radius or changing the moment applied at the cut.
        offset = thickness/2*two_lips(ufl.split(u)[1][0])
        return {"inner":gap-offset, "mid":gap, "outer":gap+offset}
    return gap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", action="store_true", help="run the independent shell mesh sweep")
    args = parser.parse_args()
    # Gnaeupel-Herold et al., MSEA 399 (2005), Fig 8: filled squares
    # (intact mid-ring; approximate digitization), NOT the stress difference.
    depth, stress = intact_mid_profile()
    # Punch radius from Sec. 2.1; not a measured unloaded inner radius.
    # Fig. 3b gives the top and bottom thickness, not the middle value.
    # Use nominal sampled depth for the middle; disclose model sensitivity.
    nominal = predict_opening(depth, stress, 2.8, 50., 205000.)
    bracket = [predict_opening(depth,stress,t,50.,e)
               for t in (2.7,2.8,2.95) for e in (200000.,205000.,210000.)]
    observed, spread = 10.4, .2  # Table 1; comparison only, never solver inputs.
    sweep = {}
    if args.shell:
        _, nm = _section(depth,stress,2.8,50.,205000.)
        sweep = {str(n):shell_opening(n,2.8,51.4,205000.,nm[1]) for n in (32,64,128)}
    # Fig. 4(a): single azimuth, unlike the mid-ring average. Approximate
    # thicknesses from Fig. 3(b); extrapolation at an unmeasured skin is
    # constant. These are sensitivity diagnostics, not axisymmetric ground truth.
    single_azimuth = {}
    if args.shell:
        for label, thickness, profile, measurement in (
            ("top",2.92,[35.,62.,78.,130.,125.,18.,-300.,-255.],12.9),
            ("bottom",2.70,[32.,46.,36.,30.,31.,20.,-98.,-193.],7.4)):
            _, loads = _section(depth,profile,thickness,50.,205000.)
            gap = shell_opening(128,thickness,50.+thickness/2,205000.,loads[1])
            single_azimuth[label] = dict(predicted_mm=gap, measured_mm=measurement)
    print(json.dumps(dict(reduced_prediction_mm=nominal, shell_opening_mm=sweep, measured_mm=observed,
        reduced_signed_error_mm=nominal-observed, reduced_within_reported_band=abs(nominal-observed)<=spread,
        shell_signed_error_mm=sweep["128"]-observed if sweep else None,
        shell_within_reported_band=abs(sweep["128"]-observed)<=spread if sweep else None,
        reduced_sensitivity_mm=[min(bracket),max(bracket)],
        single_azimuth_diagnostics=single_azimuth), indent=2))
