"""Coarse three-tool seating and optional frictional short-stroke diagnostic.

Pass the frozen full-stroke Standard deck. Units in the solve: N, mm, MPa.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh as dm
from mpi4py import MPI

from agentfem import mesh
from agentfem.boundary_models._rounded_corner import rounded_corner_gap_form
from agentfem.boundary_models._soft_pressure import exponential_pressure
from agentfem.constitutive._hill48 import HillPointMaterial
from agentfem.operators._plastic_shell import PlasticShellAssembly


def run(deck, *, seat_only=False, slip_stiffness=None, punch_stations=(.3,.65),
        seating_increments=1, holder_increments=1, refine_shoulder=False):
    raw = deck.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "ed7d01e3739f8b0269b794c6a96cd02a3ffa5f4c059959c1fa29a683bbec4e64":
        raise ValueError("Expected the frozen full-stroke deck (see contact evidence).")
    table = raw.decode().split("*PLASTIC", 1)[1].split("*POTENTIAL", 1)[0]
    stress, strain = np.array([[float(v) for v in line.split(",")]
                               for line in table.strip().splitlines()]).T
    law = HillPointMaterial(young=206000., poisson=.3, ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
                            plastic_strain=strain, yield_stress=stress/1e6)
    stations = [0,20,23,25,26,28,31,33,55,79,81,83,86,175]
    if refine_shoulder:
        stations = sorted(stations + [(a+b)/2 for a,b in zip(stations,stations[1:])
                                      if 20 <= a and b <= 33])
    coords = np.array([(x,y,0.) for x in stations for y in (0.,5.)])
    cells = np.array([tri for i in range(0,len(coords)-2,2)
                      for tri in ((i,i+2,i+1),(i+1,i+2,i+3))])
    domain = mesh.from_arrays(cells=cells,coordinates=coords,
        coordinate_element=ufl.Mesh(element("Lagrange","triangle",1,shape=(3,))),comm=MPI.COMM_SELF)
    W = fem.functionspace(domain,mixed_element([element("P","triangle",2,shape=(3,)),
                                                element("CR","triangle",1,shape=(3,))]))
    q, v = fem.Function(W), ufl.TestFunction(W)
    shell = PlasticShellAssembly(q,law,thickness=.78,layers=5)
    facets = dm.locate_entities_boundary(domain,1,lambda x: np.isclose(x[0],0.))
    fixed = [W.sub(f).sub(c).collapse()[1] for f,c in ((0,1),(1,0),(1,2))]
    fixed += [fem.locate_dofs_topological(W.sub(f).sub(c),1,facets) for f,c in ((0,0),(1,1))]
    constrained = np.unique(np.concatenate([np.ravel(d) for d in fixed])).astype(np.int32)
    bc = fem.dirichletbc(fem.Function(W),constrained)
    h, punch = (fem.Constant(domain,0.) for _ in range(2))
    mid = ufl.variable(ufl.SpatialCoordinate(domain)+ufl.split(q)[0])
    x,z = mid[0],mid[2]
    gaps = (rounded_corner_gap_form(31-x,z+5.39,5.),
            rounded_corner_gap_form(x-20,6-punch-z,5.),
            rounded_corner_gap_form(x-81,5.39-h-z,5.,first_axis_backstop=50.))
    dx = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":4})
    normals = [ufl.diff(g,mid) for g in gaps]
    pressures = [exponential_pressure(g,clearance=.39,pressure_at_touch=5.) for g in gaps]
    forces = [p*n for p,n in zip(pressures,normals)]
    # Primitive of the exponential pressure with respect to indentation.
    normal_store = 0.
    for g in gaps:
        a = ufl.max_value(1-g/.39,0.)
        normal_store += .39*5./np.expm1(1.)*((a-1)*ufl.exp(a)+1-a*a/2)
    normal_store = fem.form(normal_store*dx)
    auxiliary = fem.form(shell.auxiliary_energy)
    slip_store, slip_loss = [], []
    previous, previous_h, previous_p = q.copy(),fem.Constant(domain,0.),fem.Constant(domain,0.)
    memories = []
    if slip_stiffness is not None:
        from agentfem.constitutive.quadrature import QuadratureField
        if not np.isfinite(slip_stiffness) or slip_stiffness <= 0.:
            raise ValueError("Expected positive tangential stiffness in MPa/mm.")
        du = ufl.split(q)[0]-ufl.split(previous)[0]
        for i,(n,p,down) in enumerate(zip(normals,pressures,(0.,punch-previous_p,h-previous_h))):
            t = ufl.as_vector((n[2],0.,-n[0]))
            history = QuadratureField.create(domain,name=f"shear_{i}",degree=4)
            trial = history.function + slip_stiffness*ufl.dot(t,du+ufl.as_vector((0.,0.,down)))
            limit = .144*p
            shear = ufl.max_value(-limit,ufl.min_value(trial,limit))
            forces[i] = forces[i]-shear*t
            slip_store.append(fem.form(.5*shear**2/slip_stiffness*dx))
            slip_loss.append(fem.form(shear*(trial-shear)/slip_stiffness*dx))
            memories.append((history,fem.Expression(shear,history.points)))

    def accept_tools():
        # No updates inside the Newton iteration or the holder-force search.
        indices = np.arange(len(cells),dtype=np.int32)  # serial diagnostic
        values = [expr.eval(domain,indices).ravel() for _,expr in memories]
        for (history,_),vnew in zip(memories,values):
            history.assign(vnew)
        previous.x.array[:] = q.x.array
        previous_h.value, previous_p.value = float(h.value),float(punch.value)
    work = sum(ufl.dot(f,ufl.split(v)[0])*dx for f in forces)
    forms = [[fem.form(expr*dx) for expr in (f[0],f[2],z*f[0]-x*f[2])] for f in forces]
    residual = fem.form(shell.residual-work)
    # Rigid virtual motions, evaluated only on restrained DOFs: independent
    # support wrench from the unmodified equilibrium residual. Plane bending
    # only (all axial rotations are about y).
    ux,uz,ry = [np.ravel(W.sub(f).sub(c).collapse()[1]) for f,c in ((0,0),(0,2),(1,1))]
    xref = W.sub(0).sub(2).collapse()[0].tabulate_dof_coordinates()[:,0]
    import basix
    points,_ = basix.make_quadrature(domain.basix_cell(),4)
    die_locations = fem.Expression(ufl.as_vector((x,z,pressures[0])),points)
    cell_ids = np.arange(len(cells),dtype=np.int32)
    flat_ids = set()
    last_load = np.zeros(3)
    last_down = np.zeros(3)
    tool_work = np.zeros(3)
    friction_loss = 0.
    section_weights = shell.section.reference_field.owned_physical_weights().ravel()
    layer_weights = .39*np.polynomial.legendre.leggauss(5)[1]
    sy = stress/1e6
    plastic_integral = np.r_[0.,np.cumsum(.5*(sy[1:]+sy[:-1])*np.diff(strain))]

    def material_work():
        F = shell.section.transaction.committed["F"].values
        total = 0.
        for j,(layer,w) in enumerate(zip(shell.section.layers,layer_weights)):
            state = layer.committed_state_vectors()
            fp,eq = state[:,:9].reshape(-1,3,3),state[:,9]
            e = np.log(np.linalg.svd(F[:,j] @ np.linalg.inv(fp),compute_uv=False))
            elastic = (law.young/(2*(1+law.poisson))*np.sum((e-e.mean(axis=1)[:,None])**2,axis=1)
                       + law.young/(6*(1-2*law.poisson))*e.sum(axis=1)**2)
            k = np.maximum(np.searchsorted(strain,eq,side="right")-1,0)
            plastic = plastic_integral[k]+.5*(sy[k]+np.interp(eq,strain,sy))*(eq-strain[k])
            total += w*np.dot(section_weights,elastic+plastic)
        return total

    def record(name):
        nonlocal friction_loss
        rows = np.array([[fem.assemble_scalar(f) for f in row] for row in forms])
        reactions = np.zeros_like(q.x.array)
        reactions[constrained] = fem.assemble_vector(residual).array[constrained]
        support = np.array([sum(reactions[ux]),sum(reactions[uz]),
                            reactions[ux]@q.x.array[uz]-reactions[uz]@(xref+q.x.array[ux])+sum(reactions[ry])])
        imbalance = rows.sum(axis=0)+support
        locations = die_locations.eval(domain,cell_ids).reshape(-1,3)
        xx,zz,pr = locations.T
        active = pr > 1e-8
        arc = set(np.flatnonzero(active & (xx < 31.) & (zz > -5.39)))
        down = np.array([0.,float(punch.value),float(h.value)])
        tool_work[:] -= .5*(last_load+rows[:,1])*(down-last_down)
        friction_loss += sum(fem.assemble_scalar(form) for form in slip_loss)
        internal = (material_work()+fem.assemble_scalar(auxiliary)+fem.assemble_scalar(normal_store)
                    +sum(fem.assemble_scalar(form) for form in slip_store)+friction_loss)
        last_load[:], last_down[:] = rows[:,1],down
        print(name, "holder travel",float(h.value),"die/punch/holder [Fx,Fz,My]",rows.tolist(),
              "support + tools [N,N,N mm]",imbalance.tolist(),
              "tool work [N mm]",tool_work.tolist(),"stored + dissipated [N mm]",internal,
              "loaded flat-to-arc points",len(flat_ids & arc),flush=True)
        np.testing.assert_allclose(imbalance[:2],0.,atol=1e-5,err_msg="Tool/support force imbalance (N)")
        np.testing.assert_allclose(imbalance[2],0.,atol=1e-3,err_msg="Tool/support moment imbalance (N mm)")
        flat_ids.clear()
        flat_ids.update(np.flatnonzero(active & (xx >= 31.)))
        return rows

    assert np.max(np.abs(record("unloaded"))) < 1e-8
    if min(seating_increments,holder_increments) < 1:
        raise ValueError("Expected positive seating and holder increment counts.")
    # Free vertical rigid mode at exact first touch: seed both contact
    # interfaces inside their active branch, without pinning the blank.
    q.x.array[W.sub(0).sub(2).collapse()[1]] = -.007/seating_increments
    opts = dict(snes_atol=1e-7,snes_rtol=1e-10,snes_max_it=25,ksp_type="preonly",
                pc_type="lu",pc_factor_mat_solver_type="mumps")
    for step in range(1,seating_increments+1):
        h.value = .014*step/seating_increments
        shell.solve_increment(work,[bc],time=step/seating_increments,dt=1./seating_increments,options=opts)
        rows = record("displacement seating")
        assert abs(sum(rows[:,1])) < 1e-5 and rows[2,1] < 0.
        accept_tools()
    if seat_only:
        return
    if not np.isfinite(punch_stations).all() or np.any(np.diff((0.,*punch_stations))<=0.):
        raise ValueError("Expected increasing positive punch stations in mm.")
    ramp = [(0.,target) for target in np.linspace(-rows[2,1],175.,holder_increments+1)[1:]]
    for i,(travel,target) in enumerate(ramp+[(s,175.) for s in punch_stations],2):
        punch.value = travel
        # After clamping, follow the loaded equilibrium branch. Probing the
        # original near-unloaded position at each stroke changes the contact
        # set drastically even when the actual holder travels only microns.
        center = float(h.value)
        bracket = (center-.01,center+.01) if travel > 0 else (.014,.39)
        shell.solve_force_controlled_increment(work,[bc],travel=h,reaction=fem.form(-forces[2][2]*dx),
            target=target,bracket=bracket,force_atol=1e-5,time=float(i),dt=1.,options=opts)
        rows = record(f"punch {travel:g} mm")
        assert abs(rows[2,1]+target) < 1e-5 and abs(sum(rows[:,1])) < 1e-5
        accept_tools()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck",type=Path)
    parser.add_argument("--seat-only",action="store_true",help="Stop after the 0.014 mm seating check.")
    parser.add_argument("--slip-stiffness",type=float,help="Enable Coulomb friction with this elastic slip stiffness (MPa/mm).")
    parser.add_argument("--punch-stations",type=float,nargs="+",default=[.3,.65],metavar="MM")
    parser.add_argument("--seating-increments",type=int,default=1)
    parser.add_argument("--holder-increments",type=int,default=1)
    parser.add_argument("--refine-shoulder",action="store_true",help="Bisect strip intervals between x=20 and 33 mm for a mesh check.")
    args = parser.parse_args()
    run(args.deck,seat_only=args.seat_only,slip_stiffness=args.slip_stiffness,
        punch_stations=args.punch_stations,seating_increments=args.seating_increments,
        holder_increments=args.holder_increments,refine_shoulder=args.refine_shoulder)
