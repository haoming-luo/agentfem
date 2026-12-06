"""Coarse three-tool normal-contact diagnostic; not a frictional forming run.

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


def run(deck, *, seat_only=False):
    raw = deck.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "ed7d01e3739f8b0269b794c6a96cd02a3ffa5f4c059959c1fa29a683bbec4e64":
        raise ValueError("Expected the frozen full-stroke deck (see contact evidence).")
    table = raw.decode().split("*PLASTIC", 1)[1].split("*POTENTIAL", 1)[0]
    stress, strain = np.array([[float(v) for v in line.split(",")]
                               for line in table.strip().splitlines()]).T
    law = HillPointMaterial(young=206000., poisson=.3, ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
                            plastic_strain=strain, yield_stress=stress/1e6)
    stations = [0,20,23,25,26,28,31,33,55,79,81,83,86,175]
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
    bc = fem.dirichletbc(fem.Function(W),np.unique(np.concatenate([np.ravel(d) for d in fixed])).astype(np.int32))
    h, punch = (fem.Constant(domain,0.) for _ in range(2))
    mid = ufl.variable(ufl.SpatialCoordinate(domain)+ufl.split(q)[0])
    x,z = mid[0],mid[2]
    gaps = (rounded_corner_gap_form(31-x,z+5.39,5.),
            rounded_corner_gap_form(x-20,6-punch-z,5.),
            rounded_corner_gap_form(x-81,5.39-h-z,5.,first_axis_backstop=50.))
    dx = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":4})
    forces = [exponential_pressure(g,clearance=.39,pressure_at_touch=5.)*ufl.diff(g,mid) for g in gaps]
    work = sum(ufl.dot(f,ufl.split(v)[0])*dx for f in forces)
    forms = [[fem.form(expr*dx) for expr in (f[0],f[2],z*f[0]-x*f[2])] for f in forces]

    def record(name):
        rows = np.array([[fem.assemble_scalar(f) for f in row] for row in forms])
        print(name, "holder travel",float(h.value),"die/punch/holder [Fx,Fz,My]",rows.tolist(),flush=True)
        return rows

    assert np.max(np.abs(record("unloaded"))) < 1e-8
    h.value = .014
    # Free vertical rigid mode at exact first touch: seed both contact
    # interfaces inside their active branch, without pinning the blank.
    q.x.array[W.sub(0).sub(2).collapse()[1]] = -.007
    opts = dict(snes_atol=1e-7,snes_rtol=1e-10,snes_max_it=25,ksp_type="preonly",
                pc_type="lu",pc_factor_mat_solver_type="mumps")
    shell.solve_increment(work,[bc],time=1.,dt=1.,options=opts)
    rows = record("displacement seating")
    assert abs(sum(rows[:,1])) < 1e-5 and rows[2,1] < 0.
    if seat_only:
        return
    for i,travel in enumerate((0.,.3,.65),2):
        punch.value = travel
        shell.solve_force_controlled_increment(work,[bc],travel=h,reaction=fem.form(-forces[2][2]*dx),
            target=175.,bracket=(.014,.39),force_atol=1e-5,time=float(i),dt=1.,options=opts)
        rows = record(f"punch {travel:g} mm")
        assert abs(rows[2,1]+175.) < 1e-5 and abs(sum(rows[:,1])) < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck",type=Path)
    parser.add_argument("--seat-only",action="store_true",help="Stop after the 0.014 mm seating check.")
    args = parser.parse_args()
    run(args.deck,seat_only=args.seat_only)
