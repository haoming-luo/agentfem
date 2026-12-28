# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Flat membrane limit, ply work, slit geometry, and pressure orientation."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import constitutive, fields, fracture, materials, mesh, operators, results


def _stack(E, nu, t, count=1, points=3):
    material = constitutive.orthotropic_plane_stress_2d(
        ex=E, ey=E, nuxy=nu, gxy=E/(2*(1+nu)), density=1.)
    return materials.laminate([materials.ply(material,t/count,name=str(i),integration_points=points)
                               for i in range(count)])


@pytest.mark.parametrize("n,thickness,plies", [(24,.13,1),(48,.021,5)])
def test_membrane_williams_limit_and_bending_refusal(n,thickness,plies):
    E, nu, K = 70000., .25, 23.
    tip = fracture.crack_set(fracture.segment("a",start=(-1.,0.),end=(0.,0.))).tip("a:end")
    mat = fracture.linear_elastic_fracture_material(
        young_modulus=E, poisson_ratio=nu, assumption="plane_stress")
    exact = fracture.WilliamsField2D(tip,mat,k_i=K)
    domain = mesh.rectangular_surface((-1.,0.,0.),(1.,1.,0.),(2*n,n),comm=MPI.COMM_SELF)
    shell = fields.shell(domain,interpolation="DKT")

    def upper(x):
        v = np.zeros_like(x)
        mask = np.linalg.norm(x[:2],axis=0) > 1.e-10
        v[:2,mask] = exact.displacement(x[:2,mask].T,side="upper").T
        return v

    shell.displacement.interpolate(upper)
    opts = dict(section=_stack(E,nu,thickness,plies),tip=tip,layers=(n//2,2*n//3),
                symmetry_factor=2.)
    J, strain = fracture.dolfinx_membrane_j_integrals(shell,**opts)
    assert strain.ufl_shape == (3,)
    np.testing.assert_allclose(list(J.values()),K**2/E,rtol=.025)
    shell.rotation.interpolate(lambda x: np.stack((x[1],0*x[1],0*x[1])))
    with pytest.raises(ValueError,match="transverse motion"):
        fracture.dolfinx_membrane_j_integrals(shell,**opts)


@pytest.mark.parametrize("plies,points", [(1,2),(3,3),(9,4)])
def test_section_bending_work_uses_thickness_weights(plies,points):
    E, nu, t, e, k = 140., .24, .4, .01, .05
    sec = _stack(E,nu,t,plies,points).evaluate([e,0.,0.],[k,0.,0.])
    values, avg = fracture.laminate_energy_profile(sec)
    assert np.ptp(values)>0.
    assert avg == pytest.approx(.5*E/(1-nu**2)*(e**2+k**2*t**2/12))


@pytest.mark.parametrize("degree", [1,2])
def test_sector_area_and_displacement_ray(degree):
    args = dict(core_width=.25,sectors=8,radii=[.6,1.,1.5],heights=[0.,1.,3.],
                geometry_degree=degree,comm=MPI.COMM_SELF)
    d = mesh.quarter_cylinder_grid(**args)
    volume = results.integral(ufl.as_ufl(1.),measure=ufl.dx(domain=d,degree=6))
    assert volume == pytest.approx(np.pi*1.5**2*3./4,rel=.007 if degree==1 else 5.e-6)
    u = fields.displacement(d,degree=degree)
    u.value.interpolate(lambda x: np.stack((0*x[0],0*x[0],.5*(1.5-x[0]))))
    kwargs = dict(tip=(1.5,0.,0.),advance=(1.,0.,0.),normal=(0.,0.,1.),count=2)
    r,gap = fracture.dolfinx_opening_samples(u.value,**kwargs)
    np.testing.assert_allclose(r, [.5,.9] if degree==1 else [.25,.5])
    np.testing.assert_allclose(gap,r)
    with pytest.raises(ValueError,match="orthonormal"):
        fracture.dolfinx_opening_samples(u.value,**{**kwargs,"normal":(1.,0.,0.)})
    with pytest.raises(ValueError,match="even sectors"):
        mesh.quarter_cylinder_grid(**{**args,"sectors":5})


def test_split_faces_keep_two_lips_but_shared_tips():
    args = dict(x_bounds=(-1.,1.),y_stations=[-2.,-1.,0.,1.,2.],
                start=(-.5,-1.),end=(.5,1.),fractions=[0.,.25,1.],comm=MPI.COMM_SELF)
    d = mesh.split_rectangle(**args)
    assert d.topology.index_map(0).size_local==26
    length = results.integral(ufl.as_ufl(1.),measure=ufl.ds(domain=d))
    assert length==pytest.approx(12+2*np.sqrt(5))
    with pytest.raises(ValueError,match="tips"):
        mesh.split_rectangle(**{**args,"end":(.5,.6)})


@pytest.mark.parametrize("reverse", [True,False])
def test_pressure_only_loaded_cells_and_signed_force(reverse):
    cells = np.array([[0,1],[1,2]])
    d = mesh.from_arrays(cells=cells[:,::-1] if reverse else cells,
                         coordinates=np.array([[2.,-1.],[2.,0.],[2.,3.]]),
                         cell_type="interval",comm=MPI.COMM_SELF)
    u = fields.vector_unknown(d,dim=3,name="section")
    on = mesh.cells(d,name="positive_z",where=lambda x:x[1]>=0.)
    load = operators.line_shell_load(u.test,pressure=4.,outward_from=(0.,1.),
                                     on=on,axisymmetric=True)
    v = load.assemble_vector()
    try:
        f = (v if isinstance(v,np.ndarray) else v.array).reshape(-1,3)
        np.testing.assert_allclose(f.sum(axis=0),[4*2*np.pi*2*3,0.,0.],atol=1.e-12)
        assert f[u.space.tabulate_dof_coordinates()[:,1].argmin(),0]==0.
    finally:
        if hasattr(v,"destroy"):
            v.destroy()
    with pytest.raises(ValueError,match="ambiguous"):
        operators.line_shell_load(u.test,pressure=1.,outward_from=(2.,1.))
    with pytest.raises(ValueError,match="either"):
        operators.line_shell_load(u.test,pressure=1.,traction=[1.,0.])


@pytest.mark.parametrize("diagonal, alternation", [("alternate_i",0),("alternate_j",1)])
def test_alternate_triangle_diagonal_uses_named_physical_axis(diagonal,alternation):
    d = mesh.mapped_grid(axes=(np.arange(4),np.arange(3)),cell_type="triangle",
                         diagonal=diagonal,comm=MPI.COMM_SELF)
    tri = d.geometry.x[d.geometry.dofmaps[0],:2]
    for xy in tri:
        corner = xy.min(axis=0)
        upward = np.any(np.all(xy==corner,axis=1)) and np.any(np.all(xy==corner+1,axis=1))
        assert upward == (corner[alternation]%2==0)
