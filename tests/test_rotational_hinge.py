"""Independent static controls for a restrained shaft and an end hinge."""
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import boundary_models, fields, mesh, models, operators, studies


def shaft(rigidity=12.):
    domain = mesh.from_arrays(coordinates=np.array([[0.,0.,0.],[2.,0.,0.]]),
                              cells=np.array([[0,1]]),cell_type="interval",comm=MPI.COMM_SELF)
    model = models.create(mesh=domain,study=studies.static_solid(dimension=3))
    q = model.field(fields.vector_unknown(domain,dim=6))
    left = mesh.face(domain,axis="x",value=0.)
    model.fix(q,on=left,components=(0,1,2,4,5))
    model.fix(q,on=mesh.face(domain,axis="x",value=2.,tag=2))
    K = operators.euler_bernoulli_beam_operator(q.trial,q.test,frame=np.eye(3),
                                                rigidities=(100.,rigidity,10.,10.))
    hinge = boundary_models.TabulatedRotationalHinge(
        on=left,component=3,rotations=(0.,.01,.04),moments=(0.,10.,20.))

    def apply(moment,**kwargs):
        F = operators.from_ufl(moment*q.test[3]*left.measure,name="couple")
        return hinge.equilibrium(model,target=q,K=K,F=F,**kwargs)
    return model,q,left,apply


@pytest.mark.parametrize("rigidity", [12.,240.])
@pytest.mark.parametrize("moment", [-16.,8.,10.,16.])
def test_redistribution_and_sign(moment,rigidity):
    model,q,_,apply = shaft(rigidity)
    station = apply(moment)
    assert len(model.steps) == 1
    station.step.solve()
    # T = 10 + (500 + GJ/L)*theta. Below first yield the hinge is locked.
    phi = np.sign(moment)*max(abs(moment)-10.,0.)/(500.+rigidity/2.)
    a,b = np.argsort(q.space.tabulate_dof_coordinates()[:,0])
    assert q.value.x.array.reshape(-1,6)[a,3] == pytest.approx(phi)
    assert station.branch == int(abs(moment)>10.)
    R = station.step.reaction_field().x.array.reshape(-1,6)
    assert R[a,3] == pytest.approx(station.moment)
    assert R[b,3] == pytest.approx(-rigidity/2.*phi)
    assert R[a,3]+R[b,3] == pytest.approx(-moment)


def test_rejected_unload_overshoot_and_conflict_keep_old_field():
    model,q,left,apply = shaft()
    station = apply(16.)
    station.step.solve()
    accepted = q.value.x.array.copy()
    for load,match in ((-16.,"Unloading"),(12.,"Unloading"),(30.,"outside")):
        with pytest.raises(ValueError,match=match):
            apply(load,previous_moment=station.moment)
        np.testing.assert_array_equal(q.value.x.array,accepted)
    model.fix(q,on=left,component=3)
    with pytest.raises(ValueError,match="already"):
        apply(17.)


@pytest.mark.parametrize("rotations", [(0.,1.),(.1,1.,4.),(0.,1.,1.),(0.,1.,1.5),(0.,1.,np.nan)])
def test_invalid_envelope(rotations):
    with pytest.raises(ValueError):
        boundary_models.TabulatedRotationalHinge(
            on=None,component=3,rotations=rotations,moments=(0.,10.,20.))
