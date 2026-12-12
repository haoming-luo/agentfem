"""An axial bar has opposite end forces and zero interior residual."""
from types import SimpleNamespace

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import _problem_fields
from agentfem.mechanics.creep import ImplicitCreepStep
from agentfem.mechanics.finite_strain_material import FiniteStrainMaterialStep
from agentfem.mechanics.plasticity import J2PlasticityStep
from agentfem.mechanics.small_strain_material import SmallStrainMaterialStep
from agentfem.mechanics.viscoelasticity import QuasistaticViscoelasticStep


def test_full_residual_preserves_sign_owners_and_ghosts():
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, 12)
    space = fem.functionspace(domain, ("Lagrange", 1))
    solution = fem.Function(space)
    form = 7.0 * ufl.TestFunction(space).dx(0) * ufl.dx
    x = space.tabulate_dof_coordinates()[:, 0]
    expected = np.where(np.isclose(x, 0), -7., np.where(np.isclose(x, 1), 7., 0.))
    step = SimpleNamespace(solution=solution, residual_form=fem.form(form))
    fields = [_problem_fields.reaction_field(form, solution, name="ends")]
    for cls in (ImplicitCreepStep, J2PlasticityStep, SmallStrainMaterialStep,
                QuasistaticViscoelasticStep):
        fields.append(cls.reaction_field(step, name="ends"))
    for field in fields:
        assert field.name == "ends"
        np.testing.assert_allclose(field.x.array, expected, atol=1.e-12, rtol=0)
    assert not np.any(solution.x.array)
    with pytest.raises(RuntimeError, match="accepted increment"):
        FiniteStrainMaterialStep.reaction_field(SimpleNamespace(_at_accepted=False))


def test_vector_released_on_failed_reduction(monkeypatch):
    import dolfinx.fem.petsc as petsc

    released = []

    def fail(**kwargs):
        raise RuntimeError("failed reduction")

    vector = SimpleNamespace(ghostUpdate=fail, destroy=lambda: released.append(True))
    monkeypatch.setattr(petsc, "assemble_vector", lambda form: vector)
    with pytest.raises(RuntimeError, match="failed reduction"):
        _problem_fields.compiled_reaction_field(None, None, name="RF")
    assert released == [True]
