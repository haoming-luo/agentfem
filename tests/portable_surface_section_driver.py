"""Write on four ranks and verify layer histories after repartitioning."""

import sys

import numpy as np
from mpi4py import MPI

from agentfem.constitutive._surface_quadrature import SurfaceSectionQuadrature
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from test_linear_shell_foundation import roof


def main():
    mode, path = sys.argv[1:]
    _, W, _, _ = roof(4, flat=True, distorted=True, comm=MPI.COMM_WORLD)
    law = FiniteStrainJ2Logarithmic(young=210000., poisson=.3,
                                  yield_stress=250., hardening_modulus=1000.)
    state = SurfaceSectionQuadrature(W.mesh, law, thickness=.2, layers=3)
    import ufl
    coordinates = state.layers[0].evaluate_expression(ufl.SpatialCoordinate(W.mesh), value_shape=(3,))
    count = state.reference_field.point_count
    F = np.broadcast_to(np.eye(3), (count, 3, 3, 3)).copy()
    z = .1*np.polynomial.legendre.leggauss(3)[0]
    F[:, :, 0, 0] += .01+.002*coordinates[:, 0, None]+.03*z
    F[:, :, 1, 1] += .004+.001*coordinates[:, 1, None]+.01*z
    state.update(F, time=.1, dt=.1)
    state.commit()
    if mode == "write":
        state.save(path)
    elif mode == "read":
        expected = state.snapshot()
        restored = SurfaceSectionQuadrature(W.mesh, law, thickness=.2, layers=3)
        restored.load(path)
        for name, values in expected.items():
            np.testing.assert_allclose(restored.snapshot()[name], values, rtol=1e-10, atol=1e-10)
        F[:, :, 0, 0] += .001
        state.update(F, time=.2, dt=.1)
        restored.update(F, time=.2, dt=.1)
        for name in state.transaction.trial:
            np.testing.assert_allclose(restored.transaction.trial[name].values,
                                      state.transaction.trial[name].values, rtol=1e-10, atol=1e-10)
    else:
        raise ValueError("Use write or read")
    if MPI.COMM_WORLD.rank == 0:
        print(f"surface section {mode}: passed with {MPI.COMM_WORLD.size} ranks")


if __name__ == "__main__":
    main()
