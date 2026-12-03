"""Write or resume one curved plastic state and compare the next unload trial."""
import argparse
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from agentfem.operators._plastic_shell import PlasticShellAssembly
from test_linear_shell_foundation import roof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "read"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    domain, W, _, _ = roof(3, flat=True, distorted=True, comm=MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)
    chart = ufl.as_vector((x[0], x[1], .2*x[0]*x[1]))
    law = FiniteStrainJ2Logarithmic(young=2000., poisson=.3, yield_stress=10., hardening_modulus=100.)
    def new():
        return PlasticShellAssembly(fem.Function(W), law, thickness=.1,layers=3,reference_surface=chart)
    expected = new()
    expected.state.sub(0).interpolate(lambda s: np.array([.04*s[0]**2, .02*s[1], .01*s[0]*s[1]]))
    expected.state.sub(1).interpolate(lambda s: np.array([.02*s[1],.03*s[0],.01*s[1]]))
    expected.state.x.scatter_forward()
    expected.refresh(time=1.,dt=1.)
    expected.section.commit()
    expected.accepted_time = 1.
    local_peak = np.max(expected.section.layers[0].committed["equivalent_plastic_strain"].values, initial=0.)
    assert domain.comm.allreduce(local_peak,op=MPI.MAX) > .001
    if args.mode == "write":
        expected.save(args.path,path_identity="curved-strip-portability")
    else:
        resumed = new()
        resumed.load(args.path,path_identity="curved-strip-portability")
        assert resumed.accepted_time == expected.accepted_time
        np.testing.assert_allclose(resumed.state.x.array,expected.state.x.array,atol=1e-13)
        for run in (expected,resumed):
            run.state.x.array[:] *= .95
            run.state.x.scatter_forward()
            run.refresh(time=2.,dt=1.)
        for key in expected.section.transaction.trial:
            np.testing.assert_allclose(resumed.section.transaction.trial[key].values,
                expected.section.transaction.trial[key].values,rtol=1e-10,atol=1e-10)
    if domain.comm.rank == 0:
        print(f"Curved plastic shell {args.mode} passed on {domain.comm.size} rank(s)")


if __name__ == "__main__":
    main()
