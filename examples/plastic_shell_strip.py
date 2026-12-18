"""Experimental unit strip in end bending: run, interrupt at peak, or resume.

python plastic_shell_strip.py --output full
python plastic_shell_strip.py --output peak --stop-at-peak
python plastic_shell_strip.py --output unloaded --resume peak/peak.json
python plastic_shell_strip.py --output quad --quad
"""
import argparse
import json
from pathlib import Path

from agentfem import amplitudes, loads, models, operators, results, solvers, steps, studies
import numpy as np
from agentfem.mesh import everywhere, face, mapped_grid, rectangular_surface
from mpi4py import MPI

from agentfem.io import ResultWriter
from agentfem.checkpointing import atomic_write_text
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic


def run(output, *, resume=None, stop_at_peak=False, material=None, clamp_x=0., quad=False):
    if clamp_x not in (0., 1.):
        raise ValueError('Clamp either end of the unit strip (0 or 1).')
    if resume and stop_at_peak:
        raise ValueError("Choose either unloading from a checkpoint or stopping at peak.")
    comm = MPI.COMM_WORLD
    if quad:
        domain = mapped_grid(axes=(np.linspace(0., 1., 9), [0., 1.]),
                             mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))),
                             cell_type="quadrilateral", comm=comm)
    else:
        domain = rectangular_surface((0., 0., 0.), (1., 1., 0.), (3, 3), diagonal="10-01", comm=comm)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(FiniteStrainJ2Logarithmic(young=1000., poisson=0., yield_stress=15.,
                                            hardening_modulus=200.) if material is None else material)
    shell = operators.plastic_shell(model, thickness=.1, layers=5)
    support = face(domain, axis="x", value=clamp_x, name="clamped end")
    loaded = face(domain, axis="x", value=1.-clamp_x, name="loaded end")
    model.fix(shell.displacement, on=support)
    model.fix(shell.rotation, on=support)
    model.fix(shell.displacement, on=everywhere(), component="y")
    model.fix(shell.rotation, on=everywhere(), components=("x", "z"))
    peak_moment = 1.25*15*.1**2/6
    model.load(loads.shell_edge_moment((0., -peak_moment, 0.), on=loaded))
    identity = "unit-strip-end-moment-v1" if clamp_x == 0. else "unit-strip-end-moment-v1:right-clamp"
    if resume:
        shell.load(resume,path_identity=identity)
        if shell.accepted_time != 10.:
            raise ValueError("Expected the peak checkpoint at time 10.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(comm.allgather(any(output.iterdir()))):
        raise FileExistsError("Choose an empty output directory.")
    with ResultWriter(output/"results.xdmf",domain) as writer:
        frames = results.AcceptedFields(writer.write, section_fields={"equivalent_plastic_strain": range(1, 6)})
        frames(shell)
        options = solvers.NonlinearSolverOptions(rtol=1e-10, atol=1e-10, max_it=60,
                                                 factor_solver_type="mumps")
        if not resume:
            loading = model.step(kind="nonlinear_static", target=shell, name="Bend",
                amplitude=amplitudes.ramp(0.,1.), incrementation=steps.fixed(10),
                duration=10., solver_options=options)
            loading.solve(accepted=frames)
            shell.save(output/"peak.json",path_identity=identity)
        if not stop_at_peak:
            unloading = model.step(kind="nonlinear_static", target=shell, name="Unload",
                amplitude=amplitudes.ramp(1.,0.), incrementation=steps.fixed(4),
                duration=4., solver_options=options)
            unloading.solve(accepted=frames)
    if comm.rank == 0:
        atomic_write_text(output/"section-points.json",json.dumps({"times":frames.times,"fields":frames.processing},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--quad", action="store_true", help="Use an 8 × 1 four-node mesh.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume",type=Path)
    group.add_argument("--stop-at-peak",action="store_true")
    run(**vars(parser.parse_args()))
