"""Experimental unit strip in end bending: run, interrupt at peak, or resume.

python plastic_shell_strip.py --output full
python plastic_shell_strip.py --output peak --stop-at-peak
python plastic_shell_strip.py --output unloaded --resume peak/peak.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import ufl
from basix.ufl import element
from agentfem import amplitudes, models, operators, steps, studies
from agentfem.mesh import face
from dolfinx import fem
from mpi4py import MPI

from agentfem.mesh import from_arrays
from agentfem.io import ResultWriter
from agentfem.checkpointing import atomic_write_text
from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic


def run(output, *, resume=None, stop_at_peak=False, material=None, clamp_x=0.):
    if clamp_x not in (0., 1.):
        raise ValueError('Clamp either end of the unit strip (0 or 1).')
    if resume and stop_at_peak:
        raise ValueError("Choose either unloading from a checkpoint or stopping at peak.")
    comm = MPI.COMM_WORLD
    n = 3
    vertices = [(i/n, j/n, 0.) for i in range(n+1) for j in range(n+1)]
    cells = []
    for i in range(n):
        for j in range(n):
            p = i*(n+1)+j
            cells.extend(((p,p+n+1,p+1),(p+1,p+n+1,p+n+2)))
    cells, vertices = np.asarray(cells, dtype=np.int64), np.asarray(vertices)
    if comm.rank:
        cells, vertices = cells[:0], vertices[:0]
    domain = from_arrays(cells=cells, coordinates=vertices, comm=comm,
        coordinate_element=ufl.Mesh(element("Lagrange","triangle",1,shape=(3,))))
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(FiniteStrainJ2Logarithmic(young=1000., poisson=0., yield_stress=15.,
                                            hardening_modulus=200.) if material is None else material)
    shell = operators.plastic_shell(model, thickness=.1, layers=5)
    q = shell.state
    W = q.function_space
    support = face(domain, axis="x", value=clamp_x, name="clamped end")
    loaded = face(domain, axis="x", value=1.-clamp_x, name="loaded end")
    displacement, rotation = q.sub(0), q.sub(1)
    everywhere = lambda x: np.ones(x.shape[1], dtype=bool)
    supports = (
        model.fix(displacement, on=support),
        model.fix(rotation, on=support),
        model.fix(displacement, on=everywhere, component="y"),
        model.fix(rotation, on=everywhere, components=("x", "z")),
    )
    bcs = [bc for support_set in supports for bc in support_set.bcs]
    moment = fem.Constant(domain,0.)
    work = -moment*ufl.split(ufl.TestFunction(W))[1][1]*loaded.measure
    peak_moment = 1.25*15*.1**2/6
    identity = "unit-strip-end-moment-v1" if clamp_x == 0. else "unit-strip-end-moment-v1:right-clamp"
    if resume:
        shell.load(resume,path_identity=identity)
        if shell.accepted_time != 10.:
            raise ValueError("Expected the peak checkpoint at time 10.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(comm.allgather(any(output.iterdir()))):
        raise FileExistsError("Choose an empty output directory.")
    U = fem.Function(fem.functionspace(domain,("Lagrange",1,(3,))),name="U")
    UR = fem.Function(fem.functionspace(domain,("DG",0,(3,))),name="UR_CELL")
    times = []
    def write(writer):
        U.interpolate(q.sub(0))
        UR.interpolate(q.sub(1))
        layers = [shell.section.accepted_section_field("equivalent_plastic_strain",point=i)
                  for i in range(1,6)]
        writer.write(shell.accepted_time,U,UR,*(field for field,_ in layers))
        times.append(shell.accepted_time)
        return {field.name:meta for field,meta in layers}
    with ResultWriter(output/"results.xdmf",domain) as writer:
        metadata = write(writer)
        options = {"snes_linesearch_type":"bt","snes_atol":1e-10,"snes_rtol":1e-10,
                   "snes_max_it":60,"ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"}
        def publish_frame(assembly, fraction):
            write(writer)
        if not resume:
            shell.solve_load_path(work,bcs,coefficient=moment,amplitude=amplitudes.ramp(0.,peak_moment),
                incrementation=steps.fixed(10),duration=10.,options=options,accepted=publish_frame)
            shell.save(output/"peak.json",path_identity=identity)
        if not stop_at_peak:
            moment.value = peak_moment
            shell.solve_load_path(work,bcs,coefficient=moment,amplitude=amplitudes.ramp(peak_moment,0.),
                incrementation=steps.fixed(4),duration=4.,options=options,accepted=publish_frame)
    if comm.rank == 0:
        atomic_write_text(output/"section-points.json",json.dumps({"times":times,"fields":metadata},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume",type=Path)
    group.add_argument("--stop-at-peak",action="store_true")
    run(**vars(parser.parse_args()))
