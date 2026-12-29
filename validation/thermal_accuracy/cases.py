# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""NAFEMS thermal checks with the installed AgentFEM public workflow."""

from math import pi
import numpy as np
from mpi4py import MPI
from agentfem import amplitudes, constitutive, fields, mesh, models, results, studies


def plate(width, height, nx, ny, k, degree, *, transient=False, graded=False):
    if graded:
        axes = (np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, ny + 1))

        def grade(X):
            return np.array(
                (
                    width * (1 - (1 - X[0]) ** 2),
                    height * (X[1] if graded == "x" else X[1] ** 2),
                )
            )

        domain = mesh.mapped_grid(
            axes=axes,
            mapping=grade,
            cell_type="quadrilateral",
            geometry_degree=1,
            comm=MPI.COMM_SELF,
        )
    else:
        domain = mesh.rectangle(
            (0.0, 0.0),
            (width, height),
            (nx, ny),
            cell_type="quadrilateral",
            comm=MPI.COMM_SELF,
        )
    study = (
        studies.transient_heat_transfer if transient else studies.steady_heat_transfer
    )
    m = models.create(study=study(dimension=2), mesh=domain)
    T = m.field(fields.temperature(domain, degree=degree, value=273.15))
    m.material(
        constitutive.thermoelastic(
            young=1.0e9,
            poisson=0.3,
            thermal_expansion=0.0,
            density=7200.0,
            specific_heat=440.5,
            conductivity=k,
            reference_temperature=273.15,
        )
    )
    return domain, m, T


def t3(nx, degree, dt, omega):
    g, m, T = plate(0.1, 0.01, nx, 1, 35.0, degree, transient=True)
    m.prescribed_temperature(T, 273.15, on=mesh.face(g, axis="x", value=0.0, tag=1))
    hot = amplitudes.sine(amplitude=100.0, frequency=omega / (2 * pi), offset=273.15)
    m.prescribed_temperature(T, hot, on=mesh.face(g, axis="x", value=0.1, tag=2))
    s = m.step(target=T, dt=dt, steps=round(32 / dt), progress=False)
    res = s.solve_result(
        history=(
            results.probe_history("B", at=(0.1, 0.005), unit="K"),
            results.probe_history("probe", at=(0.08, 0.005), unit="K"),
        )
    )
    h = res.histories["probe"]
    b = res.histories["B"]
    assert res.status == "completed" and np.isclose(h.abscissa[-1], 32)
    np.testing.assert_allclose(
        b.values - 273.15, 100 * np.sin(omega * b.abscissa), rtol=0, atol=1e-8
    )
    return dict(
        nx=nx,
        degree=degree,
        dt=dt,
        omega=omega,
        ndof=len(T.value.x.array),
        times=h.abscissa.tolist(),
        C=(h.values - 273.15).tolist(),
        final_C=h.latest - 273.15,
    )


def t4(n, p, h=750.0, *, graded=False):
    g, m, T = plate(0.6, 1.0, int(6 * n), int(10 * n), 52.0, p, graded=graded)
    m.prescribed_temperature(T, 373.15, on=mesh.face(g, axis="y", value=0.0, tag=1))
    for axis, v, tag in [("x", 0.6, 2), ("y", 1.0, 3)]:
        m.convection(
            on=mesh.face(g, axis=axis, value=v, tag=tag),
            coefficient=h,
            ambient_temperature=273.15,
        )
    res = m.step(target=T).solve_result()
    assert res.status == "completed"
    return dict(
        nx=int(6 * n),
        ny=int(10 * n),
        degree=p,
        ndof=len(T.value.x.array),
        C=float(results.probe(T.value, at=(0.6, 0.2))) - 273.15,
        extra_C=[
            float(results.probe(T.value, at=q)) - 273.15
            for q in ((0.3, 0.5), (0.0, 0.8), (0.6, 0.5))
        ],
    )
