# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce serial thermal comparisons from an installed wheel, writing JSON to stdout."""

import json
import numpy as np
from mpi4py import MPI
import agentfem
import dolfinx
from agentfem import benchmarks
from cases import t3, t4
from reference import rod, rect, bar


def temporal():
    runs = []
    for n in (5, 10):
        raw = t3(n, 1, 1.0, 0.07854)
        np.testing.assert_allclose(raw["C"], bar(n), rtol=0, atol=1.0e-8)
        runs.append(
            dict(
                nx=n,
                degree=1,
                consistent_C=raw["final_C"],
                lumped_check_C=bar(n, lump=True)[-1],
            )
        )
    for n, period in ((10, 80), (20, 80), (40, 80), (40, 60), (40, 120)):
        w = 2 * np.pi / period
        times = np.arange(1, 33)
        exact = rod(times, omega=w)
        np.testing.assert_allclose(
            exact, rod(times, omega=w, modes=256), atol=1e-10, rtol=0
        )
        series = []
        for k in (1, 2, 4, 8):
            result = t3(n, 2, 1 / k, w)
            np.testing.assert_array_equal(result["times"][k::k], times)
            series.append(np.asarray(result["C"])[k::k])
        # Fixed-step backward Euler, smooth response. Cancel dt and dt^2
        # only at the common physical stations, never edit the model state.
        a, b, c, fine = series
        estimate = (8 * c - 6 * b + a) / 3

        def errors(v, exact=exact):
            return dict(
                T32_C=v[-1],
                max_C=abs(v - exact).max(),
                rms_C=np.sqrt(np.mean((v - exact) ** 2)),
            )

        runs.append(
            dict(
                nx=n,
                degree=2,
                period_s=period,
                exact_C=exact[-1],
                direct_by_dt_s={
                    str(1 / k): errors(y) for k, y in zip((1, 2, 4, 8), series)
                },
                extrapolated=errors(estimate),
            )
        )
        if n == 40 and period == 80:
            assert abs(fine[-1] - 36.60) < 0.1 and max(abs(fine - exact)) < 0.2
        if n == 40:
            assert max(abs(estimate - exact)) < 0.003
    return runs


def convection():
    runs = []
    for h in (750.0, 375.0, 1500.0, 500.0, 1000.0):
        exact = np.array(
            [rect(x, y, h=h) for x, y in ((0.6, 0.2), (0.3, 0.5), (0, 0.8), (0.6, 0.5))]
        )
        assert abs(rect(h=h, modes=192) - exact[0]) < 1e-10
        for factor in (1, 2, 4):
            for degree, grading in [(2, False), (3, False), (2, True), (2, "x")]:
                row = t4(factor * 3 / degree, degree, h, graded=grading)
                error = np.abs(np.array([row["C"], *row["extra_C"]]) - exact)
                runs.append(
                    dict(**row, h=h, grading=grading, abs_error_C=error.tolist())
                )
                if h == 750 and factor == 1 and degree == 2 and not grading:
                    assert round(row["C"], 3) == 18.265
        if h == 750:
            for factor in (1, 2, 4, 8):
                for degree in (1, 2):
                    row = t4(factor, degree, h)
                    error = np.abs(np.array([row["C"], *row["extra_C"]]) - exact)
                    runs.append(
                        dict(**row, h=h, grading=False, abs_error_C=error.tolist())
                    )
                    if factor == 8 and degree == 2:
                        assert error[0] < 0.01
    return runs


def cylinder():
    runs = []
    for n, p in ((16, 2), (8, 3), (12, 3)):
        report, simulation = benchmarks.thermal_cylinder_benchmark(
            radial_cells=n,
            angular_cells=4 * n,
            field_degree=p,
            metric_degree=10,
            comm=MPI.COMM_SELF,
        )
        assert report.acceptable
        if p == 3:
            assert max(report.quantities.values()) < 0.001
        ndof = simulation.fields[
            "TEMP"
        ].field.function_space.dofmap.index_map.size_global
        runs.append(
            dict(
                radial=n,
                degree=p,
                temperature_dofs=ndof,
                displacement_dofs=3 * ndof,
                **report.quantities,
            )
        )
    return runs


if __name__ == "__main__":
    if MPI.COMM_WORLD.size != 1:
        raise SystemExit("Use one rank to reproduce the serial evidence.")
    print(
        json.dumps(
            dict(
                agentfem=agentfem.__version__,
                dolfinx=dolfinx.__version__,
                t3=temporal(),
                t4=convection(),
                cylinder=cylinder(),
            ),
            allow_nan=False,
            indent=2,
        )
    )
