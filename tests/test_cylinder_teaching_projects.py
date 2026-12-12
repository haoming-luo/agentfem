# SPDX-License-Identifier: Apache-2.0
"""A user edit must reach the actual solve, not just its description."""
import numpy as np
import pytest


def test_cylinder_wall_temperatures_change_fields(tmp_path):
    from agentfem import results
    from examples.thermal_cylinder.case import simulate
    grids = []
    for inner, outer in ((400., 300.), (375., 325.)):
        path = tmp_path/f"thermal-{inner}-{outer}.xdmf"
        result = simulate(path, inner_temperature=inner, outer_temperature=outer)
        assert result.metadata["thermal_cylinder_reference"]["acceptable"]
        grids.append(results.read_visualization_frame(path))
        values = grids[-1].point_data[results.field_variable("TEMP").name]
        np.testing.assert_allclose([values.min(), values.max()], [outer, inner], atol=1.e-6, rtol=0.)
    original, half = grids
    for name, ratio in (("MISES",.5),("SENER",.25)):
        ref, new = original.cell_data[name], half.cell_data[name]
        assert np.max(ref)>0.
        np.testing.assert_allclose(new,ratio*ref,atol=1.e-8*np.max(ref),rtol=1.e-6)


def test_uniform_stress_free_temperature_uses_absolute_errors():
    from mpi4py import MPI
    from examples.thermal_cylinder.case import simulate

    result = simulate(None, inner_temperature=325., outer_temperature=325.,
                      radial_cells=3, angular_cells=6, comm=MPI.COMM_SELF)
    report = result.metadata["thermal_cylinder_reference"]
    assert report["acceptable"]
    assert set(report["quantities"]) == {"temperature_rms_error_K", "stress_rms_Pa"}
    assert report["quantities"]["temperature_rms_error_K"] < 1.e-8
    assert report["quantities"]["stress_rms_Pa"] < 0.07


def test_cylinder_hold_changes_accepted_creep_and_energy(tmp_path):
    from agentfem import results
    from examples.nafems_creep_cylinder.case import simulate
    output = tmp_path / "results.xdmf"
    short, full = simulate(hold_hours=1.), simulate(output=output)
    grid = results.read_visualization_frame(output)
    assert grid.n_cells == 8 * 6**2
    assert {"S_CELL", "CE_CELL", "CEEQ_CELL"} <= set(grid.cell_data)
    assert full.metadata["field_output"]["frame_times"] == [1000.]
    assert full.metadata["benchmark"]["acceptable"]
    assert short.quantity("maximum_equivalent_creep_strain") < full.quantity("maximum_equivalent_creep_strain")
    for result, hours in ((short,1.),(full,1000.)):
        h = result.histories["creep_dissipation"]
        assert h.abscissa[-1]==pytest.approx(hours)
        assert h.values[-1]>0.
        assert result.quantities["analysis_time"].unit=="h"
        assert all(result.histories[n].unit=="N mm" and result.histories[n].abscissa_unit=="h"
                   for n in ("creep_dissipation","internal_energy","elastic_strain_energy","external_work"))
