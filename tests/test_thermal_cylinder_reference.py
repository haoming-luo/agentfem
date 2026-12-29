# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from mpi4py import MPI

from agentfem.benchmarks.thermal_cylinder import thermal_cylinder_benchmark


def test_solved_thermal_cylinder_spatial_refinement(record_property):
    reports = [thermal_cylinder_benchmark(radial_cells=n, angular_cells=4*n, comm=MPI.COMM_SELF)[0]
               for n in (2, 4, 8, 16)]
    errors = np.array([list(report.quantities.values()) for report in reports])
    record_property('temperature_radial_hoop_errors_2_4_8_16', errors.tolist())
    assert np.all(np.diff(errors, axis=0) < 0.)
    assert reports[-1].acceptable
    independent, _ = thermal_cylinder_benchmark(radial_cells=16, angular_cells=64,
                                               metric_degree=8, comm=MPI.COMM_SELF)
    np.testing.assert_allclose(list(independent.quantities.values()), errors[-1], atol=1.e-4, rtol=0.)


@pytest.mark.parametrize('options', [{'radial_cells': 0}, {'angular_cells': True}, {'metric_degree': 2.5}])
def test_invalid_resolution_is_rejected(options):
    with pytest.raises(ValueError, match='integer'):
        thermal_cylinder_benchmark(**options)


def test_thermal_cylinder_standard_output_opens_with_all_fields(tmp_path):
    pytest.importorskip('pyvista')
    from agentfem import results

    path = tmp_path / 'results.xdmf'
    _, result = thermal_cylinder_benchmark(radial_cells=2, angular_cells=8,
                                          output=path, comm=MPI.COMM_SELF)
    grid = results.read_visualization_frame(path)
    assert grid.n_cells == 16
    assert {'S', 'MISES'} <= set(grid.cell_data)
    assert results.field_variable('TEMP').name in grid.point_data
    assert np.isfinite(grid.points).all()
    for values in (*grid.cell_data.values(), *grid.point_data.values()):
        assert np.isfinite(values).all()
    assert result.fields['TEMP'].unit == 'K'
    from agentfem import units
    assert result.quantities['quadratic_system_energy'].unit == units.si().energy
    assert result.quantities['force_balance_residual'].unit == units.si().force
    assert result.quantities['relative_force_balance_error'].unit == '1'
    assert result.metadata['field_output']['frame_count'] == 1
    assert 'fields_xdmf' in result.artifacts
    balance = result.metadata['static_equilibrium']
    assert balance['normalization_force'] > 1.e6
    assert balance['relative_error'] < 1.e-10


@pytest.mark.parametrize("degree", [True, 2.5, 1, 4])
def test_field_degree_contract(degree):
    with pytest.raises(ValueError, match="field_degree"):
        thermal_cylinder_benchmark(field_degree=degree)


def test_cubic_cylinder_at_fixed_geometry():
    coarse, result = thermal_cylinder_benchmark(
        radial_cells=4, angular_cells=16, field_degree=3, metric_degree=8, comm=MPI.COMM_SELF
    )
    assert coarse.extraction["field_degree"] == 3
    assert coarse.extraction["geometry_degree"] == 2
    assert coarse.quantities["radial_stress_relative_l2"] < .003
    assert coarse.quantities["hoop_stress_relative_l2"] < .0002
    assert result.metadata["thermal_cylinder_reference"]["acceptable"]
