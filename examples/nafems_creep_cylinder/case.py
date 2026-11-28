# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""NAFEMS R0027 Test 7 assessment using the existing public benchmark."""
from agentfem import benchmarks, project, results


def main():
    assessment = benchmarks.creep_thick_cylinder_benchmark(
        radial_cells=8, axial_cells=1, increments=300,
        displacement_degree=6, quadrature_degree=None,
        formulation="axisymmetric", progress=False)
    if not assessment.acceptable:
        raise RuntimeError(f"Cylinder reference failed: {assessment.as_dict()}")
    result = results.SimulationResult("nafems_r0027_test7")
    metadata = assessment.as_dict()
    histories = metadata.pop("histories")
    result.metadata["benchmark"] = metadata
    result.metadata["units"] = {"length": "mm", "stress": "MPa", "time": "h"}
    for name in ("elastic_strain_energy", "creep_dissipation"):
        result.add_history(name, histories["time_hour"], histories[f"{name}_N_mm"],
                           unit="N mm", abscissa_unit="h")
    project.current_run().publish(result)
    return result


if __name__ == "__main__":
    main()
