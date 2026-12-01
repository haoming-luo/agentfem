# SPDX-License-Identifier: Apache-2.0
"""Solved nonuniform temperature and thermal stress with analytical evidence."""
from agentfem import benchmarks, project


def main():
    run = project.current_run()
    assessment, result = benchmarks.thermal_cylinder_benchmark(output=run.artifact('results.xdmf'))
    if not assessment.acceptable:
        raise RuntimeError(f'Thermal-cylinder analytical check failed: {assessment.as_dict()}')
    run.publish(result)
    return result


if __name__ == '__main__':
    main()
