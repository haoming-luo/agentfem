# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence presentation must not execute input or promote failed gates."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest


@pytest.fixture
def plotter():
    path = Path(__file__).resolve().parents[1] / "tools/plot_high_temperature_acceptance.py"
    spec = importlib.util.spec_from_file_location("acceptance_plot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", ["[[1e-3, 2e-4]]", "[(0.001, 0.0002)]",
                                  "[[np.float64(0.001), np.float64(2e-4)]]"])
def test_numeric_legacy_records_remain_readable(plotter, value):
    np.testing.assert_array_equal(plotter.recorded_array(value), [[.001, .0002]])


def test_recorded_array_does_not_execute_expressions(plotter):
    with pytest.raises((ValueError, SyntaxError)):
        plotter.recorded_array("__import__('os').getcwd()")


@pytest.mark.parametrize("problem", ["failure", "error", "coarse_final", "nonconverging", "nonfinite"])
def test_plot_requires_actual_acceptance(plotter, tmp_path, problem):
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    if problem in {"failure", "error"}:
        ET.SubElement(suite, problem)
    properties = {
        "temperature_creep_errors_64_128_256": "[[.004,.004],[.002,.002],[.001,.001]]",
        "stress_and_temperature_errors_64_128_256": "[[.03,.03],[.015,.015],[.007,.007]]",
        "temporal_errors_128_256_512_1024": "[.06,.03,.016,.008]",
        "combined_and_space_only_errors_8_16_32": "[[.01,.004],[.02,.001],[.03,.00025]]",
    }
    if problem == "coarse_final":
        properties["temporal_errors_128_256_512_1024"] = "[.06,.03,.02,.016]"
    elif problem == "nonconverging":
        properties["temporal_errors_128_256_512_1024"] = "[.002,.004,.006,.008]"
    elif problem == "nonfinite":
        properties["temporal_errors_128_256_512_1024"] = "[.06,.03,.016,1e999]"
    for name, value in properties.items():
        ET.SubElement(suite, "property", name=name, value=value)
    ET.ElementTree(root).write(tmp_path / "2026-11-30-creep-heat-installed-reviewed.xml")
    with pytest.raises(ValueError):
        plotter.plot_creep_heat(tmp_path, tmp_path / "figure.png")
    assert not (tmp_path / "figure.png").exists()
