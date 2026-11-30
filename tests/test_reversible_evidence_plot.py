# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Publication figures must preserve the recorded signs, errors and gates."""

from pathlib import Path
import runpy
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plot_evidence(tmp_path):
    pytest.importorskip("matplotlib")
    for name in ("reversible-arrhenius", "nonuniform-coupled-gate"):
        file = f"2026-11-30-{name}.xml"
        shutil.copyfile(ROOT / "evidence/creep" / file, tmp_path / file)
    reader = runpy.run_path(str(ROOT / "tools/plot_high_temperature_acceptance.py"))["reversible_evidence"]
    return reader, tmp_path


def test_reversible_plot_reads_measured_both_signs(plot_evidence):
    reader, folder = plot_evidence
    paths, errors = reader(folder)
    assert set(paths) == {"Tension", "Compression"}
    assert paths["Tension"].shape == paths["Compression"].shape == (3, 2)
    assert not np.array_equal(paths["Tension"], paths["Compression"])
    np.testing.assert_allclose(errors, [.001335026703350195, .002135228361344462, .003810081263030756])


@pytest.mark.parametrize("corruption", ["failure", "skipped", "unknown_sign", "missed_gate"])
def test_reversible_plot_rejects_unaccepted_or_ambiguous_data(plot_evidence, corruption):
    reader, folder = plot_evidence
    file = folder / "2026-11-30-reversible-arrhenius.xml"
    tree = ET.parse(file)
    case = next(tree.iter("testcase"))
    if corruption in {"failure", "skipped"}:
        ET.SubElement(case, corruption, {"message": "reference gate did not pass"})
    elif corruption == "unknown_sign":
        case.set("name", "unknown loading protocol")
    else:
        next(case.iter("property")).set("value", "[[0.1,0.1],[0.05,0.05],[0.02,0.02]]")
    tree.write(file)
    with pytest.raises(ValueError):
        reader(folder)
