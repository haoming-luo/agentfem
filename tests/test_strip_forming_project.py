# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The project, not the name of a benchmark, determines the solve."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

LEGACY_CASE = Path(__file__).with_name("_legacy_strip_model.py")
PROJECT = Path(__file__).resolve().parents[1] / "examples/numisheet93_draw_bend"


def test_model_identity_follows_physics_not_install_path(tmp_path):
    model = run_path(str(LEGACY_CASE))["build_model"](PROJECT)
    build = run_path(str(LEGACY_CASE))['build_model']
    table = tmp_path / 'steel.csv'
    table.write_bytes((PROJECT / 'steel.csv').read_bytes())
    other = build(tmp_path)
    identity, strain, stress = model.inputs()
    assert other.inputs()[0] == identity
    assert replace(model, clamp=replace(model.clamp, force=150.)).inputs()[0] != identity
    assert replace(model, friction=replace(model.friction, coefficient=0.1)).inputs()[0] != identity
    np.savetxt(table, np.c_[strain, stress*1.1], delimiter=",", comments="",
               header="plastic_strain,yield_stress_MPa")
    assert replace(model, support_face=dict(name='free end',axis='x',value=175.)).inputs()[0] != identity
    key, _, updated = build(tmp_path).inputs()
    assert key != identity
    np.testing.assert_allclose(updated, stress*1.1)


def test_declared_tools_have_zero_preload_at_flat_blank():
    model = run_path(str(LEGACY_CASE))["build_model"](PROJECT)
    for tool in (model.die, model.holder):
        assert tool.project((55.,0.)).signed_gaps[0] == pytest.approx(model.normal_contact.clearance)
    with pytest.raises(ValueError, match="divide"):
        replace(model, sheet=replace(model.sheet, pitch=.33)).inputs()


def test_draw_path_uses_project_loads_at_requested_stations():
    from agentfem import amplitudes, steps
    model = run_path(str(LEGACY_CASE))["build_model"](PROJECT)
    draw = replace(model.draw, travel=amplitudes.ramp(0.,10.),
                   holder_force=amplitudes.ramp(175.,150.), incrementation=steps.at(.25,.75,1.))
    stroke, force = draw.stations()
    np.testing.assert_allclose(stroke,[2.5,7.5,10.])
    np.testing.assert_allclose(force,[168.75,156.25,150.])
    assert replace(model, draw=draw).inputs()[0] != model.inputs()[0]


def test_plastic_work_follows_the_registered_hardening_law():
    from agentfem import constitutive
    hill = constitutive.Hill48Plasticity(young=1000., poisson=.25, ratios=(1.,)*6,
                                         plastic_strain=[0., .1], yield_stress=[10., 20.])
    j2 = constitutive.FiniteStrainJ2Logarithmic(young=1000., poisson=.25, yield_stress=10.,
                                                hardening_modulus=100.)
    # Same triangular increment up to .1. Beyond it Hill's table plateaus;
    # linear J2 keeps hardening. Neither route should count this work twice.
    np.testing.assert_allclose(hill.plastic_work_density([0., .1, .2]), [0., 1.5, 3.5])
    np.testing.assert_allclose(j2.plastic_work_density([0., .1, .2]), [0., 1.5, 4.])
    for material in (hill, j2):
        with pytest.raises(ValueError):
            material.plastic_work_density(-1.)


def test_same_hill_material_can_bend_without_tools_on_either_end(tmp_path):
    import h5py
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Project file workflow uses one output directory per serial case.")
    run = run_path(str(PROJECT.parent / "plastic_shell_strip.py"))["run"]
    material = run_path(str(PROJECT / "case.py"))["steel"](PROJECT/"steel.csv")
    peaks = []
    for end in (0., 1.):
        folder = tmp_path / str(end)
        run(folder, material=material, clamp_x=end, stop_at_peak=True)
        with h5py.File(folder/"results.h5") as history:
            u = history["Frames/0010/Point/U"][:]
            reference = history["Frames/0000/Geometry"][:]
            np.testing.assert_allclose(u[np.isclose(reference[:, 0], end)], 0., atol=1e-10)
            peaks.append(np.max(np.abs(u[:, 2])))
    assert peaks[0] > 0.
    np.testing.assert_allclose(*peaks, rtol=1e-6)
    with pytest.raises(ValueError, match="identity"):
        run(tmp_path/"wrong-support", material=material, clamp_x=0., resume=folder/"peak.json")


@pytest.mark.parametrize("quad", [False, True])
def test_shell_model_steps_resume_to_the_same_unloaded_fields(tmp_path, quad):
    import h5py
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Serial project file comparison.")
    run = run_path(str(PROJECT.parent / "plastic_shell_strip.py"))["run"]
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    run(continuous, quad=quad)
    run(resumed, resume=continuous/"peak.json", quad=quad)
    if quad:
        # A matching load schedule alone is not a valid restart identity.
        with pytest.raises(RuntimeError, match="portable mesh/function identity for 'shell' differs"):
            run(tmp_path/"wrong-element", resume=continuous/"peak.json", quad=False)
    with h5py.File(continuous/"results.h5") as left, h5py.File(resumed/"results.h5") as right:
        # Four unload increments, including the starting committed state.
        assert len(right["Frames"]) == 5
        if quad:
            assert len(right["Frames/0000/Point/U"]) == 18
            assert len(right["Frames/0000/Cell/UR_CELL"]) == 8
        for offset in range(5):
            old = left[f"Frames/{10 + offset:04d}"]
            new = right[f"Frames/{offset:04d}"]
            for association in ("Point", "Cell"):
                assert set(old[association]) == set(new[association])
                for name in old[association]:
                    np.testing.assert_allclose(new[association][name][:], old[association][name][:],
                                               rtol=1e-11, atol=1e-13)
            assert len(old["Cell"]) >= 6  # Rotation and all five thickness layers.


def test_plastic_quad_rejects_a_tilted_reference_before_solving():
    from agentfem import mesh, models, operators, studies
    from mpi4py import MPI

    domain = mesh.mapped_grid(axes=([0., 1.], [0., 1.]),
                              mapping=lambda xy: np.vstack((xy, .1*xy[0])),
                              cell_type="quadrilateral", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=domain)
    model.material(run_path(str(PROJECT/"case.py"))["steel"](PROJECT/"steel.csv"))
    with pytest.raises(ValueError, match="flat XY"):
        operators.plastic_shell(model, thickness=.1)


@pytest.mark.parametrize("cell_type,nx", [("triangle", 175), ("quadrilateral", 350)])
def test_public_draw_bend_accepted_stop_and_resume(tmp_path, cell_type, nx):
    """Exercise the actual editable project, including both force-controlled stages."""
    import h5py
    from mpi4py import MPI
    from agentfem import project

    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Force-controlled friction is serial.")
    from shutil import copyfile
    for name in ("agentfem.toml", "steel.csv"):
        copyfile(PROJECT / name, tmp_path / name)
    # Edit the same physical input a user would, so restart hashes the actual mesh choice.
    case = tmp_path / "case.py"
    source = (PROJECT / "case.py").read_text(encoding="utf-8")
    case.write_text(source.replace('cell_type, nx = "triangle", 175',
                                   f'cell_type, nx = "{cell_type}", {nx}'), encoding="utf-8")
    simulate = run_path(str(case))["simulate"]
    config = project.ProjectConfig.load(tmp_path)

    def run(name, stop, resume=None):
        ctx = project.RunContext.create(config, run_id=name).prepare()
        result = simulate(ctx, tmp_path, until_mm=stop, resume=resume)
        assert result.metadata["sheet_mesh"] == {
            "cell_type": cell_type, "length_divisions": nx, "pitch_mm": 175/nx, "layers": 5}
        assert result.metadata["stage"] == "formed"
        assert "released_profile" not in result.metadata
        tools = result.metadata["forming_tool_resultants"]
        assert tools["holder"]["force"][2] == pytest.approx(-175., abs=1e-5)
        ctx.publish(result)
        return ctx.output_directory, tools, result.quantities

    first, _, _ = run("first", .125)
    saved = first / "forming/states/stroke-0.125"
    continued, resumed, resumed_values = run("continued", .25, saved)
    full, direct, direct_values = run("full", .25)
    for name in ("die", "holder", "punch"):
        work = f"{name}_work"
        assert resumed_values[work].value == pytest.approx(direct_values[work].value, rel=1e-10, abs=1e-10)
        for key in ("force", "moment"):
            np.testing.assert_allclose(resumed[name][key], direct[name][key], atol=1e-7, rtol=1e-10)
    with h5py.File(continued/"results.h5") as left, h5py.File(full/"results.h5") as right:
        corners = 3 if cell_type == "triangle" else 4
        assert left["Mesh/Topology"].shape == (350, corners)
        for association in ("Point", "Cell"):
            a, b = [f["Frames/0001"][association] for f in (left, right)]
            assert set(a) == set(b)
            if association == "Cell":
                assert {f"equivalent_plastic_strain_SP{i}" for i in range(1, 6)} <= set(a)
            for field in a:
                np.testing.assert_allclose(a[field][:], b[field][:], atol=1e-10, rtol=1e-10, equal_nan=False)
    with pytest.raises(ValueError, match="follow"):
        run("duplicate", .125, saved)
