# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from agentfem._viewer_files import ResultDirectory


def test_lists_only_directories_and_supported_results(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "result.vtu").touch()
    (tmp_path / "case.py").touch()
    (tmp_path / ".hidden.vtu").touch()
    directory = ResultDirectory(tmp_path)
    assert [entry["value"] for entry in directory.entries()] == ["frames", "result.vtu"]
    assert directory.result("result.vtu") == tmp_path / "result.vtu"


@pytest.mark.parametrize("file,xml,other", [
    ("mesh.xdmf", '<Xdmf><DataItem Format="HDF">../elsewhere.h5:/X</DataItem></Xdmf>', "elsewhere.h5"),
    ("series.pvd", '<VTKFile><DataSet file="../elsewhere.vtu"/></VTKFile>', "elsewhere.vtu"),
])
def test_manifest_cannot_read_companions_from_another_run(tmp_path, file, xml, other):
    directory = ResultDirectory(tmp_path)
    run = tmp_path/"run"
    run.mkdir()
    (tmp_path/other).touch()
    (run/file).write_text(xml)
    manifest = run/"result.json"
    manifest.write_text(json.dumps({
        "schema": "agentfem.simulation-result", "status": "completed",
        "metadata": {"visualization": {"primary_artifact": "display"}},
        "artifacts": {"display": file}}))
    with pytest.raises(ValueError, match="inside"):
        directory.result(manifest)
    # Direct viewing retains the explicitly chosen folder scope.
    assert directory.result(run/file) == run/file


def test_result_manifest_uses_the_same_local_file_as_show(tmp_path):
    from agentfem._result_menu import result_summary

    directory = ResultDirectory(tmp_path)
    run = tmp_path/"copied"
    run.mkdir()
    manifest = run/"result.json"
    old = tmp_path/"mesh.xdmf"
    old.write_text("<Xdmf/>")
    field = run/old.name
    field.write_text('<Xdmf><DataItem Format="HDF">mesh.h5:/p</DataItem></Xdmf>')
    record = {"schema":"agentfem.simulation-result", "status":"completed",
              "metadata":{"field_output":{"recommended_visualization_artifact":str(old)}},
              "artifacts":{"custom_view":field.name}}
    manifest.write_text(json.dumps(record))
    with pytest.raises(FileNotFoundError):
        directory.result(manifest)
    (run/"mesh.h5").touch()
    assert directory.result(manifest) == field
    assert result_summary(record, manifest)["recommended_visualization"] == str(field)
    record["artifacts"]["custom_view"] = "../mesh.xdmf"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="inside this run"):
        directory.result(manifest)
    record["artifacts"] = {}
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="No primary"):
        directory.result(manifest)
    record["status"] = "paused"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="completed result"):
        directory.result(manifest)


def test_named_run_checks_only_its_registered_display_files(tmp_path, monkeypatch):
    from agentfem import provenance

    run = tmp_path / "001-earlier"
    run.mkdir()
    manifest, index, data = (run / name for name in ("result.json", "mesh.xdmf", "mesh.h5"))
    index.write_text('<Xdmf><DataItem Format="HDF">mesh.h5:/p</DataItem></Xdmf>')
    data.write_bytes(b"first")
    extra = run / "unrelated.csv"
    extra.write_bytes(b"other")
    record = {"schema": "agentfem.simulation-result", "status": "completed",
              "metadata": {"visualization": {"primary_artifact": "index"}},
              "artifacts": {"index": index.name, "heavy": data.name, "report": extra.name}}
    record["provenance_seal"] = provenance.seal_manifest(record, base=run, producer_version="test")
    manifest.write_text(json.dumps(record))
    directory = ResultDirectory(tmp_path)
    read = []
    digest = provenance._file_digest

    def observe(path):
        read.append(path)
        return digest(path)

    monkeypatch.setattr(provenance, "_file_digest", observe)
    assert directory.result(manifest) == index
    assert sorted(read) == sorted([index, data])
    data.write_bytes(b"other")  # same size
    with pytest.raises(ValueError, match="AFM-SEAL-004.*mesh.h5"):
        directory.result(manifest)
    assert directory.result(index) == index
    data.write_bytes(b"first")
    assert directory.result(manifest) == index
    record["metadata"]["title"] = "changed"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="AFM-SEAL-003"):
        directory.result(manifest)
    record["provenance_seal"]["seal_id"] = "changed"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="AFM-SEAL-002"):
        directory.result(manifest)


def test_reject_parent_and_symlink_escape(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.vtu"
    outside.touch()
    (root / "link.vtu").symlink_to(outside)
    directory = ResultDirectory(root)
    assert directory.entries() == []
    for name in ("../outside.vtu", "link.vtu", str(outside)):
        with pytest.raises(ValueError, match="inside"):
            directory.result(name)


def test_xdmf_checks_companions_and_preserves_relative_continuation(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "joined").mkdir()
    (tmp_path / "frames/data.h5").touch()
    index = tmp_path / "joined/results.xdmf"
    index.write_text('<Xdmf><Domain><DataItem Format="HDF">../frames/data.h5:/u</DataItem></Domain></Xdmf>')
    directory = ResultDirectory(tmp_path)
    assert directory.result(index) == index
    (tmp_path / "frames/data.h5").unlink()
    with pytest.raises(FileNotFoundError):
        directory.result(index)


def test_reject_xdmf_companion_escape(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (tmp_path / "outside.h5").touch()
    index = root / "result.xdmf"
    index.write_text('<Xdmf><DataItem Format="HDF">../outside.h5:/u</DataItem></Xdmf>')
    with pytest.raises(ValueError, match="inside"):
        ResultDirectory(root).result(index)


def test_pvd_checks_every_frame(tmp_path):
    (tmp_path / "first.vtu").touch()
    path = tmp_path / "series.pvd"
    path.write_text('<VTKFile><Collection><DataSet file="first.vtu"/><DataSet file="missing.vtu"/></Collection></VTKFile>')
    with pytest.raises(FileNotFoundError):
        ResultDirectory(tmp_path).result(path)
    (tmp_path / "missing.vtu").touch()
    assert ResultDirectory(tmp_path).result(path) == path


def test_no_xml_includes_or_python_files(tmp_path):
    index = tmp_path / "result.xdmf"
    index.write_text('<Xdmf xmlns:xi="http://www.w3.org/2001/XInclude"><xi:include href="other.xml"/></Xdmf>')
    with pytest.raises(ValueError, match="includes"):
        ResultDirectory(tmp_path).result(index)


def test_local_mesh_pointer_is_not_an_external_include(tmp_path):
    index = tmp_path / 'fields.xdmf'
    index.write_text('''<Xdmf xmlns:xi="https://www.w3.org/2001/XInclude"><Domain>
      <xi:include xpointer="xpointer(/Xdmf/Domain/Grid[@GridType='Uniform'][1]/*[self::Topology or self::Geometry])"/>
      </Domain></Xdmf>''')
    assert ResultDirectory(tmp_path).result(index) == index
    code = tmp_path / "case.py"
    code.write_text('raise AssertionError("must never execute")')
    with pytest.raises(ValueError, match="Select XDMF"):
        ResultDirectory(tmp_path).result(code)


def test_module_help_needs_no_viewer_dependencies(capsys):
    from agentfem.viewer import main
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "directory" in capsys.readouterr().out


def test_project_runs_use_configured_output_without_executing_case(tmp_path):
    project = tmp_path / "beam"
    project.mkdir()
    (project / "agentfem.toml").write_text('[project]\nname="Beam"\n[run]\noutput_directory="results"\n')
    (project / "case.py").write_text('raise RuntimeError("never execute")')
    (project / "results/001-smoke").mkdir(parents=True)
    (project / "results/002-full").mkdir()
    directory = ResultDirectory(tmp_path)
    assert directory.projects() == [{"title": "Beam", "value": "beam"}]
    assert [r["title"] for r in directory.runs("beam")] == ["001-smoke", "002-full"]
    assert ResultDirectory(project).projects() == [{"title": "Beam", "value": "."}]


def test_project_browser_empty_invalid_and_escape(tmp_path):
    project = tmp_path / "empty"
    project.mkdir()
    config = project / "agentfem.toml"
    config.write_text('[project]\nname="empty"\n')
    directory = ResultDirectory(tmp_path)
    assert directory.runs("empty") == []
    config.write_text('[run]\noutput_directory="../outside"\n')
    assert directory.projects() == []
    with pytest.raises(ValueError, match="inside"):
        directory.runs("empty")
    config.write_text('invalid toml [')
    assert directory.projects() == []


def test_duplicate_project_names_show_relative_location(tmp_path):
    for name in ("first", "second"):
        project = tmp_path / name
        project.mkdir()
        (project / "agentfem.toml").write_text('[project]\nname="Beam"\n')
    assert [item["title"] for item in ResultDirectory(tmp_path).projects()] == [
        "Beam · first", "Beam · second"]
# A directly opened result still exposes the containing project's other runs.
def test_result_browser_root_uses_nearest_project(tmp_path):
    from agentfem._viewer_files import result_browser_root
    project = tmp_path / "project"
    result = project / "outputs" / "001" / "result.vtu"
    result.parent.mkdir(parents=True)
    result.write_text("unused")
    assert result_browser_root(result) == result.parent
    (project / "agentfem.toml").write_text("unused")
    assert result_browser_root(result) == project
    assert result_browser_root(result.parent) == result.parent


def test_parallel_frame_checks_all_pieces_within_the_selected_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "results.pvd").write_text('<VTKFile><Collection><DataSet file="frame.pvtu"/></Collection></VTKFile>')
    manifest = run / "result.json"
    manifest.write_text(json.dumps({
        "schema": "agentfem.simulation-result", "status": "completed",
        "metadata": {"visualization": {"primary_artifact": "display"}},
        "artifacts": {"display": "results.pvd"}}))
    directory = ResultDirectory(tmp_path)
    index = run / "frame.pvtu"

    def pieces(last):
        index.write_text('<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid>'
                         f'<Piece Source="p0.vtu"/><Piece Source="{last}"/>'
                         '</PUnstructuredGrid></VTKFile>')

    (run / "p0.vtu").touch()
    pieces("p1.vtu")
    with pytest.raises(FileNotFoundError):
        directory.result(manifest)
    (run / "p1.vtu").touch()
    assert directory.result(manifest) == run / "results.pvd"
    (tmp_path / "another.vtu").touch()
    pieces("../another.vtu")
    with pytest.raises(ValueError, match="inside"):
        directory.result(manifest)
    pieces("frame.pvtu")
    with pytest.raises(ValueError, match="VTU"):
        directory.result(manifest)


def test_read_only_view_does_not_create_project_exports(tmp_path):
    from agentfem._viewer_files import ViewerDownloads

    exports = tmp_path / "viewer-exports"
    downloads = ViewerDownloads(exports)
    served = Path(downloads.directory)
    try:
        assert not exports.exists()
        folder = exports / "view-1"
        folder.mkdir(parents=True)
        (folder / "view.json").write_text("{}")
        (folder / "private.txt").write_text("not a download")
        assert downloads.publish(folder) == "viewer-exports/view-1/"
        assert [p.name for p in (served / "view-1").iterdir()] == ["view.json"]
        downloads.forget(folder)
        assert not (served / "view-1/view.json").exists()
        assert (folder / "view.json").is_file()
    finally:
        downloads.close()
    assert not served.exists()


def test_viewer_rejects_redirected_exports(tmp_path):
    from agentfem._viewer_files import ViewerDownloads

    folder = tmp_path / "exports" / "view-1"
    folder.mkdir(parents=True)
    secret = tmp_path / "private"
    secret.write_text("private")
    try:
        (folder / "figure.png").symlink_to(secret)
    except OSError:
        pytest.skip("File links unavailable")
    downloads = ViewerDownloads(folder.parent)
    try:
        with pytest.raises(ValueError, match="symlinks"):
            downloads.publish(folder)
    finally:
        downloads.close()
