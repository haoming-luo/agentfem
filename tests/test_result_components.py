# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from agentfem.results._components import attach_xdmf_components, declared_components


def test_declared_order_not_field_name():
    assert declared_components('Tensor', 9) == ('XX','XY','XZ','YX','YY','YZ','ZX','ZY','ZZ')
    assert declared_components('Tensor', 4) == ('XX','XY','YX','YY')
    assert declared_components('Tensor6', 6) == ()
    assert declared_components('Matrix', 9) == ()


def test_custom_state_and_tensor_labels_share_viewer_contract():
    pv = pytest.importorskip('pyvista')
    from agentfem.viewer import component_label
    grid = pv.ImageData(dimensions=(2,2,2)).cast_to_unstructured_grid()
    grid.cell_data['arbitrary_tensor'] = np.arange(9.).reshape(1,9)
    grid.cell_data['state'] = np.array([[.1,.2]])
    root = ET.fromstring('''<Xdmf><Domain><Grid>
      <Attribute Name="arbitrary_tensor" Center="Cell" AttributeType="Tensor"/>
      <Attribute Name="state" Center="Cell" AttributeType="Matrix">
        <Information Name="component_names" Value='["damage", "hardening"]'/>
      </Attribute></Grid></Domain></Xdmf>''')
    attach_xdmf_components(grid,root)
    assert component_label(grid, ('cell','arbitrary_tensor',3)) == 'YX'
    assert component_label(grid, ('cell','state',1)) == 'hardening'
    np.testing.assert_array_equal(grid.cell_data['arbitrary_tensor'], np.arange(9.).reshape(1,9))


def test_array_writer_declares_layout_for_reader():
    from agentfem.results.output import _attribute
    grid = ET.Element('Grid')
    field = _attribute(grid, 'strain', 'Cell', np.zeros((2,9)), 'data.h5:/strain')
    assert field.get('AttributeType') == 'Tensor'
    assert [child.tag for child in field] == ['DataItem']
    assert declared_components(field.get('AttributeType'), 9)[3] == 'YX'
    compact = _attribute(grid, 'custom', 'Cell', np.zeros((2,6)), 'data.h5:/custom')
    assert compact.find('Information') is None


def _named_history(tmp_path):
    from dolfinx import fem
    from mpi4py import MPI
    from agentfem import mesh, results
    domain = mesh.rectangle((0.,0.), (1.,1.), (1,1), comm=MPI.COMM_SELF)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (2,))), name="U")
    history = fem.Function(fem.functionspace(domain, ("DG", 0, (6,))), name="history")
    labels = ("damage", "hardening", "opening", "slip", "temperature", "age")
    history.x.array[:] = np.arange(history.x.array.size)
    output = tmp_path / "named.xdmf"
    with results.UnifiedXDMFTimeSeries(output,
        component_names={"U": ("R", "Z", "Padding"), "history": labels}) as writer:
        writer.write_fields(0., u, history)
        wrong = fem.Function(fem.functionspace(domain, ("DG", 0, (4,))), name="history")
        with pytest.raises(ValueError, match="shapes changed"):
            writer.write_fields(1., u, wrong)
        history.x.array[:] += 1.
        writer.write_fields(1., u, history)
    return output, labels, history.x.array.reshape(-1,6).copy()


def test_named_tuple_without_vtk_rejects_wrong_label_count(tmp_path, monkeypatch):
    import h5py
    import json
    from agentfem.results import inspection
    path, labels, expected = _named_history(tmp_path)
    monkeypatch.setattr(inspection, "_read", lambda *a: pytest.fail("Loaded an entire display frame"))
    sample = inspection.probe_visualization(path, field="history", cell=0)
    np.testing.assert_array_equal(sample["value"], expected[0])
    with h5py.File(path.with_suffix(".h5"), "r+") as store:
        store.attrs["agentfem_component_names"] = json.dumps({"history": labels[:-1]})
    with pytest.raises(ValueError, match="component names"):
        inspection.probe_visualization(path, field="history", cell=0)


def test_hdf_labels_preserve_named_history_and_frames(tmp_path, monkeypatch):
    pytest.importorskip("pyvista")
    import h5py
    from agentfem import results
    output, labels, expected = _named_history(tmp_path)
    original = h5py.File
    calls = []
    def observe(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(h5py, "File", observe)
    grid = results.read_visualization_frame(output)
    assert len(calls) == 1  # Labels alone do not reread every field/frame file.
    np.testing.assert_array_equal(grid.cell_data["history"], expected)
    assert tuple(grid.cell_data.GetArray("history").GetComponentName(i) for i in range(6)) == labels
    first = results.read_visualization_frame(output, frame=0)
    np.testing.assert_array_equal(first.cell_data["history"], expected-1.)
    assert first.point_data.GetArray("U").GetComponentName(2) == "Padding"
    assert all([child.tag for child in field] == ["DataItem"]
               for field in ET.parse(output).findall(".//Attribute"))


def test_named_history_still_opens_in_independent_reader(tmp_path):
    meshio = pytest.importorskip("meshio")
    output, _, expected = _named_history(tmp_path)
    with meshio.xdmf.TimeSeriesReader(output) as reader:
        reader.read_points_cells()
        time, _, cells = reader.read_data(1)
    assert time == 1.
    np.testing.assert_array_equal(cells["history"][0].reshape(-1,6), expected)


@pytest.mark.parametrize("names", [("one",), ("same", "same"), ("",), "XYZ"])
def test_bad_component_declarations_publish_no_frame(tmp_path, names):
    from dolfinx import fem
    from mpi4py import MPI
    from agentfem import mesh, results
    domain = mesh.rectangle((0.,0.), (1.,1.), (1,1), comm=MPI.COMM_SELF)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (2,))), name="U")
    output = tmp_path / "invalid.xdmf"
    with pytest.raises(ValueError, match="[Cc]omponent"):
        with results.UnifiedXDMFTimeSeries(output, component_names={"U": names}) as writer:
            writer.write_fields(0., u)
    assert not output.exists()
    assert not output.with_suffix(".h5").exists()


def test_contradictory_time_series_labels_are_not_guessed():
    pv = pytest.importorskip("pyvista")
    grid = pv.ImageData(dimensions=(2,2,2)).cast_to_unstructured_grid()
    grid.cell_data["state"] = np.ones((1,2))
    root = ET.fromstring('''<Xdmf><Domain><Grid>
      <Attribute Name="state" Center="Cell" AttributeType="Matrix">
        <Information Name="component_names" Value='["damage", "hardening"]'/>
      </Attribute>
      <Attribute Name="state" Center="Cell" AttributeType="Matrix">
        <Information Name="component_names" Value='["hardening", "damage"]'/>
      </Attribute></Grid></Domain></Xdmf>''')
    with pytest.raises(ValueError, match="Conflicting time-series"):
        attach_xdmf_components(grid, root)


def test_hdf_and_xml_labels_must_agree(tmp_path):
    pytest.importorskip("pyvista")
    from agentfem import results
    output, labels, _ = _named_history(tmp_path)
    grid = results.read_visualization_frame(output)
    root = ET.parse(output).getroot()
    for attr in root.findall(".//Attribute[@Name='history']"):
        import json
        ET.SubElement(attr, "Information", Name="component_names",
                      Value=json.dumps(list(reversed(labels))))
    with pytest.raises(ValueError, match="Conflicting component names"):
        attach_xdmf_components(grid, root, source=output)


def test_explicit_result_component_names_override_basis_without_mutating_input():
    from types import SimpleNamespace
    from agentfem.results._components import result_component_declarations
    # A project-declared material basis must not be replaced by geometry axes.
    original = ["longitudinal", "transverse"]
    field = SimpleNamespace(name="motion", ufl_shape=(2,))
    item = SimpleNamespace(field=field, name="motion", processing={"component_names": original})
    result = SimpleNamespace(metadata={"study": {"assumption": "axisymmetric"}})
    names = result_component_declarations(result, [item], item, "U", 3)
    assert names == {"U": ("longitudinal", "transverse", "Padding")}
    assert original == ["longitudinal", "transverse"]
