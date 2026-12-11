# SPDX-License-Identifier: Apache-2.0
"""Prepare a *verification-only* replay of one frozen legacy station in a fresh directory.

Never modifies a source checkpoint. Not a general file converter: the input
deck, public project, mesh, contact layout and short overlapping station are
checked explicitly. The resulting trajectory must be compared independently.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI

from agentfem import checkpointing as cp, mesh, provenance
from agentfem.benchmarks._draw_bend_replay import path_identity, strip_mesh
from agentfem.benchmarks.numisheet93 import _hardening_input

from tools.compare_draw_bend_stations import read_station


def same_identity(a,b):
    """At degree one on a triangle these two Lagrange node layouts coincide."""
    left,right = deepcopy(a),deepcopy(b)
    for record,variant in ((left,"gll_warped"),(right,"equispaced")):
        m = record["mesh"]
        element = m["coordinate_element"]
        if (element["cell_type"],element["degree"],element["nodes_per_cell"],element["variant"])!=(
                "triangle",1,3,variant):
            raise ValueError("Not the frozen linear triangle coordinate maps.")
        del element["variant"],m["mesh_sha256"]
    if left!=right:
        raise ValueError("The full mesh, physical connectivity, DOFs or material identities differ.")


def replay(*,states,station,log,deck,project,prototype,destination):
    case,steel = project/"case.py",project/"steel.csv"
    if sha256(case.read_bytes()).hexdigest()!="58faa6528a9ad4950e7bc99c28cf7a32c0b5339ed8e99c698712929443c0a6f9":
        raise ValueError("Validate changes to the teaching project before replaying a frozen station.")
    raw,strain,stress = _hardening_input(deck)
    _,te,ts = _hardening_input(steel)
    np.testing.assert_allclose(te,strain,rtol=0,atol=1.e-14)
    np.testing.assert_allclose(ts,stress,rtol=0,atol=1.e-10)
    points,cells = strip_mesh(range(176))
    key = path_identity(raw,points,cells,(20.,1,16))
    domain = mesh.from_arrays(coordinates=points,cells=cells,cell_type="triangle",comm=MPI.COMM_SELF)
    inverse = np.argsort(domain.topology.original_cell_index)
    np.testing.assert_array_equal(domain.topology.original_cell_index[inverse],np.arange(350))
    target = states/f"stroke-{station:g}"
    read = lambda p:json.loads((p/"shell.json").read_text())
    old, template = read(target),read(prototype)
    if (old["path_identity"]!=key or old["time"]!=17+station/.125 or template["time"]!=18.
        or template["path_identity"]!=provenance.scientific_input_manifest([case,steel])["fingerprint"]):
        raise ValueError("Unexpected station, source model or prototype.")
    def archive(folder,record):
        cp.validate_checkpoint_record(folder,record)
        with np.load(folder/record["path"],allow_pickle=False) as a:
            return dict(a)
    a,b = old["bundle"],template["bundle"]
    for n in ("shell","shell_translation_tail"):
        same_identity(a["identities"][n],b["identities"][n])
    portable,sample = archive(target,a["record"]),archive(prototype,b["record"])
    for n in a["record"]["index"].values():
        k=n["coordinates"]
        np.testing.assert_array_equal(portable[k],sample[k])
    section,section_sample = archive(target,old["section"]),archive(prototype,template["section"])
    same_identity(json.loads(str(section["identity"])),json.loads(str(section_sample["identity"])))
    for k in ("cell_keys","material_regions","schema"):
        np.testing.assert_array_equal(section[k],section_sample[k])
    if portable.keys()!=sample.keys() or section.keys()!=section_sample.keys():
        raise ValueError("Checkpoint layout differs.")
    section["identity"]=section_sample["identity"]
    _,_,wrenches,work,_=read_station(states,station,log)
    with np.load(target/"tools.npz") as data:
        old_shear=data["shear"].reshape(3,350,6)
        down=data["last_down"]
    early = states/"stroke-0.125"
    if read(early)["path_identity"]!=key:
        raise ValueError("Early and deep source stations have different identities.")
    with np.load(early/"tools.npz") as data:
        early_shear=data["shear"].reshape(3,350,6)
    files = {"state.npz":portable,"section.npz":section}
    contacts = ("die","punch","holder")
    for index,n in enumerate(contacts):
        row = template["profile_friction"][n]
        f = archive(prototype,row["file"])
        order=inverse[f["cell_keys"]]
        np.testing.assert_allclose(early_shear[index,order],f["shear"],atol=1.e-9,rtol=0.)
        f["shear"]=old_shear[index,order]
        files[n+".npz"]=f
        template["tool_travels"][n].update(position=[0.,-down[index]],travel=down[index],
            work=work[index],planar_force=wrenches[index,:2].tolist())
    destination.mkdir(exist_ok=False,parents=True)
    for name,arrays in files.items():
        np.savez(destination/name,**arrays)
    b["record"].update(cp.checkpoint_file_record(destination/"state.npz"))
    b["manifest"]=str(destination/"shell.json")
    template.update(time=old["time"],section=cp.checkpoint_file_record(destination/"section.npz"))
    for n in contacts:
        template["profile_friction"][n]["file"]=cp.checkpoint_file_record(destination/(n+".npz"))
    evidence=dict(purpose="Frozen station replay for implementation comparison",station_mm=station,
        source_path_identity=key,project_identity=template["path_identity"],
        source_files={n:sha256((target/n).read_bytes()).hexdigest() for n in
            ("shell.json","tools.npz",a["record"]["path"],old["section"]["path"])},
        coordinate_layout="linear triangle nodes identical; all physical DOF keys compared",
        input_work_N_mm=work.tolist(),input_wrenches_x_z_my=wrenches.tolist())
    cp.atomic_write_text(destination/"source-evidence.json",json.dumps(evidence,indent=2))
    cp.atomic_write_text(destination/"shell.json",json.dumps(template,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("states","log","deck","project","prototype","destination"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--station",type=float,required=True)
    replay(**vars(parser.parse_args()))
