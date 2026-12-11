# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Definitions for the serial plane-bending half-strip procedure (N, mm, MPa)."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ShellStrip:
    length: float
    width: float
    pitch: float
    thickness: float
    layers: int


@dataclass(frozen=True)
class RoundedTool:
    center_xz: tuple
    outward_xz: tuple
    radius: float
    backstop: float | None = None

    def gap(self,x,z,down):
        from ..boundary_models._rounded_corner import rounded_corner_gap_form
        cx,cz = self.center_xz
        sx,sz = self.outward_xz
        return rounded_corner_gap_form((x-cx if sx>0 else cx-x),
                                       (z+down-cz if sz>0 else cz-down-z),self.radius,
                                       first_axis_backstop=self.backstop)


@dataclass(frozen=True)
class Contact:
    clearance: float
    pressure_at_touch: float
    friction: float
    slip_stiffness: float


@dataclass(frozen=True)
class Clamp:
    seating: float
    force: float
    increments: int


@dataclass(frozen=True)
class Draw:
    stroke: float
    increment: float


@dataclass(frozen=True)
class Release:
    hold_z_at: tuple


@dataclass(frozen=True)
class StripForming:
    sheet: ShellStrip
    material: object
    die: RoundedTool
    punch: RoundedTool
    holder: RoundedTool
    contact: Contact
    fixed_everywhere: tuple
    support_face: dict
    fixed_on_support: tuple
    clamp: Clamp
    draw: Draw
    release: Release
    hardening_source: bytes = b""  # optional identity for existing tabular checkpoints

    def inputs(self):
        s,m,c = self.sheet,self.material,self.contact
        positive = [s.length,s.width,s.pitch,s.thickness,c.clearance,c.pressure_at_touch,
                    c.slip_stiffness,self.clamp.seating,self.clamp.force,self.draw.stroke,
                    self.draw.increment,*(t.radius for t in (self.die,self.punch,self.holder))]
        if not np.isfinite(positive).all() or min(positive)<=0 or not np.isfinite(c.friction) or c.friction<0:
            raise ValueError("Invalid strip, contact or loading dimensions.")
        if type(s.layers) is not int or s.layers<2 or type(self.clamp.increments) is not int or self.clamp.increments<1:
            raise ValueError("Expected multiple thickness layers and positive clamp increment count.")
        for tool in (self.die,self.punch,self.holder):
            if len(tool.center_xz)!=2 or not np.isfinite(tool.center_xz).all() or tool.outward_xz not in ((1,1),(-1,1),(1,-1),(-1,-1)):
                raise ValueError("Expected finite x,z corner centre and two signed axes.")
        ratios = (s.length/s.pitch,self.draw.stroke/self.draw.increment)
        if any(round(v)<1 or not np.isclose(v,round(v),atol=1e-10,rtol=0) for v in ratios):
            raise ValueError("Mesh pitch and stroke increment must divide the respective lengths.")
        raw = self.hardening_source.replace(b"\r\n",b"\n")
        law = m.as_dict()
        data = {}
        for f in fields(self):
            if f.name not in ("material","hardening_source"):
                value = getattr(self,f.name)
                data[f.name] = asdict(value) if hasattr(value,"__dataclass_fields__") else value
        if law.get("model") == "hill48-logarithmic-point.v1":
            strain,stress = np.asarray(law["plastic_strain"]),np.asarray(law["yield_stress"])
            data["material"] = dict(young=law["young"],poisson=law["poisson"],yield_ratios=law["ratios"])
            source_table=np.loadtxt(raw.splitlines(),delimiter=",",skiprows=1,ndmin=2) if raw else None
            if not np.array_equal(source_table,np.column_stack((strain,stress))):
                data["material"]["hardening"] = [strain.tolist(),stress.tolist()]
        elif law.get("kind") == "finite_strain_j2_logarithmic":
            raw = b""
            strain = stress = None
            data["material"] = law
        else:
            raise ValueError("The forming energy audit supports logarithmic J2 and Hill48 plasticity.")
        if self.support_face.get("axis") == "x" and self.support_face.get("value") == 0. and set(self.support_face)<= {"axis","value","name"}:
            del data["support_face"]
            data["fixed_at_x0"] = data.pop("fixed_on_support")
        identity=json.dumps(data,sort_keys=True,allow_nan=False).encode()+b"\0"+raw
        return identity,strain,stress

    def solve(self,context,*,plastic_strain_layers=None,until_mm=None,resume=None):
        from ._strip_draw_bend import run
        from ._strip_output import strip_result
        out=context.artifact("forming")
        checkpoint=None if resume is None else Path(resume)
        if checkpoint is not None and until_mm is not None:
            with np.load(checkpoint/"tools.npz",allow_pickle=False) as data:
                if until_mm<=data["last_down"][1]:
                    raise ValueError("Stop after the restored stroke.")
        out.mkdir(exist_ok=False)
        def advance(frame):
            run(self.inputs(),model=self,full_stroke=True,reference_pitch=True,
                coupled_holder=True,audit_steps=True,accepted_frame=frame,
                slip_stiffness=self.contact.slip_stiffness,holder_force=self.clamp.force,
                holder_increments=self.clamp.increments,stroke_mm=self.draw.stroke,
                thickness=self.sheet.thickness,layers=self.sheet.layers,stop_after=until_mm,
                restart=checkpoint,checkpoint_dir=out/"states",released_profile=out/"released-profile.csv")
            return out
        return strip_result(context,advance,name="Steel strip forming",layers=self.sheet.layers,
                           stroke_mm=self.draw.stroke,until_mm=until_mm,output_layers=plastic_strain_layers)
