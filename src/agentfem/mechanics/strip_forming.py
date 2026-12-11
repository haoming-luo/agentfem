# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Definitions for the serial plane-bending half-strip procedure (N, mm, MPa)."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Hill48Steel:
    young: float
    poisson: float
    yield_ratios: tuple
    hardening_table: Path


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
    material: Hill48Steel
    die: RoundedTool
    punch: RoundedTool
    holder: RoundedTool
    contact: Contact
    fixed_everywhere: tuple
    fixed_at_x0: tuple
    clamp: Clamp
    draw: Draw
    release: Release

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
        raw = Path(m.hardening_table).read_bytes().replace(b"\r\n",b"\n")
        if raw.splitlines()[0] != b"plastic_strain,yield_stress_MPa":
            raise ValueError("Expected columns plastic_strain,yield_stress_MPa.")
        strain,stress = np.loadtxt(raw.splitlines(),delimiter=",",skiprows=1,ndmin=2).T
        data=asdict(self)
        del data["material"]["hardening_table"]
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
            run(self.material.hardening_table,model=self,full_stroke=True,reference_pitch=True,
                coupled_holder=True,audit_steps=True,accepted_frame=frame,
                slip_stiffness=self.contact.slip_stiffness,holder_force=self.clamp.force,
                holder_increments=self.clamp.increments,stroke_mm=self.draw.stroke,
                thickness=self.sheet.thickness,layers=self.sheet.layers,stop_after=until_mm,
                restart=checkpoint,checkpoint_dir=out/"states",released_profile=out/"released-profile.csv")
            return out
        return strip_result(context,advance,name="Steel strip forming",layers=self.sheet.layers,
                           stroke_mm=self.draw.stroke,until_mm=until_mm,output_layers=plastic_strain_layers)
