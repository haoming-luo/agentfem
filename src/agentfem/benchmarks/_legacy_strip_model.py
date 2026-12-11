# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Definitions for the serial plane-bending half-strip procedure (N, mm, MPa)."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import numpy as np

from ..boundary_models import ExponentialPressureOverclosure, PenaltyCoulombFrictionLaw, RoundedCorner


@dataclass(frozen=True)
class ShellStrip:
    length: float
    width: float
    pitch: float
    thickness: float
    layers: int


@dataclass(frozen=True)
class Clamp:
    seating: float
    force: float
    increments: int


@dataclass(frozen=True)
class Draw:
    travel: object
    holder_force: object
    incrementation: object

    @property
    def stroke(self):
        return float(self.travel(1.))

    def stations(self):
        """Sample prescribed travel and holder force on the same stage coordinates."""
        from ..steps import FixedIncrementation
        if not isinstance(self.incrementation, FixedIncrementation):
            raise TypeError("Prescribe forming stations with steps.fixed or steps.at.")
        factors = self.incrementation.load_factors
        travel = np.array([self.travel(f) for f in factors],dtype=float)
        force = np.array([self.holder_force(f) for f in factors],dtype=float)
        if (self.travel(0.) != 0. or not np.isfinite(travel).all() or
                not np.all(np.diff(np.r_[0.,travel])>0.) or not np.isfinite(force).all() or
                not np.all(force>0.)):
            raise ValueError("Expected increasing punch travel from zero and positive holder forces.")
        # A uniform linear ramp should hit its declared stations exactly as
        # on the historical grid, including at 0.125 mm checkpoint boundaries.
        uniform = np.linspace(0., self.stroke, len(factors)+1)[1:]
        if np.all(np.abs(travel-uniform) <= 2*np.spacing(uniform)):
            travel = uniform
        return travel,force


@dataclass(frozen=True)
class Release:
    hold_z_at: tuple
    traction_factor: object
    incrementation: object


@dataclass(frozen=True)
class StripForming:
    sheet: ShellStrip
    material: object
    die: RoundedCorner
    punch: RoundedCorner
    holder: RoundedCorner
    normal_contact: ExponentialPressureOverclosure
    friction: PenaltyCoulombFrictionLaw
    fixed_everywhere: tuple
    support_face: dict
    fixed_on_support: tuple
    clamp: Clamp
    draw: Draw
    release: Release
    hardening_source: bytes = b""  # optional identity for existing tabular checkpoints

    def inputs(self):
        s,m = self.sheet,self.material
        travel,force = self.draw.stations()
        if np.ndim(self.friction.tangential_penalty) != 0:
            raise ValueError("The forming profile requires a scalar tangential stiffness.")
        positive = [s.length,s.width,s.pitch,s.thickness,self.clamp.seating,self.clamp.force,self.draw.stroke,
                    *(t.radius for t in (self.die,self.punch,self.holder))]
        if not np.isfinite(positive).all() or min(positive)<=0:
            raise ValueError("Invalid strip, contact or loading dimensions.")
        if type(s.layers) is not int or s.layers<2 or type(self.clamp.increments) is not int or self.clamp.increments<1:
            raise ValueError("Expected multiple thickness layers and positive clamp increment count.")
        ratio = s.length/s.pitch
        if round(ratio)<1 or not np.isclose(ratio,round(ratio),atol=1e-10,rtol=0):
            raise ValueError("Mesh pitch must divide the strip length.")
        raw = self.hardening_source.replace(b"\r\n",b"\n")
        law = m.as_dict()
        # Retain accepted checkpoint identities across the split into ordinary
        # normal and tangential laws. Their scientific values, not their names,
        # distinguish two contact definitions.
        data = {"contact": dict(clearance=self.normal_contact.clearance,
                pressure_at_touch=self.normal_contact.pressure_at_touch,
                friction=self.friction.coefficient,slip_stiffness=self.friction.tangential_penalty)}
        for f in fields(self):
            if f.name not in ("material","hardening_source","normal_contact","friction"):
                value = getattr(self,f.name)
                # Only forming checkpoints are written. Future release controls
                # do not alter the accepted forming history; preserve its old key.
                if f.name == "release":
                    data[f.name] = dict(hold_z_at=value.hold_z_at)
                elif isinstance(value,RoundedCorner):
                    basis = np.array(value.outward_axes)
                    if np.array_equal(basis,np.diag(np.diag(basis))) and np.all(np.abs(basis.diagonal()) == 1):
                        data[f.name] = dict(center_xz=value.center,outward_xz=tuple(map(int,basis.diagonal())),
                                            radius=value.radius,backstop=value.backstop)
                    else:
                        data[f.name] = value.summary()
                elif f.name == "draw":
                    uniform = np.linspace(0.,self.draw.stroke,len(travel)+1)[1:]
                    if np.array_equal(travel,uniform) and np.all(force==self.clamp.force):
                        data[f.name] = dict(stroke=self.draw.stroke,increment=self.draw.stroke/len(travel))
                    else:
                        data[f.name] = dict(travel=travel.tolist(),holder_force=force.tolist())
                else:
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
        from ._draw_bend_replay import run
        from ._draw_bend_output import strip_result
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
                slip_stiffness=self.friction.tangential_penalty,holder_force=self.clamp.force,
                holder_increments=self.clamp.increments,stroke_mm=self.draw.stroke,
                thickness=self.sheet.thickness,layers=self.sheet.layers,stop_after=until_mm,
                restart=checkpoint,checkpoint_dir=out/"states",released_profile=out/"released-profile.csv")
            return out
        return strip_result(context,advance,name="Steel strip forming",layers=self.sheet.layers,
                           stroke_mm=self.draw.stroke,until_mm=until_mm,output_layers=plastic_strain_layers)
