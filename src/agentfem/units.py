# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit consistent-unit metadata for engineering models.

Finite-element kernels operate on numbers.  This module records the unit
contract those numbers obey; it does not silently convert coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass


# Shared labels for checking explicit declarations and opt-in table conversion.
_STRESS_SCALES = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9,
                  "kg/(m*s^2)": 1.0, "tonne/(mm*s^2)": 1e6,
                  "N/m^2": 1.0, "N/mm^2": 1e6}


def _require_stress_units(material_unit, system):
    if material_unit is None or system is None or material_unit == system.stress:
        return
    if material_unit in _STRESS_SCALES and _STRESS_SCALES[material_unit] == _STRESS_SCALES.get(system.stress):
        return
    raise ValueError(
        f"Material stress_unit={material_unit!r} must match model stress unit "
        f"{system.stress!r}. Use consistent units; no automatic conversion."
    )


@dataclass(frozen=True)
class UnitSystem:
    """Named consistent base-unit contract attached to a model."""

    length: str
    mass: str
    time: str
    temperature: str = "K"
    name: str = "consistent_units"
    force_symbol: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("length", "mass", "time", "temperature", "name"):
            value = str(getattr(self, field_name)).strip()
            if not value:
                raise ValueError(f"UnitSystem.{field_name} must not be empty.")
            object.__setattr__(self, field_name, value)
        if self.force_symbol is not None:
            force = str(self.force_symbol).strip()
            if not force or self.mass!=f"{force}*{self.time}^2/{self.length}":
                raise ValueError("The derived mass unit must equal force*time^2/length.")
            object.__setattr__(self,"force_symbol",force)

    @property
    def force(self) -> str:
        if self.force_symbol is not None:
            return self.force_symbol
        return f"{self.mass}*{self.length}/{self.time}^2"

    @property
    def stress(self) -> str:
        if self.force_symbol is not None:
            return f"{self.force_symbol}/{self.length}^2"
        return f"{self.mass}/({self.length}*{self.time}^2)"

    @property
    def energy(self) -> str:
        if self.force_symbol is not None:
            return f"{self.force_symbol} {self.length}"
        return f"{self.mass}*{self.length}^2/{self.time}^2"

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "consistent_unit_system",
            "base": {
                "length": self.length,
                "mass": self.mass,
                "time": self.time,
                "temperature": self.temperature,
            },
            "derived": {
                "force": self.force,
                "stress": self.stress,
                "energy": self.energy,
            },
            "automatic_conversion": False,
        }


def consistent(*, length, time, mass=None, force=None, temperature="K", name="consistent_units"):
    """Declare length, time and either mass or force. No numbers are converted."""

    if (mass is None)==(force is None):
        raise ValueError("Declare exactly one of mass or force.")
    if force is not None:
        force=str(force).strip()
        if not force:
            raise ValueError("force must not be empty.")
        length,time = str(length).strip(),str(time).strip()
        return UnitSystem(length,f"{force}*{time}^2/{length}",time,temperature,name,force)
    return UnitSystem(length, mass, time, temperature, name)


def si(*, temperature="K") -> UnitSystem:
    """Return the SI ``m-kg-s`` engineering contract."""

    return UnitSystem("m", "kg", "s", temperature, "SI")


def n_mm_mpa(*, temperature="K") -> UnitSystem:
    """Return the common ``mm-N-s-MPa`` consistent system.

    The corresponding mass unit is tonne because ``N = tonne*mm/s^2``.
    """

    return UnitSystem("mm", "tonne", "s", temperature, "N-mm-MPa")


__all__ = ["UnitSystem", "consistent", "n_mm_mpa", "si"]
