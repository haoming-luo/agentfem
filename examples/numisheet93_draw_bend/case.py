"""U-channel draw bending: clamp a flat blank, draw it over the die, then release it.

Model units: mm, N, MPa. Coordinates: x along the strip, y across its width,
z upwards. Tool travel is positive downwards. Only the symmetric half is meshed.
"""
import argparse
from pathlib import Path

import numpy as np

from agentfem import constitutive, project
from agentfem.mechanics.strip_forming import (
    Clamp, Contact, Draw, Release, RoundedTool, ShellStrip, StripForming,
)


def build_model(directory):
    # Blank and mesh: one strip of triangles across the width; five Gauss
    # points through the thickness track the bending and unbending history.
    blank = ShellStrip(length=175., width=5., thickness=0.78, pitch=1., layers=5)
    source = (directory / "steel.csv").read_bytes()
    table = np.genfromtxt(source.splitlines(), delimiter=",", names=True)
    steel = constitutive.Hill48Plasticity(
        young=206_000., poisson=0.30,
        plastic_strain=table["plastic_strain"], yield_stress=table["yield_stress_MPa"],
        ratios=(1., 1.0402, 1.24897, 1.07895, 1., 1.),  # 11,22,33,12,13,23
    )

    # Each tool has two tangent faces joined by a circular corner.
    # Signs identify the quadrant occupied by the exposed corner.
    die = RoundedTool(center_xz=(31., -5.39), radius=5., outward_xz=(-1, 1))
    punch = RoundedTool(center_xz=(20., 6.), radius=5., outward_xz=(1, -1))
    holder = RoundedTool(center_xz=(81., 5.39), radius=5., outward_xz=(1, -1), backstop=50.)
    contact = Contact(clearance=0.39, pressure_at_touch=5., friction=0.144, slip_stiffness=20.)

    return StripForming(
        sheet=blank, material=steel, hardening_source=source, die=die, punch=punch, holder=holder, contact=contact,
        fixed_everywhere=("Uy", "Rx", "Rz"),  # plane bending in x-z
        support_face=dict(name="centreline", axis="x", value=0.),
        fixed_on_support=("Ux", "Ry"),            # symmetry at the centreline
        # 1. Seat the holder, then raise its force to 175 N.
        clamp=Clamp(seating=0.014, force=175., increments=16),
        # 2. Keep that force and hold the die fixed while the punch descends.
        draw=Draw(stroke=70., increment=0.125),
        # 3. Remove tool tractions and solve for the free, sprung-back shape.
        # Keep only these two vertical positions in addition to the symmetry constraints.
        release=Release(hold_z_at=((0., 0.), (0., blank.width))),
    )


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=float, metavar="MM", help="Stop at this punch travel, before release.")
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    model = build_model(root)
    run = project.current_run(project_root=root)
    # Publish nodal displacement and layer-wise plastic strain, not just a flange angle.
    result = model.solve(run, plastic_strain_layers=(1, 2, 3, 4, 5),
                         until_mm=args.until, resume=args.resume)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
