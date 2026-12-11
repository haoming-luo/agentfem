"""Frozen pre-migration model: compatibility tests only, not a teaching project."""
import numpy as np

from agentfem import amplitudes, constitutive, steps
from agentfem.boundary_models import ExponentialPressureOverclosure, RoundedCorner, penalty_coulomb_friction_law
from agentfem.benchmarks._legacy_strip_model import (
    Clamp, Draw, Release, ShellStrip, StripForming,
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
    die = RoundedCorner(center=(31., -5.39), radius=5., outward_axes=((-1,0),(0,1)), name="die")
    punch = RoundedCorner(center=(20., 6.), radius=5., outward_axes=((1,0),(0,-1)), name="punch")
    holder = RoundedCorner(center=(81., 5.39), radius=5., outward_axes=((1,0),(0,-1)),
                           backstop=50., name="holder")
    normal = ExponentialPressureOverclosure(clearance=0.39, pressure_at_touch=5.)
    friction = penalty_coulomb_friction_law(coefficient=0.144, tangential_penalty=20.)

    return StripForming(
        sheet=blank, material=steel, hardening_source=source, die=die, punch=punch, holder=holder,
        normal_contact=normal, friction=friction,
        fixed_everywhere=("Uy", "Rx", "Rz"),  # plane bending in x-z
        support_face=dict(name="centreline", axis="x", value=0.),
        fixed_on_support=("Ux", "Ry"),            # symmetry at the centreline
        # 1. Seat the holder, then raise its force to 175 N.
        clamp=Clamp(seating=0.014, force=175., increments=16),
        # 2. Keep that force and hold the die fixed while the punch descends.
        draw=Draw(travel=amplitudes.ramp(0.,70.), holder_force=amplitudes.constant(175.),
                  incrementation=steps.fixed(560)),  # 0.125 mm per increment
        # 3. Remove tool tractions and solve for the free, sprung-back shape.
        # Keep only these two vertical positions in addition to the symmetry constraints.
        release=Release(hold_z_at=((0., 0.), (0., blank.width)),
            traction_factor=amplitudes.ramp(1., 0.),
            incrementation=steps.automatic(initial=.1, maximum=.1, minimum=.1/128,
                cutback_factor=.5, growth_factor=1.4, fast_iterations=6, slow_iterations=15,
                max_increments=1280, max_cutbacks=7)),
    )
