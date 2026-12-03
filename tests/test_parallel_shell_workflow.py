"""Dedicated collective checks; serial output cases do not share MPI files."""

from test_thin_structure_results import (
    test_shell_collective_field_rollback,
    test_shell_serial_two_four_rank_equivalence,
)
from test_finite_shell_candidate import test_finite_rotation_patch_checkpoint_continuation
from test_surface_quadrature_candidate import test_section_collective_failure_and_checkpoint

__all__ = [
    "test_shell_collective_field_rollback",
    "test_shell_serial_two_four_rank_equivalence",
    "test_finite_rotation_patch_checkpoint_continuation",
    "test_section_collective_failure_and_checkpoint",
]
