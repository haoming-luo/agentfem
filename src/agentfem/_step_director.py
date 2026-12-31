# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Map a Q1 shell's engineering supports to a resident director plan."""
from numbers import Integral

import numpy as np
from dolfinx import fem

from . import constraints, spaces
from .fields import _shell_velocity
from .results._shell_output import complete_shell_result, section_selection, shell_output_path
from .mechanics._resident_inputs import mesh_identity
from .mechanics.director_shell import DirectorShell


def _node_dofs(space):
    nodes = space.mesh.geometry.input_global_indices
    columns = []
    for part in (0, 1):
        for axis in range(3):
            scalar, indices = space.sub(part).sub(axis).collapse()
            columns.append(np.ravel(indices)[spaces.locate_input_nodes(scalar, nodes)])
    return np.column_stack(columns)


def _supports(space, selected, dofs):
    mask = np.zeros(space.dofmap.index_map.size_local * space.dofmap.index_map_bs, dtype=bool)
    for asset in constraints.constraint_assets(selected):
        if (not isinstance(asset, constraints.DirichletConstraint)
                or not space._cpp_object.contains(asset.bc.function_space)):
            raise ValueError("Use Dirichlet supports on this director shell.")
        values = np.zeros(len(mask))
        asset.bc.set(values)
        if np.any(values):
            raise ValueError("Only homogeneous supports are available for a director.")
        mask[asset.bc.dof_indices()[0]] = True
    fixed = mask[dofs]
    # d0 = ez. Symmetry normal x fixes rotations y,z and therefore d_x.
    # There is no independent rotation about d, so a drilling support alone
    # would impose nothing. Do not silently discard such a request.
    tilt = fixed[:, 3:5].sum(axis=1)
    if np.any((tilt == 0) & fixed[:, 5] | (tilt == 1) & ~fixed[:, 5]):
        raise ValueError("Use full rotational fixity or symmetry (x,z or y,z); no drilling DOF.")
    fixed[:, 3:5] = fixed[:, [4, 3]]
    fixed[:, 5] = False
    return fixed


def _velocity(value, space, dofs, fixed):
    value = _shell_velocity(space, value)
    if value is None:
        return None
    if isinstance(value, fem.Function):
        initial = value.x.array[dofs]
        initial[:, 3:5] = initial[:, [4, 3]] * [1., -1.]  # d_dot = omega cross ez
        # Interpolation evaluates mapped coordinates to machine precision.
        # Only snap roundoff at homogeneous supports, component by component.
        scale = np.max(np.abs(initial), axis=0)
        initial[fixed & (np.abs(initial) <= 8*np.spacing(scale))] = 0.
    else:
        initial = np.zeros_like(dofs, dtype=float)
        initial[:, :3] = value
    if not np.isfinite(initial).all() or initial[:, 5].any():
        raise ValueError("Initial velocity must be finite, without drilling.")
    return initial


class DirectorShellStep:
    """Explicit central difference; the native plan owns all evolving state.

    dt is in the model's time units. Optional mass_target_dt scales element
    masses and rotary inertias locally to reach an initial stability target;
    it neither changes dt nor establishes dynamic equivalence.
    """

    def __init__(self, model, request):
        sheet = request.target
        if (model.domain is not sheet.domain or model.study.assumption != "shell"
                or len(model.materials) != 1 or model.materials[0].item is not sheet.material
                or model.materials[0].region is not None):
            raise ValueError("Use the original director shell's mesh and whole-domain material.")
        if model.loads or model.eigenstrains or any(
                request.option(k) is not None for k in ("material", "K", "F", "solver_options")):
            raise ValueError("Use prescribed tools and initial velocity without load or solver overrides.")
        steps = request.option("steps")
        if not isinstance(steps, Integral) or isinstance(steps, bool) or not 0 < steps < 2**53:
            raise ValueError("Specify a positive integer number of steps.")
        self.steps = int(steps)
        self.name = request.option("name") or "explicit_director_shell"
        self.model = model
        self._output = shell_output_path(request.option("output"))
        self.shell = sheet
        space = sheet.space
        self._mesh = mesh_identity(space)
        dofs = _node_dofs(space)
        selected = request.option("constraints")
        fixed = _supports(space, model.constraints if selected is None else selected, dofs)
        geometry = sheet.domain.geometry
        self._plan = DirectorShell(
            coordinates=geometry.x, cells=geometry.dofmaps[0][:, [0, 1, 3, 2]],
            thickness=sheet.thickness, layers=sheet.layers, material=sheet.material,
            hourglass=sheet.hourglass, shear_factor=sheet.shear_factor,
            dt=request.option("dt"), density=request.option("density"),
            mass_target_dt=request.option("mass_target_dt"), fixed=fixed,
            initial_velocity=_velocity(request.option("initial_velocity"), space, dofs, fixed),
            tools=tuple(model.boundary_models), contact_damping=sheet.contact_damping,
            penetration_limit=sheet.penetration_limit, contact_thickness_limit=sheet.contact_thickness_limit,
            membrane_stabilization=sheet.membrane_stabilization,
        )
        self._vectors, _ = space.sub(0).collapse()
        self._nodes = spaces.locate_input_nodes(self._vectors, geometry.input_global_indices)
        self._cells = fem.functionspace(sheet.domain, ("DG", 0))
        self._advancing = False

    def _check_mesh(self):
        if mesh_identity(self.shell.space) != self._mesh:
            raise ValueError("The director shell's reference mesh or DOF map changed.")

    @property
    def dt(self):
        return self._plan.dt

    @property
    def increment(self):
        return self._plan.increment

    @property
    def accepted_time(self):
        return self.increment * self.dt

    @property
    def state(self):
        self._check_mesh()
        return self._plan.state

    @property
    def mass(self):
        return self._plan.mass

    def summary(self):
        return dict(self._plan.summary(), name=self.name, steps=self.steps)

    def diagnostics(self):
        """Sample energies and tool forces without a full field snapshot."""
        return self._plan.diagnostics()

    def solve(self, *, until=None, accepted=None, every=1, workers=1):
        """Advance to an absolute increment. Omit accepted for batched native execution."""
        end = self.steps if until is None else until
        if (not isinstance(end, Integral) or isinstance(end, bool)
                or not self.increment <= end <= self.steps):
            raise ValueError("until must be an absolute increment in the remaining step.")
        if (not isinstance(every, Integral) or isinstance(every, bool) or every <= 0
                or (accepted is None and every != 1)):
            raise ValueError("Specify a positive observation interval with an accepted callback.")
        if self._advancing or (accepted is not None and not callable(accepted)):
            raise ValueError("Use a callable accepted callback without re-entering solve.")
        self._advancing = True
        try:
            while self.increment < end:
                self._check_mesh()
                count = int(end) - self.increment
                if accepted is not None:
                    count = min(count, every - self.increment % every)
                self._plan.advance(count, workers=workers)
                if accepted is not None:
                    accepted(self, self.increment / self.steps)
        finally:
            self._advancing = False
        return self.state

    def _trajectory(self, path_identity):
        self._check_mesh()
        if not isinstance(path_identity, str) or not path_identity.strip():
            raise ValueError("Supply the identity of the prescribed tool history.")
        return f"{self.steps}:{path_identity}"

    def save(self, path, *, path_identity):
        return self._plan.save(path, path_identity=self._trajectory(path_identity))

    def load(self, path, *, path_identity):
        self._plan.load(path, path_identity=self._trajectory(path_identity), max_increment=self.steps)

    def _translation(self, state):
        field = fem.Function(self._vectors, name="U")
        field.x.array.reshape(-1, 3)[self._nodes] = state.u[:, :3]
        return field

    @property
    def displacement(self):
        """Nodal displacement snapshot for the accepted state."""
        return self._translation(self.state)

    def _check_point(self, variable, point):
        if variable != "equivalent_plastic_strain":
            raise ValueError("Select equivalent_plastic_strain for the director shell.")
        count = int(self.shell.layers)
        if type(point) is not int or not 1 <= point <= count:
            raise ValueError(f"Section point must be an integer from 1 to {count}.")

    def _section_points(self, selection):
        return section_selection(selection, self._check_point).get("equivalent_plastic_strain", ())

    def _strain(self, state, point):
        count = int(self.shell.layers)
        field = fem.Function(self._cells, name=f"equivalent_plastic_strain_SP{point}")
        field.x.array[self._cells.dofmap.list.ravel()] = state.layers[:, point-1, 3]
        xi = 2*(point-1)/(count-1) - 1
        return field, dict(variable="equivalent_plastic_strain", section_point=point,
                           section_points=count, rule="simpson", xi=xi,
                           reference_offset=.5*self.shell.thickness*xi, recovery="cell_center")

    def equivalent_plastic_strain(self, *, point):
        """Cell-centre equivalent plastic strain, numbered from the bottom face."""
        self._check_point("equivalent_plastic_strain", point)
        return self._strain(self.state, point)[0]

    def _display_fields(self, state, points):
        fields, metadata = [self._translation(state)], {}
        for point in points:
            field, info = self._strain(state, point)
            fields.append(field)
            metadata[field.name] = info
        return fields, metadata

    def write_accepted_fields(self, write_fields, *, section_fields=None):
        fields, metadata = self._display_fields(self.state, self._section_points(section_fields))
        write_fields(self.accepted_time, *fields)
        return metadata

    def solve_result(self, *, output=None, section_fields=None, metadata=None, strict_output=False):
        """Continue to the last increment and export U and selected Simpson layers."""
        selected = self._output if output is None else shell_output_path(output)
        points = self._section_points(section_fields)
        fields, info = self._display_fields(self.solve(), points)
        return complete_shell_result(self, fields, info, time=self.accepted_time,
            spatial=bool(self._nodal_tool_pairs), output=selected, metadata=metadata,
            strict_output=strict_output)

    @property
    def accepted_increment(self):
        """The field and tool recorders share the native plan's accepted clock."""
        return self.increment

    @property
    def _nodal_tool_pairs(self):
        return self._plan._tools
