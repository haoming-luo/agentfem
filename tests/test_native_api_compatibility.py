# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep the 0.5.3 call forms independent of native scheduling internals."""
from dataclasses import replace
from inspect import Parameter, signature

from agentfem import constitutive, elements
from agentfem._api_discovery import callable_record


def test_scheduling_details_are_not_public_constructor_options():
    for name in ("constitutive.CompiledCorotationalIncrement",
                 "constitutive.StrainHistoryRuntime", "elements.ExplicitHexBodyKernel"):
        assert not any(p["name"].startswith("_") for p in callable_record(name)["parameters"])
    polar = signature(constitutive.CompiledCorotationalIncrement)
    assert tuple(polar.bind(None, "kinematics").arguments) == ("bundle", "target")
    assert tuple(polar.parameters) == ("bundle", "target")


def test_history_accepts_released_arguments_with_unchanged_defaults():
    history = signature(constitutive.StrainHistoryRuntime)
    call = history.bind("law.toml", parameters={}, density=1., cache_directory="cache")
    call.apply_defaults()
    assert call.kwargs == dict(parameters={}, density=1., cache_directory="cache",
                               trusted=False, workers=1, cell_workers=1, compiler="gfortran",
                               tile_size=None, fuse_viscosity=False, direct_stretch=False)
    assert history.parameters["direct_stretch"].kind is Parameter.KEYWORD_ONLY


def test_hex_released_positional_callbacks_and_explicit_nodal_opt_in():
    def callback():
        pass

    factory = elements.ExplicitHexBodyKernel
    kernel = factory(callback, {"law": "custom"}, callback, callback, callback,
                     callback, {"law": "same"}, callback)
    assert kernel.evaluate_damped is callback
    assert kernel.nodal_damping is False
    assert kernel._work_executor is None
    assert factory.__match_args__ == (
        "evaluate", "identity", "prepare_kinematics", "evaluate_viscosity",
        "gather_cell_vectors", "release_resources", "restart_identity", "evaluate_damped")
    assert signature(factory).parameters["nodal_damping"].kind is Parameter.KEYWORD_ONLY
    assert replace(kernel, nodal_damping=True).nodal_damping is True
