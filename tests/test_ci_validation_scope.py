from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from ci_validation_scope import (
    _CORE_SOURCE_MPI_DRIVER_MAP,
    _CORE_SOURCE_MPI_TEST_MAP,
    _CORE_SOURCE_TEST_MAP,
    _SOURCE_TEST_MAP,
    ValidationScope,
    classify_changes,
)


def test_surface_material_selects_its_independent_constitutive_checks():
    scope = classify_changes(["src/agentfem/constitutive/_surface_material.py"])
    assert "tests/test_surface_material_candidate.py" in scope.tests
    assert scope.level == "core"


def test_scalar_p92_controls_cover_transitive_consumers_without_release_matrix():
    scope = classify_changes(["tools/p92_two_mechanism.py"])
    assert scope.level == "targeted"
    assert "tests/test_p92_two_mechanism_fit.py" in scope.tests
    assert "tests/test_p92_ratcheting_screen.py" in scope.tests
    assert classify_changes(["tools/p92_unknown_solver.py"]).level == "core"
    assert classify_changes(["tools/p92_two_mechanism.py", "pyproject.toml"]).level == "release"


def test_published_p92_reference_keeps_structure_and_joint_fit_consumers():
    scope = classify_changes(["tools/p92_published_recovery_reference.py"])
    assert "tests/test_p92_nonuniform_structure.py" in scope.tests
    assert "tests/test_p92_two_mechanism_fit.py" in scope.tests


@pytest.mark.parametrize("path", (
    "tools/p92_db_cohort_screen.py", "evidence/creep/p92-db-cohort.json",
))
def test_db_cohort_sources_select_their_reference(path):
    scope = classify_changes([path])
    assert scope.level == "targeted"
    assert "tests/test_p92_db_cohort_screen.py" in scope.tests


@pytest.mark.parametrize("path", (
    "tools/p92_rate_fatigue_screen.py", "evidence/creep/p92-service-aged-fatigue.json",
))
def test_rate_fatigue_sources_select_their_reference(path):
    scope = classify_changes([path])
    assert scope.level == "targeted"
    assert "tests/test_p92_rate_fatigue_screen.py" in scope.tests


@pytest.mark.parametrize("path", (
    "tools/p92_rupture_screen.py", "evidence/creep/p92-rupture-table.json",
))
def test_p92_rupture_sources_select_their_reproduction_test(path):
    scope = classify_changes([path])
    assert scope.level == "targeted"
    assert "tests/test_p92_rupture_screen.py" in scope.tests


def test_p92_scalar_reference_changes_cover_tensor_consumers():
    selected = _SOURCE_TEST_MAP["tools/p92_published_recovery_reference.py"]
    assert "tests/test_p92_tensor_normalization.py" in selected
    assert "tests/test_p92_tensor_structure.py" in selected
    assert "tests/test_p92_nonuniform_structure.py" in selected


@pytest.mark.parametrize("path", (
    "tools/p92_nonuniform_structure.py", "tools/p92_tensor_material_reference.py",
    "tools/p92_tensor_normalization.py",
))
def test_p92_nonuniform_sources_select_bounded_composition_test(path):
    scope = classify_changes([path])
    assert scope.level == "targeted"
    assert "tests/test_p92_nonuniform_structure.py" in scope.tests


@pytest.mark.parametrize("filename", (
    "test.yml", "platform-wheel.yml", "publish-pypi.yml",
    "runtime-installers.yml",
))
def test_macos_acceptance_and_distribution_use_supported_arm64_runner(filename):
    import re

    workflow = Path(__file__).resolve().parents[1] / ".github/workflows" / filename
    labels = re.findall(r"(?m)^\s*(?:runs-on|runner):\s*(macos-[\w-]+)\s*$",
                        workflow.read_text(encoding="utf-8"))
    if filename == "platform-wheel.yml":
        assert "inputs.platform == 'macos' && 'macos-15' || 'ubuntu-latest'" in workflow.read_text()
        return
    # All current Mac jobs build/test ARM64 packages; do not accidentally
    # migrate to an Intel or floating '-latest' label when retiring Sonoma.
    assert labels
    assert set(labels) == {"macos-15"}


def test_publication_installs_result_reader_before_complete_regression():
    import re

    workflow = (ROOT / ".github/workflows/publish-pypi.yml").read_text()
    job = re.search(r"(?ms)^  verify:\n(.*?)(?=^  [\w-]+:\s*$|\Z)", workflow)
    assert job is not None
    assert "timeout-minutes: 110" in job.group(1)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f'{name}: "1"' in job.group(1)
    setup, _ = job.group(1).split("- name: Run the solver share", 1)
    for requirement in ("vtk>=9.3,<10", "pyvista>=0.48,<0.50", "trame>=3.12,<4",
                        "trame-vtk>=2.10,<3", "trame-vuetify>=3,<4"):
        assert requirement in setup
    assert "--no-deps --force-reinstall dist/*.whl" in setup
    workers = _publication_jobs()["regression"]
    for anchor in ("linux-threads", "linux-shell", "release-checkout", "release-dist",
                   "release-hashes", "release-env", "release-install"):
        assert "&" + anchor in setup and "*" + anchor in workers


def test_release_uses_installed_code_for_contact_and_optional_learning():
    jobs = _publication_jobs()
    for name in ("verify", "foundation-verify"):
        blocks = jobs[name].split("python -m pytest")
        for test in ("test_q1_affine_fast_path.py", "test_q1_convex_recovery.py"):
            command, = [block for block in blocks if test in block]
            assert "-o pythonpath=''" in command.split(test)[0]
    regular = (ROOT / ".github/workflows/test.yml").read_text().split("\n  ml-optional:", 1)[1]
    for job in (regular, jobs["ml-verify"]):
        assert "python -m pytest -o pythonpath='' tests/test_datasets.py tests/test_surrogates.py" in job
        assert "python -m pytest -o pythonpath='' tests/test_resident_*.py" in job
        for test in ("test_gpu_sparse.py", "test_j2_factored.py", "test_explicit_gpu_replay.py",
                     "test_matrix_free.py", "test_device_energy.py", "test_gpu_material_performance.py"):
            assert test in job


def test_publication_recovery_binds_platform_evidence_to_checked_out_tag():
    import re

    workflow = (ROOT / ".github/workflows/publish-pypi.yml").read_text()
    # workflow_dispatch runs on a maintenance branch; GITHUB_SHA otherwise
    # identifies that branch, not the immutable release checked out by each job.
    for command in ("python release_gate.py --dist dist",
                    "python release_gate.py --dist /tmp/agentfem-release-macos-dist",
                    "python promotion_gate.py --target 0.4-foundation"):
        assert re.search(r'GITHUB_SHA="\$\(git rev-parse HEAD\)" \\\n\s*'
                         + re.escape(command), workflow)


def _publication_jobs():
    import re

    text = (ROOT / ".github/workflows/publish-pypi.yml").read_text()
    return dict(re.findall(r"(?ms)^  ([\w-]+):\n(.*?)(?=^  [\w-]+:\n|\Z)",
                           text.split("\njobs:\n", 1)[1]))


def test_runtime_installers_remain_manual_and_outside_ordinary_publication():
    import re

    previews = (ROOT / ".github/workflows/runtime-installers.yml").read_text()
    events = previews.split("\non:\n", 1)[1].split("\nenv:\n", 1)[0]
    assert re.findall(r"(?m)^  ([\w-]+):", events) == ["workflow_dispatch"]
    publish_option = events.split("      publish_release:", 1)[1]
    assert "default: false" in publish_option
    publication = (ROOT / ".github/workflows/publish-pypi.yml").read_text()
    assert "runtime-installers.yml" not in publication
    assert "packaging/runtime/build_runtime.py" not in publication
    publish = _publication_jobs()["publish"]
    assert "name: python-package-distributions" in publish
    assert "release-macos-package-distributions" not in publish


def test_publication_platforms_overlap_but_publication_requires_both():
    import re

    jobs = _publication_jobs()

    def needs(name):
        match = re.search(r"(?m)^    needs: (.+)$", jobs[name])
        return set(re.findall(r"[\w-]+", match.group(1))) if match else set()

    assert needs("verify") == needs("foundation-verify") == {"build"}
    assert needs("native-linux") == {"build"}
    assert needs("foundation-audit") == {"build", "verify", "regression", "foundation-verify", "native-linux", "native-windows", "native-unix"}
    assert needs("attest") == {"foundation-audit", "ml-verify", "chaboche-release-verify"}
    assert needs("publish") == {"attest"}
    for name in ("foundation-audit", "attest", "publish"):
        # An always() job would bypass an upstream failed/cancelled gate.
        assert not re.search(r"(?m)^    if:", jobs[name])
        assert "continue-on-error:" not in jobs[name]
    assert "release-foundation-linux" not in jobs["foundation-verify"]
    assert "--require-complete" in jobs["foundation-audit"]
    assert "release-foundation-linux" in jobs["foundation-audit"]
    assert "release-macos-acceptance" in jobs["foundation-audit"]
    assert "release-foundation-promotion" in jobs["foundation-audit"]
    assert "python -m pytest" not in jobs["foundation-audit"]


def test_fast_identity_checks_precede_expensive_suites_and_dependencies_match():
    import re
    import shlex

    release = _publication_jobs()["verify"]
    main = (ROOT / ".github/workflows/test.yml").read_text()
    fast = "python -m pytest -q tests/test_attribution.py tests/test_packaging.py tests/test_ci_validation_scope.py tests/test_release_goldens.py::test_bundled_cases_use_the_canonical_model_language"
    assert release.index(fast) < release.index("tools.ci_serial solver")
    assert main.index(fast) < main.index("- name: Run unit and interface tests")
    assert "import vtk, pyvista, trame, trame_vtk, trame_vuetify" in release

    def reader_requirements(text):
        commands = re.findall(r"python -m pip install (.*)", text)
        return {item for command in commands for item in shlex.split(command)
                if re.match(r"(?:vtk|pyvista|trame)(?:[-<>=]|$)", item)}

    # One executable contract guards both environments against dependency drift.
    assert reader_requirements(main) == reader_requirements(release)
    assert len(reader_requirements(main)) == 5


def test_core_release_job_has_bounded_runtime_and_no_nested_blas_oversubscription():
    import re

    # This is a source-format contract, not a YAML interpreter. The minimal
    # numerical environment deliberately does not install documentation's
    # PyYAML dependency merely to inspect this checked-in workflow.
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/test.yml"
    text = workflow.read_text(encoding="utf-8")
    match = re.search(r"(?ms)^  linux-solver:\n(.*?)(?=^  [\w-]+:\s*$|\Z)", text)
    assert match is not None
    job = match.group(1)
    assert re.search(r"(?m)^    timeout-minutes: 110$", job)
    # The single-runner fallback still needs both complementary pytest calls.
    for command in (
        "second=(tests/test_[n-z]*.py)",
        "omit=()",
        'for path in "${second[@]}"; do omit+=("--ignore=$path"); done',
        'python -m pytest --durations=20 "${omit[@]}"',
        'python -m pytest --durations=20 "${second[@]}"',
    ):
        assert command in job
    environment = re.search(r"(?m)^    env:\n((?:      .*\n)+)", job)
    assert environment is not None
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f'      {name}: "1"\n' in environment.group(1)
    names = set(re.findall(r"(?m)^      - name: (.+)$", job))
    assert {"Run unit and interface tests", "Run release demo smoke suite"} <= names
    audit = text.split("  foundation-audit:\n", 1)[1].split("  ml-optional:", 1)[0]
    assert audit.index("tools.ci_serial audit") < audit.index("--validated complete_serial")


@pytest.mark.parametrize(
    ("paths", "expected"),
    (
        (("README.md", "docs/guide/index.md"), "docs"),
        (("tests/test_models.py",), "targeted"),
        (("src/agentfem/cli.py", "tests/test_project_cli.py"), "targeted"),
        (("tools/prepare_agent_trial.py",), "targeted"),
        (("src/agentfem/operators/identity.py",), "core"),
        (("src/agentfem/results.py", "docs/guide/results.md"), "core"),
        (("tests/test_parallel_results.py",), "core"),
        (("tests/portable_checkpoint_driver.py",), "core"),
        (("tests/goldens/abaqus_migration_plan.json",), "core"),
        (("pyproject.toml",), "release"),
        (("unclassified-build-input.txt",), "core"),
    ),
)
def test_change_scope_uses_the_minimum_trustworthy_tier(paths, expected):
    assert classify_changes(paths).level == expected


def test_test_only_fix_returns_stable_target_list_without_requesting_full_ci():
    scope = classify_changes(
        [
            "tests/test_p1_platform.py",
            "docs/agentfem.json",
            "tests/test_hybrid_nonlinear.py",
            "tests/test_p1_platform.py",
        ]
    )

    assert scope == ValidationScope(
        "targeted",
        tests=(
            "tests/test_hybrid_nonlinear.py",
            "tests/test_p1_platform.py",
        ),
    )


@pytest.mark.parametrize("path", (
    "tools/p92_dwell_figure_screen.py", "tools/p92_published_recovery_reference.py",
    "evidence/creep/p92-published-figure-points.json",
))
def test_published_figure_screen_selects_its_numerical_tests_without_full_fem(path):
    scope = classify_changes([path])
    assert scope.level == "targeted"
    assert "tests/test_p92_dwell_figure_screen.py" in scope.tests
    assert scope.mpi_tests == scope.mpi_drivers == ()
    # Do not treat unreviewed evidence/ or tools/ inputs as documentation.
    assert classify_changes(["evidence/creep/unknown.json"]).level == "core"


def test_targeted_source_change_selects_stable_owner_tests():
    scope = classify_changes(
        [
            "src/agentfem/campaigns/core.py",
            "src/agentfem/cli.py",
        ]
    )

    assert scope.level == "targeted"
    assert scope.tests == (
        "tests/test_api_discovery.py",
        "tests/test_api_source.py",
        "tests/test_campaigns.py",
        "tests/test_cli_startup.py",
        "tests/test_common_workflows.py",
        "tests/test_project_cli.py",
        "tests/test_project_local_runtime.py",
    )


def test_response_workflow_and_batch_geometry_select_owner_regressions():
    scope = classify_changes(['src/agentfem/_step_response_hex.py',
                              'src/agentfem/boundary_models/q1_execution.py'])
    assert scope.level == 'core'
    assert {'tests/test_response_material_step.py','tests/test_owned_explicit_state.py',
            'tests/test_response_substeps.py','tests/test_q1_execution.py'} <= set(scope.tests)


def test_journal_changes_select_serial_event_and_restart_contracts():
    scope = classify_changes(["src/agentfem/results/journal.py"])
    assert scope.level == "core"
    assert set(scope.tests) == {
        "tests/test_accepted_history_journal.py",
        "tests/test_transient_history_journal.py",
        "tests/test_results.py",
    }


def test_promotion_contract_change_tests_the_gate_without_replaying_release():
    scope = classify_changes(
        [
            "promotion_gate.py",
            "src/agentfem/_architecture_contract.py",
            "docs/product_roadmap.md",
        ]
    )

    assert scope == ValidationScope(
        "core",
        tests=(
            "tests/test_architecture_contract.py",
            "tests/test_promotion_gate.py",
        ),
    )


def test_agent_trial_contract_changes_run_only_their_owner_tests():
    scope = classify_changes(
        [
            "tools/prepare_agent_trial.py",
            "tools/agent_trial_acceptance.py",
            "tools/promote_agent_trial.py",
        ]
    )

    assert scope == ValidationScope(
        "targeted",
        tests=(
            "tests/test_agent_trial_acceptance.py",
            "tests/test_agent_trial_promotion.py",
            "tests/test_prepare_agent_trial.py",
        ),
    )


def test_known_core_change_selects_serial_and_distributed_owner_suites():
    scope = classify_changes(
        [
            "src/agentfem/constitutive/material_driver.py",
            "src/agentfem/mechanics/viscoelasticity.py",
        ]
    )

    assert scope.level == "core"
    assert scope.tests == (
        "tests/test_finite_strain_j2_material_map.py",
        "tests/test_finite_strain_plasticity.py",
        "tests/test_history_material_temperature.py",
        "tests/test_material_batch_evidence.py",
        "tests/test_material_stress_conversion.py",
        "tests/test_plane_stress_array.py",
        "tests/test_prescribed_material_fields.py",
        "tests/test_rate_material_checkpoint_clock.py",
        "tests/test_rate_material_history_units.py",
        "tests/test_user_material.py",
        "tests/test_viscoelasticity.py",
    )
    assert scope.mpi_tests == (
        "tests/test_material_batch_evidence.py",
        "tests/test_parallel_inelastic.py",
        "tests/test_parallel_viscoelasticity.py",
    )


def test_discretization_owners_select_focused_serial_and_mpi_evidence():
    scope = classify_changes(
        [
            "src/agentfem/_api_contract.py",
            "src/agentfem/_model_validation.py",
            "src/agentfem/elements/__init__.py",
            "src/agentfem/mesh/compatibility.py",
        ]
    )

    assert scope.level == "core"
    assert scope.tests == (
        "tests/test_documentation.py",
        "tests/test_element_contracts.py",
        "tests/test_finite_hex_explicit.py",
        "tests/test_finite_uniform_hex.py",
        "tests/test_finite_uniform_hex_dolfinx.py",
        "tests/test_finite_uniform_hex_material.py",
        "tests/test_graded_crossed_grid.py",
        "tests/test_hex_validity.py",
        "tests/test_hex_validity_blocks.py",
        "tests/test_ir.py",
        "tests/test_mesh_face_tolerance.py",
        "tests/test_mesh_formats.py",
        "tests/test_mesh_quality.py",
        "tests/test_mixed_cell_topologies.py",
        "tests/test_project_cli.py",
        "tests/test_uniform_hex.py",
        "tests/test_uniform_hex_global.py",
        "tests/test_uniform_hex_step.py",
        "tests/test_uniform_hex_work.py",
        "tests/test_validation.py",
    )
    assert scope.mpi_tests == (
        "tests/test_element_contracts.py",
        "tests/test_graded_crossed_grid.py",
        "tests/test_mesh_face_tolerance.py",
        "tests/test_mixed_cell_topologies.py",
        "tests/test_parallel_finite_hex.py",
        "tests/test_parallel_uniform_hex.py",
    )
    assert not scope.ml


def test_unknown_core_change_fails_safe_to_complete_release_validation():
    scope = classify_changes(["src/agentfem/unmapped_core.py"])

    assert scope.level == "release"
    assert scope.tests == ()
    assert scope.mpi_tests == ()


def test_material_stability_contract_selects_domain_and_distributed_lifecycle():
    scope = classify_changes(["src/agentfem/constitutive/stability.py"])
    assert "tests/test_material_stability_envelope.py" in scope.tests
    assert "tests/test_finite_hex_material_envelope_step.py" in scope.tests
    assert "tests/test_parallel_finite_hex_step.py" in scope.mpi_tests
    assert scope.level == "core"


def test_every_declared_owner_test_exists_in_the_repository():
    mappings = (
        _SOURCE_TEST_MAP,
        _CORE_SOURCE_TEST_MAP,
        _CORE_SOURCE_MPI_TEST_MAP,
    )
    selected = {
        path for mapping in mappings for paths in mapping.values() for path in paths
    }

    missing = tuple(path for path in sorted(selected) if not (ROOT / path).is_file())

    assert missing == ()


def test_contact_checkpoint_owner_selects_cross_rank_restart_driver():
    scope = classify_changes(
        [
            "src/agentfem/_nonlinear_problems.py",
            "src/agentfem/results/_accepted_energy.py",
        ]
    )

    assert scope.level == "core"
    assert scope.mpi_drivers == ("nonlinear-contact-restart",)


def test_rigid_surface_owner_selects_contact_evidence_without_release_replay():
    scope = classify_changes(
        [
            "src/agentfem/boundary_models/rigid.py",
            "src/agentfem/boundary_models/search.py",
            "src/agentfem/boundary_models/__init__.py",
            "tests/test_rigid_surface_contract.py",
            "tests/test_rigid_surface_search.py",
        ]
    )

    assert scope.level == "core"
    assert scope.tests == (
        "tests/test_dolfinx_boundary_surface_adapter.py",
        "tests/test_engineering_workflows.py",
        "tests/test_rigid_obstacle_contact.py",
        "tests/test_rigid_surface_contract.py",
        "tests/test_rigid_surface_search.py",
    )
    assert scope.mpi_tests == (
        "tests/test_dolfinx_boundary_surface_adapter.py",
        "tests/test_parallel_rigid_surface_search.py",
        "tests/test_rigid_obstacle_contact.py",
    )
    assert scope.mpi_drivers == ("nonlinear-contact-restart",)


def test_contact_trace_owner_selects_high_order_serial_and_mpi_evidence():
    scope = classify_changes(["src/agentfem/boundary_models/dolfinx_contact_trace.py"])

    assert scope.level == "core"
    assert scope.tests == (
        "tests/test_dolfinx_contact_trace.py",
        "tests/test_explicit_contact_procedure.py",
        "tests/test_lumped_mass_contract.py",
    )
    assert scope.mpi_tests == scope.tests
    assert scope.mpi_drivers == ()


def test_cyclic_checkpoint_owner_selects_cross_rank_restart_driver():
    scope = classify_changes(["src/agentfem/fatigue_fracture.py"])

    assert scope.level == "core"
    assert scope.mpi_drivers == (
        "cyclic-field-restart",
        "global-cyclic-restart",
    )


def test_finite_strain_j2_owner_selects_mixed_restart_driver():
    scope = classify_changes(["src/agentfem/mechanics/finite_strain_plasticity.py"])

    assert scope.level == "core"
    assert scope.mpi_drivers == ("mixed-finite-strain-j2-restart",)


def test_declared_mpi_drivers_are_known_to_the_workflow():
    declared = {
        driver for drivers in _CORE_SOURCE_MPI_DRIVER_MAP.values() for driver in drivers
    }

    workflow = (ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8")

    assert declared == {
        "cyclic-field-restart",
        "global-cyclic-restart",
        "mixed-finite-strain-j2-restart",
        "mixed-shell-restart",
        "surface-section-restart",
        "nonlinear-contact-restart",
        "viscoelastic-restart",
    }
    assert all(f"{driver})" in workflow for driver in declared)


@pytest.mark.parametrize("level", ("docs", "targeted", "core", "release"))
def test_manual_validation_level_is_authoritative(level):
    scope = classify_changes(["README.md"], requested=level)

    assert scope.level == level
    assert scope.ml is (level == "release")


def test_research_operator_uses_tensor_and_mpi_controls():
    for path in ("tests/test_matrix_free_mpi.py", "validation/portability/verify_matrix_free_mpi.py",
                 "src/agentfem/mechanics/_matrix_free.py"):
        check = classify_changes([path])
        assert check.ml and "tests/test_matrix_free_mpi.py" in check.mpi_tests


def test_ml_bridge_runs_only_for_related_or_release_changes():
    assert classify_changes(["src/agentfem/surrogates.py"]).ml
    assert classify_changes(["tests/test_datasets.py"]).ml
    for path in ("tests/test_resident_workflow.py", "tests/test_gpu_sparse.py",
                 "validation/portability/verify_resident_wave.py",
                 "validation/portability/verify_device_energy.py",
                 "validation/portability/verify_matrix_free.py",
                 "validation/portability/verify_material_throughput.py",
                 "src/agentfem/constitutive/fiber_damage.py",
                 "src/agentfem/constitutive/_resident_material.py",
                 "src/agentfem/time/_resident_state.py",
                 "src/agentfem/elements/_resident_elements.py",
                 "src/agentfem/time/_cuda_step.py"):
        assert classify_changes([path]).ml
    assert not classify_changes(["src/agentfem/operators/identity.py"]).ml


def test_executable_identity_owner_selects_serial_and_mpi_evidence():
    scope = classify_changes(["src/agentfem/operators/identity.py"])

    assert scope.level == "core"
    assert scope.tests == (
        "tests/test_common_workflows.py",
        "tests/test_dynamics.py",
        "tests/test_harmonic.py",
        "tests/test_native_operator_contract.py",
        "tests/test_operators.py",
        "tests/test_provenance.py",
    )
    assert scope.mpi_tests == ("tests/test_parallel_operator_identity.py",)


def test_checkpoint_owner_selects_restart_and_portability_evidence():
    scope = classify_changes(["src/agentfem/checkpointing.py"])

    assert scope.level == "core"
    assert scope.tests == ("tests/test_finite_shell_candidate.py", "tests/test_transient_restart.py")
    assert scope.mpi_tests == ("tests/test_parallel_transient.py",)


def test_stable_release_manifest_promotes_checkpoint_change_to_release_scope():
    scope = classify_changes(
        [
            "src/agentfem/checkpointing.py",
            "src/agentfem/release/0.3.8.json",
            "docs/product_roadmap.md",
        ]
    )

    assert scope == ValidationScope("release", ml=True)


def test_stable_release_manifest_still_requires_complete_release_validation():
    scope = classify_changes(["src/agentfem/release/0.3.8.json"])

    assert scope == ValidationScope("release", ml=True)


def test_empty_automatic_diff_fails_safe_to_core():
    assert classify_changes([]) == ValidationScope("core")


def test_hex_formulation_selects_geometry_mechanics_and_mpi_lifecycle():
    scope = classify_changes(["src/agentfem/elements/_uniform_hex.py"])
    assert scope.level == "core"
    assert {
        "tests/test_hex_validity.py",
        "tests/test_uniform_hex.py",
        "tests/test_uniform_hex_global.py",
        "tests/test_uniform_hex_step.py",
        "tests/test_uniform_hex_work.py",
    } <= set(scope.tests)
    assert "tests/test_parallel_uniform_hex.py" in scope.mpi_tests
    step = classify_changes(["src/agentfem/_step_uniform_hex.py"])
    assert step.level == "core"
    assert "tests/test_uniform_hex_work.py" in step.tests
    assert step.mpi_tests == ("tests/test_parallel_uniform_hex.py",)


@pytest.mark.parametrize("owner", (
    "src/agentfem/_step_finite_uniform_hex.py",
    "src/agentfem/mechanics/_finite_hex_explicit.py",
    "src/agentfem/mechanics/_finite_hex_energy.py",
    "src/agentfem/results/_finite_hex.py",
))
def test_finite_hex_owners_select_related_evidence_not_full_release(owner):
    scope = classify_changes([owner])
    assert scope.level == "core"
    assert "tests/test_finite_hex_step.py" in scope.tests
    assert "tests/test_parallel_finite_hex_step.py" in scope.mpi_tests
    assert not scope.ml


def test_release_ladder_includes_bounded_finite_hex_mpi_checks():
    workflow = (ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8")
    section = workflow.split("- name: Verify finite Hex distributed accepted lifecycle", 1)[1]
    section = section.split("- name:", 1)[0]
    assert "outputs.level == 'release'" in section
    assert "agentfem mpi-run -n 2 --timeout 180" in section
    assert "-o pythonpath=" in section
    assert "assert not Path(agentfem.__file__)" in section
    assert "tests/test_parallel_finite_hex.py" in section
    assert "tests/test_parallel_finite_hex_step.py" in section


def test_creep_heat_owns_physical_reference_and_recovery_gates():
    scope = classify_changes(["src/agentfem/mechanics/_creep_heat.py"])
    assert scope.level == "core"
    assert "tests/test_creep_heat_feedback.py" in scope.tests
    assert "tests/test_creep_heat_reversible_diffusion.py" in scope.tests
    assert "tests/test_creep_heat_reversible_recovery.py" in scope.tests
    assert "tests/test_creep_heat_nonuniform_reference.py" in scope.tests


@pytest.mark.parametrize("path", ["src/agentfem/constitutive/creep.py",
                                 "src/agentfem/constitutive/quadrature.py"])
def test_thermal_batch_changes_include_scalar_parity_and_collective_failure(path):
    scope = classify_changes([path])
    assert scope.level == "core"
    assert "tests/test_creep_thermal_batch.py" in scope.tests
    assert "tests/test_creep_thermal_batch.py" in scope.mpi_tests
    assert not scope.ml


def test_shared_coupling_owns_both_physics_and_collective_acceptance():
    scope = classify_changes(["src/agentfem/time/_staggered.py"])
    assert scope.level == "core"
    assert "tests/test_creep_heat_reversible_diffusion.py" in scope.tests
    assert {
        "tests/test_staggered_field_iteration.py", "tests/test_thermoelastic_procedure.py"
    }.issubset(scope.mpi_tests)
    assert "tests/test_parallel_transient.py" in scope.mpi_tests
