from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

import build_docs
import build_knowledge
from agentfem._api_contract import CLI_COMMANDS, MACHINE_COMMANDS, WORKFLOW_STAGES
from agentfem.cli import build_parser


ROOT = Path(__file__).resolve().parents[1]


def test_readme_principles_allow_reflow_and_release_edits_but_not_rewrites():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    heading = "## Why AgentFEM"
    _, body = readme.split(heading, 1)
    section = heading + "\n" + " ".join(body.split("\n## ", 1)[0].split())
    wrapped = section.replace("people and AI agents", "people and\n  AI agents")
    build_docs.check_readme_principles("New release\n" + wrapped + "\n## Install\nNew steps")
    for changed in (
        "## Install",
        section + "\n" + section,
        section.replace("One Run or Thousands", "Reusable studies"),
        section.replace("people and AI agents", "AI agents"),
        section.split("> **Our conviction:**", 1)[0],
    ):
        with pytest.raises(SystemExit, match="Why AgentFEM"):
            build_docs.check_readme_principles(changed)


def test_documentation_machine_entrypoints_are_current():
    assert (ROOT / "docs" / "agentfem.json").read_text() == (
        build_docs.render_agent_manifest()
    )
    assert (ROOT / "docs" / "llms.txt").read_text() == build_docs.render_llms_entry()

    manifest = json.loads(build_docs.render_agent_manifest())
    assert manifest["schema"] == "agentfem.documentation-entry"
    assert manifest["version"] == build_docs.project_version()
    assert manifest["human_entrypoints"]["examples"] == "examples/"
    assert manifest["agent_entrypoints"]["guide"] == "agents/"
    assert "models" in manifest["public_workflow_modules"]
    assert "models" in manifest["public_api"]["core"]
    assert "learning" in manifest["public_api"]["advanced"]
    assert "surrogates" in manifest["public_api"]["advanced"]
    assert "backends" in manifest["public_api"]["expert"]
    assert "step" in manifest["model_api"]["core"]
    assert "stiffness" in manifest["model_api"]["advanced"]
    assert "linear_static_step" in manifest["model_api"]["compatibility"]
    assert manifest["commands"] == MACHINE_COMMANDS
    assert tuple(manifest["workflow"]) == WORKFLOW_STAGES
    installation = manifest["installation"]
    preview = installation["windows_native_candidate"]
    assert preview["status"] == "check-channel"
    assert preview["since"] == "0.5.6"
    assert preview["python"] == "3.13" and preview["ranks"] == 1
    assert preview["success"]["process_exit_observed"]
    native = installation["onboarding"]["routes"]["windows-native"]
    assert native["contract"] == "installation.windows_native_candidate"
    assert native["guide"] == preview["guide"]
    assert native["sequence"] == ["inspect", "manager", "environment", "readiness"]
    assert "WSL" not in str(installation["onboarding"]["progress"]["windows_milestones"])
    assert "CONDARC" in preview["process_only_unset"]
    assert "windows_native_candidate" in installation["onboarding"]["detect"]["platform"]
    assert preview["platform"] == "win-64"
    assert preview["setup"][-1] == "agentfem"
    assert "--override-channels" in preview["setup"] and "--no-rc" in preview["setup"]
    assert preview["check"][-2:] == ["doctor", "--json"]
    assert preview["success"]["required.precompiled_forms.available"]
    assert preview["stop_after_readiness"]
    assert "petsc4py" not in preview["setup"]
    assert "installation.windows_native_candidate" in build_docs.render_llms_entry()
    assert installation["tested_python"] == "3.11"
    assert installation["tested_dolfinx"] == "0.11"
    assert "fenics-dolfinx=0.11" in installation["recommended"]
    assert "mirrors.tuna.tsinghua.edu.cn" in installation["mainland_china"]
    assert installation["mirror_triggers"] == ["Use the mirror channel", "走镜像通道"]
    assert "no-location-inference" in installation["mirror_policy"]
    assert installation["health_check"] == "agentfem doctor --json"
    assert "MAMBA_JSON" in installation["mainland_china"]
    assert "Mamba 1.x" in installation["manager_compatibility"]
    assert "--json=false" in installation["noninteractive_execution"]
    assert "interpreter" in installation["onboarding"]["completion"]["identity"]


def test_installation_onboarding_has_platform_routes_and_bounded_handoffs():
    installation = json.loads(build_docs.render_agent_manifest())["installation"]
    onboarding = installation["onboarding"]
    assert onboarding["mode"] == "agent-assisted"
    assert onboarding["requires_repository_checkout"] is False
    assert set(onboarding["routes"]) == set(installation["platforms"])
    windows = onboarding["routes"]["windows-wsl2"]
    assert windows["sequence"][0] == "inspect"
    assert all(route["sequence"][-1] == "readiness" for route in onboarding["routes"].values())
    assert "--no-distribution" in windows["platform_only_command"]
    assert onboarding["failure_policy"]["automatic_attempts_per_stage"] == 1
    assert onboarding["failure_policy"]["no_policy_bypass"]
    assert onboarding["progress"]["max_user_actions_at_once"] == 1
    assert "selected_channel" in onboarding["remember"]
    assert "tokens" in onboarding["never_record"]
    assert onboarding["schema_version"] == 2
    assert onboarding["completion"]["stop_after_readiness"] is True
    assert onboarding["completion"]["simulation_required"] is False
    assert not {"init", "run", "verify"} & set(onboarding["completion"]["checks"])
    assert onboarding["optional_next_step"]["requires_user_request"] is True
    assert onboarding["optional_next_step"]["existing_request_is_sufficient"] is True
    assert "No repository clone" in build_docs.render_llms_entry()


def test_cli_and_documentation_share_one_product_contract():
    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if getattr(action, "choices", None)
    )
    assert tuple(subparsers.choices) == CLI_COMMANDS


def test_first_project_commands_use_the_same_parseable_public_workflow():
    sequences = []
    for name in ("README.md", "docs/index.md", "docs/get_started/index.md", "docs/getting_started.md"):
        blocks = re.findall(r"```bash\n(.*?)```", (ROOT / name).read_text(), re.S)
        block, = [b for b in blocks if b.startswith("agentfem init beam ")]
        commands = [shlex.split(line) for line in block.splitlines() if line.startswith("agentfem ")]
        for command in commands:
            build_parser().parse_args(command[1:])
        sequences.append(commands)
    assert all(commands == sequences[0] for commands in sequences)


def test_agentfem_skill_is_installable_and_routes_context_progressively():
    skill_dir = ROOT / "skills" / "agentfem"
    skill = (skill_dir / "SKILL.md").read_text()
    interface = (skill_dir / "agents" / "openai.yaml").read_text()

    assert skill.startswith("---\nname: agentfem\ndescription:")
    assert "\n---\n\n# AgentFEM\n" in skill
    assert "## Reference Routing" in skill
    for reference in (
        "workflow.md",
        "scientific_workflows.md",
        "concepts.md",
        "module_map.md",
        "validation.md",
        "extension_rules.md",
    ):
        assert f"`references/{reference}`" in skill
        assert (skill_dir / "references" / reference).is_file()

    assert 'display_name: "AgentFEM"' in interface
    assert "$agentfem" in interface
    assert "allow_implicit_invocation: true" in interface

    manifest = (ROOT / "MANIFEST.in").read_text()
    assert "recursive-include skills *.md *.yaml" in manifest


def test_progressive_guidance_references_are_complete():
    guide = (ROOT / "AGENT_GUIDE.md").read_text()
    reference = ROOT / "docs/agents/scientific_reference.md"
    assert "docs/agents/scientific_reference.md" in guide
    assert reference.is_file()
    assert "https://github.com/haoming-luo/agentfem/blob/main/AGENT_GUIDE.md" in reference.read_text()
    for skill_name in ("agentfem", "agentfem-performance"):
        directory = ROOT / "skills" / skill_name
        for path in directory.rglob("*.md"):
            for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", path.read_text()):
                if "://" not in target:
                    assert (path.parent / target).resolve().is_file(), (path, target)


def test_knowledge_import_check_uses_the_current_checkout():
    completed = subprocess.run(
        [sys.executable, "build_knowledge.py", "--check", "--check-imports"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    card_count = len(
        tuple((ROOT / "src" / "agentfem" / "knowledge" / "cards").glob("*.json"))
    )
    assert f"Validated {card_count} scientific function cards." in completed.stdout


def test_scientific_equation_linter_rejects_ascii_pseudocode():
    assert build_knowledge._equation_notation_errors("dD_f/dN=C<Delta G_bar>^m") == [
        "Delta"
    ]
    assert (
        build_knowledge._equation_notation_errors(
            r"\frac{\mathrm{d}D_f}{\mathrm{d}N}=C\langle\Delta G\rangle_+^m"
        )
        == []
    )


def test_all_documentation_math_uses_tex_not_ascii_pseudocode():
    delimiters = (
        re.compile(r"\$\$(.*?)\$\$", re.DOTALL),
        re.compile(r"\\\[(.*?)\\\]", re.DOTALL),
        re.compile(r"\\\((.*?)\\\)", re.DOTALL),
    )
    failures = []
    for path in (ROOT / "docs").rglob("*.md"):
        source = path.read_text()
        for delimiter in delimiters:
            for match in delimiter.finditer(source):
                malformed = build_knowledge._equation_notation_errors(match.group(1))
                if malformed:
                    failures.append((path.relative_to(ROOT), malformed, match.group(1)))
    assert failures == []


def test_generated_api_covers_public_workflow_objects():
    reference = build_docs.render_api_reference()
    assert "## `agentfem.studies`" in reference
    assert "linear_static" in reference
    assert "## `agentfem.models`" in reference
    assert "create" in reference
    assert "## `agentfem.mesh`" in reference
    assert "rectangle" in reference
    assert "## `agentfem.results`" in reference
    assert "SimulationResult" in reference
    assert "## `agentfem.learning`" in reference
    assert "NeuralFieldSpec" in reference
    assert "FiniteStrainJ2StandardProblem" in reference
    assert "FiniteStrainPlasticityPathInfo" in reference
    assert "FiniteStrainJ2AffineTransaction" in reference
    assert "ExperimentalFiniteStrainPlasticityStep" in reference
    for reexported_problem_type in (
        "PreparedSolve",
        "AffineNonlinearVariationalProblem",
        "IncrementalNonlinearVariationalProblem",
        "LoadIncrementSnapshot",
        "NonlinearLoadIncrementInfo",
        "NonlinearLoadPathInfo",
        "ExplicitDynamicsStep",
        "FirstOrderTransientStep",
        "ImplicitDynamicsStep",
    ):
        assert reexported_problem_type in reference


def test_machine_entrypoints_link_the_packaged_knowledge_catalog():
    expected = (
        "https://raw.githubusercontent.com/haoming-luo/agentfem/main/"
        "src/agentfem/knowledge/catalog.json"
    )
    assert (
        json.loads(build_docs.render_agent_manifest())["agent_entrypoints"][
            "knowledge_catalog"
        ]
        == expected
    )
    assert expected in build_docs.render_llms_entry()


def test_site_navigation_uses_scientific_manual_structure():
    config = (ROOT / "mkdocs.yml").read_text()
    for section in (
        "Introduction",
        "Getting Started",
        "User Guide",
        "Examples",
        "Theory and Reference",
        "Extending AgentFEM",
        "Project",
    ):
        assert f"  - {section}:" in config
    assert "Engineering Notes:" not in config
    assert "project/engineering_notes.md" in config
    assert "not_in_nav:" in config
    assert "Theory and Conventions: reference/theory_and_conventions.md" in config
    assert "navigation.tabs" not in config
    assert "navigation.instant" in config
    assert "navigation.instant.progress" in config
    assert "navigation.sections" not in config
    assert "navigation.indexes" in config
    assert "navigation.prune" in config
    assert "search.suggest" in config
    assert "pymdownx.arithmatex" in config
    assert "      - examples/index.md" in config
    assert config.index(
        "Mesh Interoperability: mesh_interoperability.md"
    ) < config.index("Results and Data:")


def test_math_rendering_survives_instant_navigation_and_late_startup():
    config = (ROOT / "mkdocs.yml").read_text()
    script = (ROOT / "docs" / "javascripts" / "mathjax.js").read_text()
    stylesheet = (ROOT / "docs" / "stylesheets" / "extra.css").read_text()
    runtime = ROOT / "docs" / "vendor" / "mathjax" / "3.2.2"
    assert config.index("javascripts/mathjax.js") < config.index(
        "vendor/mathjax/3.2.2/tex-chtml-full.js"
    )
    assert "cdn.jsdelivr.net/npm/mathjax" not in config
    assert "unpkg.com/mathjax" not in config
    assert (runtime / "tex-chtml-full.js").stat().st_size > 1_000_000
    assert len(list((runtime / "output/chtml/fonts/woff-v2").glob("*.woff"))) == 23
    assert (runtime / "LICENSE").is_file()
    assert "document$.subscribe(requestTypeset)" in script
    assert "mathJax.startup.promise" in script
    assert "waitForMathJax" in script
    assert "performance.now() + 30000" in script
    assert "await delay(50)" in script
    assert "Promise.race([mathJax.startup.promise, delay(1000)])" in script
    assert 'root.classList.add("af-math-pending")' in script
    assert "requestAnimationFrame(resolve)" in script
    assert "await document.fonts.ready" in script
    assert "[data-md-component='content']" in script
    assert '!node.querySelector("mjx-container")' in script
    assert "typeset: false" in script
    assert 'llbracket: "\\\\mathopen{[\\\\![}"' in script
    assert 'rrbracket: "\\\\mathclose{]\\\\!]}"' in script
    assert "clearCache()" not in script
    assert "mathJax.typesetClear()" in script
    assert "mathJax.texReset()" in script
    assert "mathJax.typesetPromise(pending)" in script
    assert ".af-math-pending .arithmatex {" in stylesheet
    assert ".af-math-failed .arithmatex" in stylesheet


def test_theory_reference_states_equations_and_result_locations():
    theory = (ROOT / "docs" / "reference" / "theory_and_conventions.md").read_text()
    assert "## Static equilibrium" in theory
    assert "## Structural dynamics" in theory
    assert "## J2 plasticity and creep state" in theory
    assert "## Result locations and recovery" in theory
    assert r"\mathbf{M}\ddot{\mathbf{u}}" in theory
    assert "Integration points" in theory
    assert "hide:\n  - toc" in theory
    assert r"where \(I=\operatorname{tr}" in theory
    assert "where (I=" not in theory


def test_generated_heavy_references_hide_the_redundant_secondary_toc():
    api = build_docs.render_api_reference()
    scientific = build_knowledge.build_reference(
        build_knowledge._read_records(build_knowledge.CARD_DIR),
        build_knowledge._read_records(build_knowledge.BENCHMARK_DIR),
    )

    assert "hide:\n  - toc" in api.split("---", 2)[1]
    assert "hide:\n  - toc" in scientific.split("---", 2)[1]


def test_manual_layout_keeps_navigation_and_footer_visually_separate():
    stylesheet = (ROOT / "docs" / "stylesheets" / "extra.css").read_text()
    assert '.md-nav__link[tabindex="0"]:focus' in stylesheet
    assert ".md-sidebar__scrollwrap:hover" in stylesheet
    assert ".md-footer__inner," in stylesheet
    assert "pointer-events: none;" in stylesheet
    assert "pointer-events: auto;" in stylesheet
    assert "width: min(54rem, calc(100% - 25rem));" in stylesheet
    assert ".md-footer-meta.md-typeset .md-social__link" in stylesheet
    assert "font-weight: inherit;" in stylesheet
    assert ".af-home-lead" in stylesheet
    assert ".md-nav--primary > .md-nav__title" in stylesheet
    assert "Desktop navigation grammar" in stylesheet
    # Material couples its native scroll margin to the TOC observer. A custom
    # heading margin makes the highlighted TOC entry lag one section behind.
    assert "scroll-margin-top: 4rem;" not in stylesheet


def test_primary_navigation_preserves_its_scroll_position_between_pages():
    config = (ROOT / "mkdocs.yml").read_text()
    script = (ROOT / "docs" / "javascripts" / "navigation-state.js").read_text()
    assert "javascripts/navigation-state.js" in config
    assert ".md-sidebar--primary .md-sidebar__scrollwrap" in script
    assert "sessionStorage" in script
    assert "pagehide" in script
    assert ".md-sidebar--primary a.md-nav__link" in script


def test_table_of_contents_tracks_the_heading_below_the_fixed_header():
    config = (ROOT / "mkdocs.yml").read_text()
    script = (ROOT / "docs" / "javascripts" / "toc-current.js").read_text()
    stylesheet = (ROOT / "docs" / "stylesheets" / "extra.css").read_text()
    assert "javascripts/toc-current.js" in config
    assert ".md-sidebar--secondary" in script
    assert "headerBottom + 12" in script
    assert 'currentClass = "af-toc-current"' in script
    assert ".md-sidebar--secondary .md-nav__link.af-toc-current" in stylesheet


def test_homepage_starts_with_the_project_logo():
    homepage = (ROOT / "docs" / "index.md").read_text()
    assert homepage.index('class="af-home-logo"') < homepage.index("<h1>AgentFEM</h1>")
    assert 'class="af-home-lead"' in homepage
    assert "assets/images/AgentFEM_logo.png" in homepage
    assert (ROOT / "docs" / "assets" / "images" / "AgentFEM_logo.png").is_file()


def test_public_installation_routes_pin_the_tested_solver_stack():
    detailed_guides = (
        ROOT / "INSTALL.md",
        ROOT / "docs" / "index.md",
        ROOT / "docs" / "getting_started.md",
    )
    official = (
        "mamba create -n agentfem-env --override-channels -c conda-forge "
        "python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler "
        "scipy matplotlib-base gmsh python-gmsh agentfem"
    )
    mirror = (
        "mamba create -n agentfem-env --no-rc --override-channels "
        "-c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge "
        "python=3.11 fenics-dolfinx=0.11 c-compiler cxx-compiler "
        "scipy matplotlib-base gmsh python-gmsh agentfem"
    )
    for path in detailed_guides:
        source = " ".join(path.read_text().replace("\\", "").split())
        assert official in source, path

    readme = (ROOT / "README.md").read_text()
    normalized_readme = " ".join(readme.replace("\\", "").split())
    assert official in normalized_readme
    assert mirror in normalized_readme

    install = (ROOT / "INSTALL.md").read_text()
    getting_started = (ROOT / "docs" / "getting_started.md").read_text()
    for source in (readme, install, getting_started):
        normalized = " ".join(source.replace("\\", "").split())
        assert mirror in normalized
        assert "agentfem doctor" in source

    assert "pypi.tuna.tsinghua.edu.cn/simple" in install
    assert "bare pip install is" in install
    assert "use the mirror channel" in readme.lower()
    assert "do not infer" in install.lower()
