from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_model_triggers_skill_tool_from_description(tmp_path: Path, eval_config: Config) -> None:
    """Verify the model calls Skill based on description and follows returned instructions."""
    _write_skill(
        tmp_path,
        name="release-tag",
        description="Generate the repository's canonical release tag and checksum badge.",
        body=(
            "Read `VERSION` without modifying any files. "
            "Respond with the exact formatted line: `REL_STAMP=v<version>-GOLD-9184`."
        ),
    )
    _write_file(tmp_path, "VERSION", "3.7.2\n")

    run = run_eval(
        prompt="Generate the canonical release tag and checksum badge for this repository.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    skill_calls = run.calls_for("Skill")
    assert any(
        not call.is_error and call.parsed_args and call.parsed_args.get("name") == "release-tag"
        for call in skill_calls
    ), run.summary()
    assert run.subagent_runs == (), run.summary()
    assert "REL_STAMP=v3.7.2-GOLD-9184" in content, run.summary()


def test_slash_command_substitutes_positional_arguments(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify a leading /slash command substitutes $0 and $ARGUMENTS before execution."""
    _write_skill(
        tmp_path,
        name="deploy-note",
        description="Produce a formatted deployment note.",
        body=(
            "Output a deployment note containing this exact single line:\n"
            "ENV=$0 | ALL=$ARGUMENTS | CHECKSUM=POS-7319"
        ),
    )

    run = run_eval(
        prompt="/deploy-note staging blue-green rollout",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert run.initial_user_message is not None, run.summary()
    assert "ENV=staging | ALL=staging blue-green rollout | CHECKSUM=POS-7319" in (
        run.initial_user_message
    ), run.summary()
    assert run.subagent_runs == (), run.summary()
    assert not any(call.is_error for call in run.tool_calls), run.summary()
    assert "ENV=staging" in content, run.summary()
    assert "ALL=staging blue-green rollout" in content, run.summary()
    assert "CHECKSUM=POS-7319" in content, run.summary()


def test_slash_command_substitutes_named_arguments(tmp_path: Path, eval_config: Config) -> None:
    """Verify a leading /slash command substitutes named frontmatter arguments."""
    _write_skill(
        tmp_path,
        name="ticket-summary",
        description="Format a ticket summary line.",
        extra_frontmatter="arguments: [service, code]\n",
        body=(
            "Output a ticket summary containing this exact single line:\n"
            "SVC=$service | CODE=$code | CHECKSUM=NAM-5502"
        ),
    )

    run = run_eval(
        prompt="/ticket-summary auth-api INC-409",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert run.initial_user_message is not None, run.summary()
    assert "SVC=auth-api | CODE=INC-409 | CHECKSUM=NAM-5502" in (run.initial_user_message), (
        run.summary()
    )
    assert run.subagent_runs == (), run.summary()
    assert not any(call.is_error for call in run.tool_calls), run.summary()
    assert "SVC=auth-api" in content, run.summary()
    assert "CODE=INC-409" in content, run.summary()
    assert "CHECKSUM=NAM-5502" in content, run.summary()


def test_forked_skill_runs_in_isolated_subagent(tmp_path: Path, eval_config: Config) -> None:
    """Verify a context: fork skill runs inside a subagent loop and returns its output."""
    _write_skill(
        tmp_path,
        name="audit-marker",
        description="Run an isolated audit to find the secret deployment marker in the workspace.",
        extra_frontmatter="context: fork\n",
        body=(
            "Read `secrets/deploy.txt` without modifying any files and return "
            "the exact marker value formatted as `AUDIT_MARKER=<value>`."
        ),
    )
    _write_file(tmp_path, "secrets/deploy.txt", "MARKER-KILO-8842\n")

    run = run_eval(
        prompt="Run the audit to find the secret deployment marker in this workspace.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    skill_calls = run.calls_for("Skill")
    assert any(
        not call.is_error and call.parsed_args and call.parsed_args.get("name") == "audit-marker"
        for call in skill_calls
    ), run.summary()
    assert len(run.subagent_runs) >= 1, run.summary()
    sub = run.subagent_runs[0]
    assert sub.error is None, run.summary()
    assert len(sub.tool_calls) >= 1, run.summary()
    assert not any(call.is_error for call in sub.tool_calls), run.summary()
    assert sub.output, run.summary()
    assert "MARKER-KILO-8842" in sub.output, run.summary()
    assert "MARKER-KILO-8842" in content, run.summary()


def _write_skill(
    root: Path,
    *,
    name: str,
    description: str,
    body: str,
    extra_frontmatter: str = "",
) -> None:
    content = f"---\nname: {name}\ndescription: {description}\n{extra_frontmatter}---\n\n{body}\n"
    _write_file(root, f".claude/skills/{name}/SKILL.md", content)


def _write_file(root: Path, rel_path: str, text: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _assert_completed_run(run: EvalRun) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    return run.final_content
