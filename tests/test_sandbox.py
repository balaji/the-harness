from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from textual.app import App, ComposeResult

from the_harness import _build_parser
from the_harness.config import (
    ConfigError,
    PermissionRules,
    SandboxConfig,
    load_config,
)
from the_harness.harness.resources import sandbox_spec_from_config
from the_harness.runtime import (
    AgentLoop,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequired,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
)
from the_harness.runtime.tool_execution import classify_execution_result
from the_harness.session import session_from_raw_messages
from the_harness.tools import (
    BackgroundTaskManager,
    BashTool,
    SandboxSpec,
    ToolContext,
    ToolRegistry,
    build_bwrap_args,
    build_seatbelt_profile,
    prepare_sandbox_execution,
)
from the_harness.tools._sandbox import build_sandbox_env, resolve_sandbox_binary
from the_harness.tui.approval import ApprovalPrompt
from the_harness.utils.shell import ShellExecutionResult


class _PromptHost(App[None]):
    def __init__(self, prompt: ApprovalPrompt) -> None:
        super().__init__()
        self._prompt = prompt

    def compose(self) -> ComposeResult:
        yield self._prompt


class _FakeChunk:
    def __init__(
        self,
        *,
        content: str | None = None,
        tool_calls: list[object] | None = None,
        finish_reason: str | None = None,
    ) -> None:
        delta = type(
            "Delta",
            (),
            {"content": content, "reasoning_content": None, "tool_calls": tool_calls},
        )()
        choice = type("Choice", (), {"delta": delta, "finish_reason": finish_reason})()
        self.choices = [choice]
        self.usage = None


def _make_tool_call_delta(idx: int, tc_id: str, name: str, args: dict[str, object]) -> object:
    fn = type("Fn", (), {"name": name, "arguments": json.dumps(args)})()
    return type("TC", (), {"index": idx, "id": tc_id, "type": "function", "function": fn})()


class _FakeStream:
    def __init__(self, chunks: list[_FakeChunk]) -> None:
        self._iter = iter(chunks)

    def __aiter__(self) -> _FakeStream:
        return self

    async def __anext__(self) -> _FakeChunk:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _FakeClient:
    def __init__(self, responses: list[list[_FakeChunk]]) -> None:
        self._responses = list(responses)
        self.chat = type("Chat", (), {"completions": self})()

    async def create(self, **_: object) -> _FakeStream:
        return _FakeStream(self._responses.pop(0))


def _write_toml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestSandboxConfig:
    def test_defaults(self, tmp_path: Path) -> None:
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert cfg.sandbox == SandboxConfig()
        assert cfg.sandbox.enabled is False
        assert cfg.sandbox.allow_network is False
        assert cfg.sandbox.writable_paths == ()
        assert cfg.sandbox.on_missing_binary == "error"

    def test_layered_toml_merging_and_env_cli_precedence(self, tmp_path: Path) -> None:
        user_cfg = _write_toml(
            tmp_path / "user.toml",
            """
[sandbox]
enabled = true
allow_network = false
writable_paths = ["/opt/cache", "/opt/cache"]
on_missing_binary = "error"
""",
        )
        proj_cfg = _write_toml(
            tmp_path / "project.toml",
            """
[sandbox]
writable_paths = [".cache", "/opt/cache"]
""",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=proj_cfg,
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert cfg.sandbox.enabled is True
        assert cfg.sandbox.allow_network is False
        assert cfg.sandbox.writable_paths == ("/opt/cache", ".cache")
        assert cfg.sandbox.on_missing_binary == "error"

        env_cfg = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=proj_cfg,
            env={
                "HARNESS_SANDBOX_ENABLED": "false",
                "HARNESS_SANDBOX_ALLOW_NETWORK": "yes",
                "HARNESS_SANDBOX_ON_MISSING_BINARY": "warn",
            },
            catalog_cache_dir=tmp_path / "cache",
        )
        assert env_cfg.sandbox.enabled is False
        assert env_cfg.sandbox.allow_network is True
        assert env_cfg.sandbox.on_missing_binary == "warn"

        cli_cfg = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=proj_cfg,
            env={"HARNESS_SANDBOX_ENABLED": "0"},
            cli_overrides={"sandbox": True},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert cli_cfg.sandbox.enabled is True

    def test_project_can_enable_when_user_disabled(self, tmp_path: Path) -> None:
        proj_cfg = _write_toml(
            tmp_path / "project.toml",
            """
[sandbox]
enabled = true
allow_network = true
on_missing_binary = "warn"
writable_paths = ["build"]
""",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=proj_cfg,
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert cfg.sandbox == SandboxConfig(
            enabled=True,
            allow_network=True,
            writable_paths=("build",),
            on_missing_binary="warn",
        )

    @pytest.mark.parametrize(
        "project_body",
        [
            "enabled = false",
            "allow_network = true",
            'on_missing_binary = "warn"',
            'writable_paths = ["/"]',
            'writable_paths = ["~/.ssh"]',
            'writable_paths = ["../outside"]',
        ],
    )
    def test_project_cannot_weaken_user_enabled_sandbox(
        self, tmp_path: Path, project_body: str
    ) -> None:
        ws = tmp_path / "workspace"
        ws.mkdir()
        user_cfg = _write_toml(
            tmp_path / "user.toml",
            "[sandbox]\nenabled = true\nallow_network = false\non_missing_binary = 'error'\n",
        )
        proj_cfg = _write_toml(tmp_path / "project.toml", f"[sandbox]\n{project_body}\n")
        with pytest.raises(ConfigError):
            load_config(
                cwd=ws,
                user_config_path=user_cfg,
                project_config_path=proj_cfg,
                env={},
                catalog_cache_dir=tmp_path / "cache",
            )

    def test_project_cannot_escape_workspace_via_symlink_writable_path(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "workspace"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (ws / "link_out").symlink_to(outside)
        user_cfg = _write_toml(tmp_path / "user.toml", "[sandbox]\nenabled = true\n")
        proj_cfg = _write_toml(
            tmp_path / "project.toml", '[sandbox]\nwritable_paths = ["link_out"]\n'
        )
        with pytest.raises(ConfigError, match="outside the workspace"):
            load_config(
                cwd=ws,
                user_config_path=user_cfg,
                project_config_path=proj_cfg,
                env={},
                catalog_cache_dir=tmp_path / "cache",
            )

    @pytest.mark.parametrize(
        "bad_toml",
        [
            'sandbox = "yes"',
            "[sandbox]\nunknown = true",
            '[sandbox]\nenabled = "true"',
            '[sandbox]\nallow_network = "false"',
            '[sandbox]\non_missing_binary = "ignore"',
            '[sandbox]\nwritable_paths = "not-a-list"',
            '[sandbox]\nwritable_paths = [""]',
            '[sandbox]\nwritable_paths = ["bad\\npath"]',
            '[sandbox]\nwritable_paths = ["/"]',
            '[sandbox]\nwritable_paths = ["/tmp/x/../../.."]',
        ],
    )
    def test_invalid_sandbox_toml_rejected(self, tmp_path: Path, bad_toml: str) -> None:
        user_cfg = _write_toml(tmp_path / "user.toml", bad_toml)
        with pytest.raises(ConfigError):
            load_config(
                cwd=tmp_path,
                user_config_path=user_cfg,
                project_config_path=tmp_path / "missing.toml",
                env={},
                catalog_cache_dir=tmp_path / "cache",
            )

    def test_invalid_env_overrides_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="HARNESS_SANDBOX_ENABLED"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "u.toml",
                project_config_path=tmp_path / "p.toml",
                env={"HARNESS_SANDBOX_ENABLED": "maybe"},
                catalog_cache_dir=tmp_path / "cache",
            )
        with pytest.raises(ConfigError, match="HARNESS_SANDBOX_ON_MISSING_BINARY"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "u.toml",
                project_config_path=tmp_path / "p.toml",
                env={"HARNESS_SANDBOX_ON_MISSING_BINARY": "skip"},
                catalog_cache_dir=tmp_path / "cache",
            )

    def test_cli_sandbox_toggle_flags(self) -> None:
        parser = _build_parser()
        assert parser.parse_args([]).sandbox is None
        assert parser.parse_args(["--sandbox"]).sandbox is True
        assert parser.parse_args(["--no-sandbox"]).sandbox is False

    def test_sandbox_spec_from_config_expands_paths(self, tmp_path: Path) -> None:
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=_write_toml(
                tmp_path / "u.toml",
                '[sandbox]\nenabled = true\nwritable_paths = ["~/cache", ".build"]\n',
            ),
            project_config_path=tmp_path / "p.toml",
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        spec = sandbox_spec_from_config(cfg)
        assert spec.enabled is True
        assert spec.writable_paths[0] == Path("~/cache").expanduser()
        assert spec.writable_paths[1] == Path(".build")


class TestSandboxBuilders:
    def test_seatbelt_profile_default_and_network_toggle(self, tmp_path: Path) -> None:
        ws = tmp_path / 'repo "quoted"'
        extra = tmp_path / "extra_rw"
        profile = build_seatbelt_profile(
            ws,
            allow_network=False,
            writable_paths=(extra, Path("rel_dir")),
        )
        assert "(version 1)" in profile
        assert "(deny file-write*)" in profile
        assert "(deny network*)" in profile
        assert '(subpath "/tmp")' in profile
        assert '\\"quoted\\"' in profile
        assert f'(subpath "{extra.resolve()}")' in profile
        expected_rel = str((ws / "rel_dir").resolve()).replace('"', '\\"')
        assert f'(subpath "{expected_rel}")' in profile

        net_profile = build_seatbelt_profile(ws, allow_network=True)
        assert "(deny network*)" not in net_profile

    def test_seatbelt_profile_rejects_control_chars(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="control character"):
            build_seatbelt_profile(tmp_path / "bad\nname")

    def test_bwrap_args_default_network_and_writable_paths(self, tmp_path: Path) -> None:
        ws = tmp_path / "repo"
        ws.mkdir()
        cwd = ws / "sub"
        cwd.mkdir()
        extra = tmp_path / "extra"
        extra.mkdir()
        missing = tmp_path / "missing"

        argv = build_bwrap_args(
            "echo hi",
            ws,
            cwd,
            binary="/usr/bin/bwrap",
            allow_network=False,
            writable_paths=(extra, missing),
        )
        assert argv[:7] == ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc"]
        assert ["--bind", str(Path("/tmp").resolve()), "/tmp"] == argv[
            argv.index("--bind") : argv.index("--bind") + 3
        ]
        assert str(ws.resolve()) in argv
        assert str(extra.resolve()) in argv
        assert str(missing.resolve()) not in argv
        assert "--unshare-net" in argv
        assert "--new-session" not in argv
        assert "--die-with-parent" in argv
        assert argv[-4:] == ["--", "/bin/sh", "-c", "echo hi"]

        net_argv = build_bwrap_args("curl x", ws, cwd, allow_network=True)
        assert "--unshare-net" not in net_argv

    def test_build_sandbox_env_redirects_external_tmpdir(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        # Use a path outside /tmp because pytest's tmp_path lives under /tmp on Linux CI.
        outside = Path("/nonexistent-host-tmp")
        env = build_sandbox_env(ws, base_env={"TMPDIR": str(outside), "PATH": "/usr/bin"})
        assert env is not None
        assert env["TMPDIR"] == "/tmp"
        assert env["PATH"] == "/usr/bin"

        inside_env = build_sandbox_env(ws, base_env={"TMPDIR": str(ws)})
        assert inside_env is None

        tmp_env = build_sandbox_env(ws, base_env={"TMPDIR": "/tmp"})
        assert tmp_env is None

    def test_resolve_and_missing_binary_handling(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert resolve_sandbox_binary(
            platform="darwin", which=lambda _: "/usr/bin/sandbox-exec"
        ) == (
            "/usr/bin/sandbox-exec",
            "sandbox-exec",
        )
        assert resolve_sandbox_binary(platform="linux", which=lambda _: "/usr/bin/bwrap") == (
            "/usr/bin/bwrap",
            "bwrap",
        )
        assert resolve_sandbox_binary(platform="win32", which=lambda _: "x") == (
            None,
            "unsupported",
        )

        spec_err = SandboxSpec(enabled=True, on_missing_binary="error")
        res_err = prepare_sandbox_execution(
            "echo hi", tmp_path, tmp_path, spec_err, platform="linux", which=lambda _: None
        )
        assert res_err.argv is None
        assert res_err.error is not None
        assert "bwrap" in res_err.error

        spec_warn = SandboxSpec(enabled=True, on_missing_binary="warn")
        with caplog.at_level("WARNING"):
            res_warn = prepare_sandbox_execution(
                "echo hi", tmp_path, tmp_path, spec_warn, platform="darwin", which=lambda _: None
            )
        assert res_warn.argv is None
        assert res_warn.error is None
        assert res_warn.warning is not None
        assert "sandbox-exec" in res_warn.warning
        assert "unsandboxed" in caplog.text


class TestBashToolSandboxing:
    def test_disabled_runs_unsandboxed_shell(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=False))
        res = asyncio.run(tool.execute({"command": "echo plain"}, ctx))
        assert res.strip() == "plain"

    def test_invalid_unsandboxed_arg_rejected(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=True))
        res = asyncio.run(tool.execute({"command": "echo hi", "unsandboxed": "yes"}, ctx))
        assert "unsandboxed must be a boolean" in res

    def test_enabled_wraps_command_via_exec_process(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(
            workspace_root=tmp_path,
            sandbox=SandboxSpec(enabled=True, allow_network=False),
        )
        fake_result = ShellExecutionResult(stdout="ok\n", stderr="", returncode=0)
        with (
            patch(
                "the_harness.tools._sandbox.shutil.which",
                return_value="/usr/bin/sandbox-exec",
            ),
            patch("the_harness.tools._sandbox.sys.platform", "darwin"),
            patch(
                "the_harness.tools.bash.run_exec_process",
                new_callable=AsyncMock,
                return_value=fake_result,
            ) as mock_exec,
        ):
            out = asyncio.run(tool.execute({"command": "echo ok"}, ctx))

        assert out.strip() == "ok"
        mock_exec.assert_awaited_once()
        argv = mock_exec.call_args.args[0]
        assert argv[0] == "/usr/bin/sandbox-exec"
        assert argv[1] == "-p"
        assert argv[-3:] == ("/bin/sh", "-c", "echo ok")

    def test_unsandboxed_flag_bypasses_wrapper(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=True))
        fake_result = ShellExecutionResult(stdout="raw\n", stderr="", returncode=0)
        with (
            patch(
                "the_harness.tools.bash.run_shell_process",
                new_callable=AsyncMock,
                return_value=fake_result,
            ) as mock_shell,
            patch("the_harness.tools.bash.run_exec_process", new_callable=AsyncMock) as mock_exec,
        ):
            out = asyncio.run(tool.execute({"command": "echo raw", "unsandboxed": True}, ctx))

        assert out.strip() == "raw"
        mock_shell.assert_awaited_once()
        mock_exec.assert_not_awaited()

    def test_missing_binary_error_blocks_execution(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(
            workspace_root=tmp_path,
            sandbox=SandboxSpec(enabled=True, on_missing_binary="error"),
        )
        sentinel = tmp_path / "ran.txt"
        with patch("the_harness.tools._sandbox.shutil.which", return_value=None):
            out = asyncio.run(tool.execute({"command": f"touch {sentinel}"}, ctx))

        assert out.startswith("Error:")
        assert not sentinel.exists()

    def test_bwrap_args_rejects_filesystem_root_writable_path(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="filesystem root"):
            build_bwrap_args("echo hi", tmp_path, tmp_path, writable_paths=(Path("/"),))

    def test_missing_binary_warn_runs_with_warning_banner(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(
            workspace_root=tmp_path,
            sandbox=SandboxSpec(enabled=True, on_missing_binary="warn"),
        )
        with patch("the_harness.tools._sandbox.shutil.which", return_value=None):
            out = asyncio.run(tool.execute({"command": "echo ran"}, ctx))

        assert "[Warning: OS sandbox unavailable" in out
        assert "ran" in out
        assert classify_execution_result("Bash", out) == (False, "success")

        with patch("the_harness.tools._sandbox.shutil.which", return_value=None):
            fail_out = asyncio.run(tool.execute({"command": "echo fail >&2; exit 2"}, ctx))

        assert "[Warning: OS sandbox unavailable" in fail_out
        assert "Command exited with code 2" in fail_out
        assert classify_execution_result("Bash", fail_out) == (False, "error")

        with patch("the_harness.tools._sandbox.shutil.which", return_value=None):
            silent_fail = asyncio.run(tool.execute({"command": "exit 1"}, ctx))

        assert "[Warning: OS sandbox unavailable" in silent_fail
        assert classify_execution_result("Bash", silent_fail) == (False, "error")

    def test_background_bash_uses_sandbox_argv(self, tmp_path: Path) -> None:
        manager = BackgroundTaskManager()
        tool = BashTool()
        ctx = ToolContext(
            workspace_root=tmp_path,
            background_tasks=manager,
            sandbox=SandboxSpec(enabled=True),
        )
        fake_info = type(
            "Info", (), {"task_id": "bg-1", "pid": 123, "status": "running", "command": "echo bg"}
        )()
        with (
            patch("the_harness.tools._sandbox.shutil.which", return_value="/usr/bin/bwrap"),
            patch("the_harness.tools._sandbox.sys.platform", "linux"),
            patch.object(
                manager, "start", new_callable=AsyncMock, return_value=fake_info
            ) as mock_start,
        ):
            out = asyncio.run(tool.execute({"command": "echo bg", "run_in_background": True}, ctx))

        assert "Started background task bg-1" in out
        mock_start.assert_awaited_once()
        argv = mock_start.call_args.kwargs["argv"]
        assert argv is not None
        assert argv[0] == "/usr/bin/bwrap"
        assert "--unshare-net" in argv

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt integration test")
    def test_real_seatbelt_blocks_outside_write(self, tmp_path: Path) -> None:
        probe = subprocess.run(
            ["sandbox-exec", "-p", "(version 1) (allow default)", "/bin/sh", "-c", "true"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            pytest.skip(f"Nested sandbox-exec unavailable: {probe.stderr.strip()}")

        ws = tmp_path / "workspace"
        ws.mkdir()
        outside = tmp_path / "outside.txt"
        inside = ws / "inside.txt"
        tool = BashTool()
        ctx = ToolContext(
            workspace_root=ws,
            sandbox=SandboxSpec(enabled=True, allow_network=False),
        )

        ok_out = asyncio.run(tool.execute({"command": f"echo hi > {inside}"}, ctx))
        assert not ok_out.startswith("Command exited"), ok_out
        assert inside.read_text(encoding="utf-8").strip() == "hi"

        blocked_out = asyncio.run(tool.execute({"command": f"echo no > {outside}"}, ctx))
        assert "Command exited with code" in blocked_out
        assert not outside.exists()


class TestSandboxEscalationPermissions:
    def test_unsandboxed_requires_per_call_approval_even_in_auto_and_allow_rules(
        self, tmp_path: Path
    ) -> None:
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=True))
        policy = PermissionPolicy(
            mode=PermissionMode.auto,
            rules=PermissionRules(allow_commands=("echo",), allow_tools=("Bash",)),
        )
        policy.record_session_grant("Bash:echo")

        ev = policy.evaluate(tool, {"command": "echo hi", "unsandboxed": True}, ctx)
        assert ev.action == "ask"
        assert ev.is_sandbox_escalation is True
        assert ev.allow_session_allowed is False
        assert ev.session_scope is None
        assert "sandbox" in ev.reason.lower()

        sandboxed_ev = policy.evaluate(tool, {"command": "echo hi"}, ctx)
        assert sandboxed_ev.action == "allow"
        assert sandboxed_ev.is_sandbox_escalation is False

        disabled_ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=False))
        disabled_ev = policy.evaluate(
            tool, {"command": "echo hi", "unsandboxed": True}, disabled_ctx
        )
        assert disabled_ev.action == "allow"
        assert disabled_ev.is_sandbox_escalation is False

    def test_deny_rules_and_plan_mode_still_win_over_escalation(self, tmp_path: Path) -> None:
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=True))

        deny_policy = PermissionPolicy(
            mode=PermissionMode.auto,
            rules=PermissionRules(deny_commands=("rm -rf",)),
        )
        denied = deny_policy.evaluate(tool, {"command": "rm -rf foo", "unsandboxed": True}, ctx)
        assert denied.action == "deny"

        plan_policy = PermissionPolicy(mode=PermissionMode.plan)
        plan_denied = plan_policy.evaluate(tool, {"command": "echo hi", "unsandboxed": True}, ctx)
        assert plan_denied.action == "deny"

    def test_sensitive_cwd_preserves_sandbox_escalation_flag_and_reason(
        self, tmp_path: Path
    ) -> None:
        env_path = tmp_path / ".env"
        tool = BashTool()
        ctx = ToolContext(workspace_root=tmp_path, sandbox=SandboxSpec(enabled=True))
        policy = PermissionPolicy(mode=PermissionMode.auto)

        ev = policy.evaluate(
            tool, {"command": "ls", "cwd": str(env_path), "unsandboxed": True}, ctx
        )
        assert ev.action == "ask"
        assert ev.is_sensitive is True
        assert ev.is_sandbox_escalation is True
        assert ev.is_external is True
        assert ev.allow_session_allowed is False
        assert "outside the OS sandbox" in ev.reason

    def test_approval_prompt_labels_sandbox_escalation_without_session_grant(self) -> None:
        req = ApprovalRequest(
            tool_call_id="tc-1",
            tool_name="Bash",
            arguments=json.dumps({"command": "echo hi", "unsandboxed": True}),
            parsed_args={"command": "echo hi", "unsandboxed": True},
            risk_tier="execute",
            mode=PermissionMode.auto,
            reason="Bash requested execution outside the OS sandbox (unsandboxed=true)",
            is_external=True,
            is_sandbox_escalation=True,
            allow_session_allowed=False,
            session_scope=None,
        )

        async def _check() -> None:
            prompt = ApprovalPrompt(req)
            app = _PromptHost(prompt)
            async with app.run_test():
                assert "sandbox escalation" in prompt._format_header()
                assert prompt._options == ("allow_once", "deny", "feedback")

        asyncio.run(_check())

    def test_headless_loop_fails_closed_on_sandbox_escalation(self, tmp_path: Path) -> None:
        sentinel = tmp_path / "escalated.txt"
        client = _FakeClient(
            [
                [
                    _FakeChunk(
                        tool_calls=[
                            _make_tool_call_delta(
                                0,
                                "tc-1",
                                "Bash",
                                {"command": f"touch {sentinel}", "unsandboxed": True},
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_FakeChunk(content="denied", finish_reason="stop")],
            ]
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "u.toml",
            project_config_path=tmp_path / "p.toml",
            env={},
            cli_overrides={"sandbox": True},
            catalog_cache_dir=tmp_path / "cache",
        )
        registry = ToolRegistry([BashTool()])
        ctx = ToolContext(
            workspace_root=tmp_path,
            sandbox=sandbox_spec_from_config(config),
        )
        policy = PermissionPolicy(mode=PermissionMode.auto, approval_callback=None)
        loop = AgentLoop(
            config=config,
            registry=registry,
            ctx=ctx,
            client=client,  # type: ignore[arg-type]
            permission_policy=policy,
        )
        session = session_from_raw_messages([{"role": "user", "content": "run"}], tmp_path)

        async def _run() -> list[object]:
            return [event async for event in loop.run(session)]

        events = asyncio.run(_run())
        assert not sentinel.exists()
        approvals = [e for e in events if isinstance(e, ApprovalRequired)]
        assert len(approvals) == 1
        assert approvals[0].is_sandbox_escalation is True
        assert approvals[0].allow_session_allowed is False
        results = [e for e in events if isinstance(e, ToolCallResult)]
        assert len(results) == 1
        assert results[0].status == "denied"
        assert "no approval handler" in results[0].result

    def test_approved_escalation_executes_once_and_does_not_cache(self, tmp_path: Path) -> None:
        seen_requests: list[ApprovalRequest] = []

        async def _approve_once(req: ApprovalRequest) -> ApprovalDecision:
            seen_requests.append(req)
            return ApprovalDecision.allow_session()

        client = _FakeClient(
            [
                [
                    _FakeChunk(
                        tool_calls=[
                            _make_tool_call_delta(
                                0, "tc-1", "Bash", {"command": "echo first", "unsandboxed": True}
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [
                    _FakeChunk(
                        tool_calls=[
                            _make_tool_call_delta(
                                0, "tc-2", "Bash", {"command": "echo second", "unsandboxed": True}
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_FakeChunk(content="done", finish_reason="stop")],
            ]
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "u.toml",
            project_config_path=tmp_path / "p.toml",
            env={},
            cli_overrides={"sandbox": True},
            catalog_cache_dir=tmp_path / "cache",
        )
        ctx = ToolContext(workspace_root=tmp_path, sandbox=sandbox_spec_from_config(config))
        policy = PermissionPolicy(mode=PermissionMode.auto, approval_callback=_approve_once)
        loop = AgentLoop(
            config=config,
            registry=ToolRegistry([BashTool()]),
            ctx=ctx,
            client=client,  # type: ignore[arg-type]
            permission_policy=policy,
        )
        session = session_from_raw_messages([{"role": "user", "content": "run"}], tmp_path)

        async def _run() -> list[object]:
            return [event async for event in loop.run(session)]

        events = asyncio.run(_run())
        assert len(seen_requests) == 2
        assert all(req.is_sandbox_escalation for req in seen_requests)
        results = [e for e in events if isinstance(e, ToolCallResult)]
        assert [r.result.strip() for r in results] == ["first", "second"]
