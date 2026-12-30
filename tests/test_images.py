from __future__ import annotations

import asyncio
import base64
import shutil
import struct
import tempfile
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App
from textual.events import Paste
from textual.widgets import Static

from the_harness.config import (
    DEFAULT_MAX_IMAGE_BYTES,
    Config,
    ConfigError,
    ModelSpec,
    ProviderProfile,
    load_config,
)
from the_harness.harness import Harness
from the_harness.prompt import resolve_prompt_mentions
from the_harness.runtime import (
    UNSUPPORTED_VISION_CAUSE,
    AgentLoop,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    TurnComplete,
    TurnError,
    estimate_request_tokens,
    prepare_request_messages,
)
from the_harness.runtime.compaction_prompt import render_transcript
from the_harness.runtime.context_budget import (
    IMAGE_BLOCK_ESTIMATED_TOKENS,
    IMAGE_BLOCK_LOW_DETAIL_TOKENS,
    STALE_TOOL_IMAGE_STUB,
    ContextBudget,
)
from the_harness.session import (
    TOOL_IMAGE_MESSAGE_PREFIX,
    ImageBlock,
    Message,
    Session,
    SessionStore,
    is_tool_image_message,
    session_from_raw_messages,
    to_openai_messages,
)
from the_harness.session.index import extract_title
from the_harness.tools import ToolContext, build_default_registry
from the_harness.tools.read import ReadTool
from the_harness.tui.app import HarnessTuiApp
from the_harness.tui.clipboard import (
    ClipboardImageResult,
    load_workspace_image_attachment,
    parse_pasted_image_path,
)
from the_harness.tui.commands import execute_slash_command
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.hydration import hydrate_transcript
from the_harness.tui.widgets import TranscriptNotice, TranscriptView, UserMessage
from the_harness.utils.images import (
    ImageValidationError,
    load_image_bytes,
    load_image_file,
    sniff_image_mime,
    validate_image_data_uri,
)


def _make_png(rgb: tuple[int, int, int] = (255, 0, 0), *, width: int = 2, height: int = 2) -> bytes:
    row = b"\x00" + bytes(rgb) * width
    raw = row * height

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _make_jpeg() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def _make_gif() -> bytes:
    return b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\x00\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"


def _make_webp() -> bytes:
    payload = b"VP8 \x04\x00\x00\x00\x00\x00\x00\x00"
    return b"RIFF" + struct.pack("<I", 4 + len(payload)) + b"WEBP" + payload


def _make_config(
    *, supports_vision: bool = True, max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
) -> Config:
    profile = ProviderProfile(
        name="test",
        base_url="https://example.invalid/v1",
        default_model="test-model",
        api_key_env="TEST_API_KEY",
    )
    spec = ModelSpec(
        id="test-model",
        provider="test",
        context_window=32_000,
        supports_vision=supports_vision,
        supports_tools=True,
    )
    return Config(
        provider="test",
        model="test-model",
        base_url=profile.base_url,
        api_key_env="TEST_API_KEY",
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={"test": profile},
        models={"test:test-model": spec},
        max_image_bytes=max_image_bytes,
    )


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=None)


def _tool_call_delta(index: int, call_id: str, name: str, arguments: str) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _AsyncChunkStream:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __aiter__(self):
        self._iter = iter(self._items)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _FakeClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self.responses = list(responses)
        self.recorded_requests: list[list[dict[str, Any]]] = []
        self.api_key = "test-key"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> _AsyncChunkStream:
        self.recorded_requests.append(kwargs["messages"])
        return _AsyncChunkStream(self.responses.pop(0))


class TestImageValidationAndConfig:
    def test_sniff_and_load_supported_formats(self) -> None:
        for raw, expected in (
            (_make_png(), "image/png"),
            (_make_jpeg(), "image/jpeg"),
            (_make_gif(), "image/gif"),
            (_make_webp(), "image/webp"),
        ):
            assert sniff_image_mime(raw) == expected
            payload = load_image_bytes(raw, mime_type=expected, label="sample")
            assert payload.mime_type == expected
            assert payload.size_bytes == len(raw)
            assert payload.data_uri.startswith(f"data:{expected};base64,")
            mime, norm_b64, size = validate_image_data_uri(payload.data_uri)
            assert (mime, size) == (expected, len(raw))
            assert base64.b64decode(norm_b64) == raw

    def test_rejects_invalid_mime_spoofed_bytes_empty_and_oversized(self, tmp_path: Path) -> None:
        png = _make_png()
        with pytest.raises(ImageValidationError, match="empty"):
            load_image_bytes(b"")
        with pytest.raises(ImageValidationError, match="exceeds maximum"):
            load_image_bytes(png, max_bytes=len(png) - 1)
        with pytest.raises(ImageValidationError, match="Unsupported"):
            load_image_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'/>")
        with pytest.raises(ImageValidationError, match="MIME mismatch"):
            load_image_bytes(png, mime_type="image/jpeg")
        with pytest.raises(ImageValidationError, match="Unsupported image MIME"):
            validate_image_data_uri("data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=")
        with pytest.raises(ImageValidationError, match="Invalid base64"):
            validate_image_data_uri("data:image/png;base64,!!!not-base64!!!")
        with pytest.raises(ImageValidationError, match="valid base64 data URI"):
            validate_image_data_uri("https://example.com/image.png")

        spoofed = tmp_path / "fake.png"
        spoofed.write_bytes(b"not really a png")
        with pytest.raises(ImageValidationError, match="Unsupported or invalid"):
            load_image_file(spoofed)

        big = tmp_path / "big.png"
        big.write_bytes(png)
        with pytest.raises(ImageValidationError, match="exceeds maximum"):
            load_image_file(big, max_bytes=8)

    def test_max_image_bytes_config_layers_and_validation(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text("max_image_bytes = 2048\n", encoding="utf-8")
        project_cfg.write_text("max_image_bytes = 4096\n", encoding="utf-8")

        cfg = load_config(
            cwd=tmp_path, user_config_path=user_cfg, project_config_path=project_cfg, env={}
        )
        assert cfg.max_image_bytes == 4096

        env_cfg = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={"HARNESS_MAX_IMAGE_BYTES": "8192"},
        )
        assert env_cfg.max_image_bytes == 8192

        with pytest.raises(ConfigError, match="positive integer"):
            load_config(
                cwd=tmp_path,
                user_config_path=user_cfg,
                project_config_path=project_cfg,
                env={"HARNESS_MAX_IMAGE_BYTES": "0"},
            )


class TestSessionMultimodalAndPersistence:
    def test_text_only_message_to_dict_backwards_compatible(self) -> None:
        msg = Message(role="user", content="hello")
        data = msg.to_dict()
        assert "content_blocks" not in data
        replayed = Message.from_dict(data)
        assert replayed.content == "hello"
        assert replayed.content_blocks == ()
        assert not replayed.has_images

    def test_multimodal_projection_and_raw_round_trip(self) -> None:
        png = _make_png()
        payload = load_image_bytes(png, label="dot.png", detail="low")
        session = Session(workspace_root=Path("/tmp"))
        session.add_system_message("Be helpful.")
        session.add_user_message("What color?", content_blocks=(ImageBlock.from_payload(payload),))
        projected = to_openai_messages(session)
        assert projected[0] == {"role": "system", "content": "Be helpful."}
        user_content = projected[1]["content"]
        assert isinstance(user_content, list)
        assert user_content[0] == {"type": "text", "text": "What color?"}
        assert user_content[1]["type"] == "image_url"
        assert user_content[1]["image_url"]["url"] == payload.data_uri
        assert user_content[1]["image_url"]["detail"] == "low"

        rebuilt = session_from_raw_messages(projected, Path("/tmp"))
        assert rebuilt.messages[1].content == "What color?"
        assert len(rebuilt.messages[1].images) == 1
        assert rebuilt.messages[1].images[0].detail == "low"
        assert rebuilt.messages[1].images[0].data_base64 == payload.data_base64

    def test_tool_images_project_after_contiguous_tool_messages(self) -> None:
        payload = load_image_bytes(_make_png(), label="assets/pic.png")
        session = Session(workspace_root=Path("/tmp"))
        session.add_assistant_message(
            None,
            tool_calls=(),
        )
        session.add_tool_message(
            "call_1",
            "Image file: assets/pic.png",
            content_blocks=(ImageBlock.from_payload(payload),),
        )
        session.add_tool_message("call_2", "1\ttext line")

        projected = to_openai_messages(session)
        assert projected[1] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "Image file: assets/pic.png",
        }
        assert projected[2] == {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": "1\ttext line",
        }
        assert is_tool_image_message(projected[3])
        assert TOOL_IMAGE_MESSAGE_PREFIX in projected[3]["content"][0]["text"]
        assert projected[3]["content"][1]["type"] == "image_url"

    def test_jsonl_store_round_trip_and_image_only_title(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="shot.png")
        store = SessionStore(base_dir=tmp_path / "sessions")
        session = Session(workspace_root=tmp_path)
        session.add_user_message(None, content_blocks=(ImageBlock.from_payload(payload),))
        summary = store.save_session(session)
        assert "shot.png" in summary.title
        assert extract_title(session.messages) == payload.format_summary()

        loaded = store.load_session(tmp_path, session.id)
        assert len(loaded.messages) == 1
        assert loaded.messages[0].images[0].data_base64 == payload.data_base64
        assert loaded.messages[0].images[0].label == "shot.png"

    def test_context_budget_and_compaction_avoid_raw_base64(self) -> None:
        payload_hi = load_image_bytes(_make_png(width=40, height=40), label="hi.png")
        payload_lo = load_image_bytes(_make_png(width=2, height=2), label="lo.png", detail="low")
        assert len(payload_hi.data_base64) > 100
        hi_msg = {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": payload_hi.data_uri}}],
        }
        lo_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": payload_lo.data_uri, "detail": "low"}}
            ],
        }
        assert estimate_request_tokens([hi_msg]) == 3 + 4 + IMAGE_BLOCK_ESTIMATED_TOKENS
        assert estimate_request_tokens([lo_msg]) == 3 + 4 + IMAGE_BLOCK_LOW_DETAIL_TOKENS

        session = Session(workspace_root=Path("/tmp"))
        session.add_user_message("Describe", content_blocks=(ImageBlock.from_payload(payload_hi),))
        session.add_tool_message(
            "t1",
            "old image",
            content_blocks=(ImageBlock.from_payload(payload_hi),),
        )
        session.add_assistant_message("Seen old image")
        session.add_tool_message(
            "t2",
            "new image",
            content_blocks=(ImageBlock.from_payload(payload_hi),),
        )

        # Budget fits one active tool image + user image, but requires pruning stale tool image.
        budget = ContextBudget(context_window=3_000, safety_reserve=300)
        prepared = prepare_request_messages(session, budget=budget)
        assert prepared.pruned_count == 1
        assert prepared.messages[2]["content"] == STALE_TOOL_IMAGE_STUB
        assert is_tool_image_message(prepared.messages[-1])

        rendered = render_transcript(session.messages, max_chars=4_000)
        assert "[attached images:" in rendered
        assert payload_hi.data_base64 not in rendered

    def test_tool_image_followed_by_user_prompt_prunes_only_image(self) -> None:
        payload = load_image_bytes(_make_png(width=40, height=40), label="diag.png")
        session = Session(workspace_root=Path("/tmp"))
        session.add_assistant_message(None, tool_calls=())
        session.add_tool_message(
            "t1",
            "Image file: diag.png",
            content_blocks=(ImageBlock.from_payload(payload),),
        )
        session.add_user_message("keep this prompt verbatim")
        session.add_assistant_message("ok")

        projected = to_openai_messages(session)
        assert is_tool_image_message(projected[2])
        assert projected[3] == {"role": "user", "content": "keep this prompt verbatim"}
        merged = {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{TOOL_IMAGE_MESSAGE_PREFIX} diag.png"},
                {"type": "image_url", "image_url": {"url": payload.data_uri}},
                {"type": "text", "text": "keep this prompt"},
            ],
        }
        assert not is_tool_image_message(merged)

        budget = ContextBudget(context_window=400, safety_reserve=100)
        prepared = prepare_request_messages(session, budget=budget)
        assert prepared.pruned_count == 1
        assert prepared.messages[2]["content"] == STALE_TOOL_IMAGE_STUB
        assert prepared.messages[3] == {"role": "user", "content": "keep this prompt verbatim"}


class TestReadToolAndFileMentions:
    def test_read_tool_attaches_images_and_respects_vision_flag(self, tmp_path: Path) -> None:
        png_path = tmp_path / "icon.png"
        png_path.write_bytes(_make_png())
        bin_path = tmp_path / "raw.bin"
        bin_path.write_bytes(_make_png())

        vision_ctx = ToolContext(workspace_root=tmp_path, supports_vision=True)
        res = asyncio.run(ReadTool().execute({"file_path": "icon.png"}, vision_ctx))
        assert "Attached for visual inspection." in res
        assert len(vision_ctx.result_images) == 1
        assert vision_ctx.result_images[0].mime_type == "image/png"

        text_only_ctx = ToolContext(workspace_root=tmp_path, supports_vision=False)
        warn = asyncio.run(ReadTool().execute({"file_path": "icon.png"}, text_only_ctx))
        assert "does not support vision" in warn
        assert text_only_ctx.result_images == []

        bin_res = asyncio.run(ReadTool().execute({"file_path": "raw.bin"}, vision_ctx))
        assert bin_res.startswith("Binary file: raw.bin")
        assert len(vision_ctx.result_images) == 1

    def test_read_tool_rejects_oversized_and_corrupt_images(self, tmp_path: Path) -> None:
        png = _make_png()
        big = tmp_path / "big.png"
        big.write_bytes(png)
        small_ctx = ToolContext(workspace_root=tmp_path, supports_vision=True, max_image_bytes=8)
        assert "exceeds maximum" in asyncio.run(
            ReadTool().execute({"file_path": "big.png"}, small_ctx)
        )

        bad = tmp_path / "bad.jpg"
        bad.write_bytes(b"corrupt")
        ok_ctx = ToolContext(workspace_root=tmp_path, supports_vision=True)
        assert "Unsupported or invalid" in asyncio.run(
            ReadTool().execute({"file_path": "bad.jpg"}, ok_ctx)
        )

    def test_file_mentions_resolve_images_and_enforce_guardrails(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        (workspace / "pic.png").write_bytes(_make_png())
        (workspace / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (tmp_path / "outside.png").write_bytes(_make_png())

        resolved = resolve_prompt_mentions(
            "Check @pic.png @pic.png:1-2 @../outside.png @.env",
            workspace,
        )
        assert len(resolved.images) == 1
        assert resolved.images[0].label == "pic.png"
        reasons = [n.reason for n in resolved.notices]
        assert "line range not supported for image" in reasons
        assert "blocked path outside workspace" in reasons
        assert "blocked sensitive path" in reasons


class TestAgentLoopVisionIntegration:
    def test_text_only_model_rejects_image_session_without_api_call(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="a.png")
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Look", content_blocks=(ImageBlock.from_payload(payload),))
        client = _FakeClient([])
        loop = AgentLoop(
            config=_make_config(supports_vision=False),
            registry=build_default_registry(),
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
        )
        events = asyncio.run(_collect_events(loop, session))
        assert client.recorded_requests == []
        assert any(isinstance(e, TurnError) and e.cause == UNSUPPORTED_VISION_CAUSE for e in events)

    def test_switching_to_text_only_model_strips_historical_images(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="prev.png")
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Look at this", content_blocks=(ImageBlock.from_payload(payload),))
        session.add_assistant_message("It looks red.")
        session.add_user_message("Follow up in text only")

        client = _FakeClient([[_chunk(content="Sure, continuing.", finish_reason="stop")]])
        loop = AgentLoop(
            config=_make_config(supports_vision=False),
            registry=build_default_registry(),
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
        )
        events = asyncio.run(_collect_events(loop, session))
        assert any(isinstance(e, TurnComplete) and e.content == "Sure, continuing." for e in events)
        sent = client.recorded_requests[0]
        assert isinstance(sent[0]["content"], str)
        assert "Omitted image for text-only model" in sent[0]["content"]
        assert "prev.png" in sent[0]["content"]
        assert session.messages[0].has_images

    def test_model_switch_notice_warns_about_historical_images(self, tmp_path: Path) -> None:
        profile = ProviderProfile(
            name="test",
            base_url="https://example.invalid/v1",
            default_model="vision-model",
            api_key_env="TEST_API_KEY",
        )
        cfg = Config(
            provider="test",
            model="vision-model",
            base_url=profile.base_url,
            api_key_env="TEST_API_KEY",
            requires_api_key=False,
            request_timeout_seconds=30,
            providers={"test": profile},
            models={
                "test:vision-model": ModelSpec(
                    id="vision-model", provider="test", supports_vision=True
                ),
                "test:text-model": ModelSpec(
                    id="text-model", provider="test", supports_vision=False
                ),
            },
        )
        harness = Harness(config=cfg, workspace_root=tmp_path, client=_FakeClient([]))
        session = Session(workspace_root=tmp_path)
        payload = load_image_bytes(_make_png(), label="old.png")
        session.add_user_message("Old image", content_blocks=(ImageBlock.from_payload(payload),))
        result = execute_slash_command(
            "model",
            "test:text-model",
            harness=harness,
            session=session,
        )
        assert result.notice is not None
        assert "replaced with text placeholders" in result.notice

    def test_read_tool_image_round_trips_to_vision_model(self, tmp_path: Path) -> None:
        (tmp_path / "swatch.png").write_bytes(_make_png((0, 0, 255)))
        client = _FakeClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tool_call_delta(0, "c1", "Read", '{"file_path": "swatch.png"}')
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="It is blue.", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=_make_config(supports_vision=True),
            registry=build_default_registry(),
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        session = Session(workspace_root=tmp_path)
        session.add_user_message("What color is swatch.png?")
        events = asyncio.run(_collect_events(loop, session))
        assert any(isinstance(e, TurnComplete) and e.content == "It is blue." for e in events)
        assert any(isinstance(e, ToolCallResult) and not e.is_error for e in events)
        second_request = client.recorded_requests[1]
        assert any(is_tool_image_message(msg) for msg in second_request)

    def test_read_tool_external_image_blocked_by_permission_policy(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "secret.png"
        outside.write_bytes(_make_png())
        client = _FakeClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tool_call_delta(0, "c1", "Read", f'{{"file_path": "{outside}"}}')
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="Blocked.", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=_make_config(supports_vision=True),
            registry=build_default_registry(),
            ctx=ToolContext(workspace_root=workspace),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.plan),
        )
        session = Session(workspace_root=workspace)
        session.add_user_message("Inspect outside image")
        events = asyncio.run(_collect_events(loop, session))
        assert any(isinstance(e, ToolCallResult) and e.status == "denied" for e in events)
        assert not any(is_tool_image_message(msg) for msg in client.recorded_requests[1])


class TestTuiClipboardAndVisionFlow:
    def test_parse_and_load_pasted_image_paths(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        img = workspace / "my image.png"
        img.write_bytes(_make_png())
        outside = tmp_path / "outside.png"
        outside.write_bytes(_make_png())

        assert parse_pasted_image_path("'my image.png'") == Path("my image.png")
        assert parse_pasted_image_path("my\\ image.png") == Path("my image.png")
        assert parse_pasted_image_path(img.as_uri()) == img
        assert parse_pasted_image_path("README.md") is None

        ok = load_workspace_image_attachment(img, workspace)
        assert ok.image is not None
        assert ok.image.label == "my image.png"
        blocked = load_workspace_image_attachment(outside, workspace)
        assert blocked.image is None
        assert blocked.error is not None
        assert "outside workspace" in blocked.error

        missing = load_workspace_image_attachment(Path("create missing.png"), workspace)
        assert missing.image is None
        assert missing.error is None

    def test_temp_clipboard_image_allowed_and_sensitive_blocked(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        tmp_dir = Path(tempfile.gettempdir()).resolve()
        temp_png = tmp_dir / f"the-harness-test-clipboard-{tmp_path.name}.png"
        sensitive_png = tmp_dir / ".env.png"
        try:
            temp_png.write_bytes(_make_png())
            sensitive_png.write_bytes(_make_png())

            allowed = load_workspace_image_attachment(temp_png, workspace)
            assert allowed.image is not None
            assert allowed.image.label == temp_png.name

            blocked = load_workspace_image_attachment(sensitive_png, workspace)
            assert blocked.image is None
            assert blocked.error is not None
            assert "sensitive" in blocked.error

            client = _FakeClient([])
            harness = Harness(
                config=_make_config(supports_vision=True),
                workspace_root=workspace,
                client=client,
            )
            app = HarnessTuiApp(harness)

            async def _run() -> None:
                async with app.run_test() as pilot:
                    composer = app.query_one("#composer", PromptComposer)
                    prompt_input = app.query_one("#prompt-input", PromptInput)
                    app.post_message(Paste(str(temp_png)))
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert len(composer.attached_images) == 1
                    assert composer.attached_images[0].label == temp_png.name

                    app.post_message(Paste("create missing.png"))
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert prompt_input.text == "create missing.png"

            asyncio.run(_run())
        finally:
            temp_png.unlink(missing_ok=True)
            sensitive_png.unlink(missing_ok=True)

    def test_macos_screencapture_temp_image_allowed_and_others_blocked(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "outside.png"
        outside.write_bytes(_make_png())
        tmp_dir = Path(tempfile.gettempdir()).resolve()
        temp_items = tmp_dir / "TemporaryItems"
        temp_items_existed = temp_items.exists()
        temp_items.mkdir(exist_ok=True)
        screencap_dir = temp_items / f"NSIRD_screencaptureui_test_{tmp_path.name}"
        other_dir = temp_items / f"other_test_{tmp_path.name}"
        try:
            (screencap_dir / "nested").mkdir(parents=True)
            other_dir.mkdir(parents=True)
            screenshot = screencap_dir / "Screenshot 2026-12-30 at 16.21.13.png"
            sensitive = screencap_dir / ".env.png"
            symlink_escape = screencap_dir / "escape.png"
            other_img = other_dir / "other.png"
            nested_img = screencap_dir / "nested" / "nested.png"
            for path in (screenshot, sensitive, other_img, nested_img):
                path.write_bytes(_make_png())
            symlink_escape.symlink_to(outside)

            allowed = load_workspace_image_attachment(screenshot, workspace)
            assert allowed.image is not None
            assert allowed.image.label == screenshot.name
            if str(screenshot).startswith("/private/var/"):
                unlinked = Path(str(screenshot).removeprefix("/private"))
                assert load_workspace_image_attachment(unlinked, workspace).image is not None

            for blocked_path, expected in (
                (sensitive, "sensitive"),
                (symlink_escape, "outside workspace"),
                (other_img, "outside workspace"),
                (nested_img, "outside workspace"),
            ):
                result = load_workspace_image_attachment(blocked_path, workspace)
                assert result.image is None
                assert result.error is not None
                assert expected in result.error
        finally:
            shutil.rmtree(screencap_dir, ignore_errors=True)
            shutil.rmtree(other_dir, ignore_errors=True)
            if not temp_items_existed and temp_items.exists():
                temp_items.rmdir()

    def test_tui_pastes_macos_screencapture_temp_image(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        temp_items = Path(tempfile.gettempdir()).resolve() / "TemporaryItems"
        temp_items_existed = temp_items.exists()
        temp_items.mkdir(exist_ok=True)
        screencap_dir = temp_items / f"NSIRD_screencaptureui_tui_{tmp_path.name}"
        try:
            screencap_dir.mkdir(parents=True)
            screenshot = screencap_dir / "Screenshot 2026-12-30 at 16.21.13.png"
            screenshot.write_bytes(_make_png())
            harness = Harness(
                config=_make_config(supports_vision=True),
                workspace_root=workspace,
                client=_FakeClient([]),
            )
            app = HarnessTuiApp(harness)

            async def _run() -> None:
                async with app.run_test() as pilot:
                    composer = app.query_one("#composer", PromptComposer)
                    app.post_message(Paste(str(screenshot)))
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert len(composer.attached_images) == 1
                    assert composer.attached_images[0].label == screenshot.name

            asyncio.run(_run())
        finally:
            shutil.rmtree(screencap_dir, ignore_errors=True)
            if not temp_items_existed and temp_items.exists():
                temp_items.rmdir()

    def test_tui_clipboard_paste_submit_and_escape_clear(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="clipboard.png")
        client = _FakeClient([[_chunk(content="Red square", finish_reason="stop")]])
        harness = Harness(
            config=_make_config(supports_vision=True),
            workspace_root=tmp_path,
            client=client,
        )
        app = HarnessTuiApp(
            harness,
            clipboard_reader=lambda _max_bytes: ClipboardImageResult(image=payload),
        )

        async def _run() -> None:
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.action_paste()
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert len(composer.attached_images) == 1
                assert "clipboard.png" in str(composer.query_one("#attachment-bar", Static).content)

                await pilot.press("escape")
                await pilot.pause()
                assert not composer.has_attachments

                app.post_message(Paste(""))
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert len(composer.attached_images) == 1
                prompt_input.insert("Describe this")
                await pilot.press("enter")
                await pilot.pause()
                await pilot.pause()
                assert app.session is not None
                assert any(msg.has_images for msg in app.session.messages)
                sent_user = client.recorded_requests[0][-1]
                assert isinstance(sent_user["content"], list)
                assert sent_user["content"][1]["type"] == "image_url"

        asyncio.run(_run())

    def test_tui_warns_when_submitting_image_to_text_only_model(self, tmp_path: Path) -> None:
        (tmp_path / "shot.png").write_bytes(_make_png())
        client = _FakeClient([])
        harness = Harness(
            config=_make_config(supports_vision=False),
            workspace_root=tmp_path,
            client=client,
        )
        app = HarnessTuiApp(harness)

        async def _run() -> None:
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("Look at @shot.png ")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                await pilot.pause()
                assert client.recorded_requests == []
                notices = list(app.query(TranscriptNotice))
                assert any("does not support vision" in str(n.content) for n in notices)
                assert prompt_input.text == "Look at @shot.png"

                payload = load_image_bytes(_make_png(), label="staged.png")
                composer.attach_image(payload)
                prompt_input.load_text("Describe staged")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                await pilot.pause()
                assert client.recorded_requests == []
                assert prompt_input.text == "Describe staged"
                assert len(composer.attached_images) == 1
                assert composer.attached_images[0].label == "staged.png"

        asyncio.run(_run())

    def test_commands_and_shell_execute_with_staged_image(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="staged.png")
        client = _FakeClient([])
        harness = Harness(
            config=_make_config(supports_vision=True),
            workspace_root=tmp_path,
            client=client,
        )
        app = HarnessTuiApp(harness)

        async def _run() -> None:
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                composer.attach_image(payload)

                prompt_input.load_text("/help")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert client.recorded_requests == []
                assert len(composer.attached_images) == 1
                await pilot.press("escape")
                await pilot.pause()

                prompt_input.load_text("!echo hello")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert client.recorded_requests == []
                assert len(composer.attached_images) == 1

                prompt_input.load_text("/clear")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                await app.workers.wait_for_complete()
                assert not composer.has_attachments

        asyncio.run(_run())

    def test_slow_clipboard_reader_does_not_block_event_loop(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="slow.png")
        started = threading.Event()
        release = threading.Event()

        def _slow_reader(_max_bytes: int) -> ClipboardImageResult:
            started.set()
            release.wait(timeout=2.0)
            return ClipboardImageResult(image=payload)

        harness = Harness(
            config=_make_config(supports_vision=True),
            workspace_root=tmp_path,
            client=_FakeClient([]),
        )
        app = HarnessTuiApp(harness, clipboard_reader=_slow_reader)

        async def _run() -> None:
            async with app.run_test() as pilot:
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.action_paste()
                await pilot.pause()
                assert started.is_set()
                prompt_input.insert("typed while pasting")
                await pilot.pause()
                assert prompt_input.text == "typed while pasting"
                assert not composer.has_attachments
                release.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert len(composer.attached_images) == 1
                assert composer.attached_images[0].label == "slow.png"

        asyncio.run(_run())

    def test_hydration_displays_image_summaries(self, tmp_path: Path) -> None:
        payload = load_image_bytes(_make_png(), label="ui.png")
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Check", content_blocks=(ImageBlock.from_payload(payload),))

        class _Host(App[None]):
            def compose(self):
                yield TranscriptView(id="t")

        async def _run() -> None:
            host = _Host()
            async with host.run_test():
                transcript = host.query_one("#t", TranscriptView)
                await hydrate_transcript(transcript, session)
                msgs = list(transcript.query(UserMessage))
                assert len(msgs) == 1
                assert msgs[0].text == "Check"
                assert msgs[0].images == (payload.format_summary(),)

        asyncio.run(_run())


async def _collect_events(loop: AgentLoop, session: Session) -> list[Any]:
    return [event async for event in loop.run(session)]
