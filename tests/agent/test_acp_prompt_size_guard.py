"""Offline tests for AcpOptions.max_prompt_bytes and ACPPromptTooLargeError."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.acp_client import ACPClient, ACPPromptTooLargeError
from agent.conversation_compression_image_shrink import parse_payload_limit_bytes
from agent.error_classifier import FailoverReason, classify_api_error
from providers.base import ProviderProfile
from providers.model import AcpOptions


def test_acp_options_max_prompt_bytes_validation() -> None:
    assert AcpOptions().max_prompt_bytes is None
    assert AcpOptions(max_prompt_bytes=150_000).max_prompt_bytes == 150_000
    for bad in (0, -1, True, False, 1.5, "150000"):
        with pytest.raises(ValueError, match="max_prompt_bytes"):
            AcpOptions(max_prompt_bytes=bad)  # type: ignore[arg-type]


def test_acp_client_validates_max_prompt_bytes(tmp_path: Path) -> None:
    assert ACPClient(acp_cwd=str(tmp_path))._max_prompt_bytes is None
    assert ACPClient(acp_cwd=str(tmp_path), max_prompt_bytes=1024)._max_prompt_bytes == 1024
    for bad in (0, -10, True, 2.5):
        with pytest.raises(ValueError, match="max_prompt_bytes"):
            ACPClient(acp_cwd=str(tmp_path), max_prompt_bytes=bad)  # type: ignore[arg-type]


def test_provider_profile_forwards_max_prompt_bytes(tmp_path: Path) -> None:
    profile = ProviderProfile(
        name="acp-cap-test",
        display_name="ACP Cap Test",
        description="Test ACP profile forwarding max_prompt_bytes",
        auth_type="external_process",
        api_mode="chat_completions",
        base_url="acp://acp-cap-test",
        process_command="fake-cli",
        process_args=("acp",),
        use_builtin_acp=True,
        acp_options=AcpOptions(max_prompt_bytes=150_000),
    )
    client = profile.create_client(acp_cwd=str(tmp_path))
    assert isinstance(client, ACPClient)
    assert client._max_prompt_bytes == 150_000


def test_non_bridge_prompt_guard_counts_utf8_bytes_before_run(tmp_path: Path) -> None:
    client = ACPClient(acp_cwd=str(tmp_path), max_prompt_bytes=400)
    # 200 multi-byte euro signs = 600 UTF-8 bytes (> 400), even though len(str) < 400.
    msg = "\u20ac" * 200
    assert len(msg) < 400
    assert len(msg.encode("utf-8")) == 600
    with patch.object(client, "_run_prompt") as run_prompt:
        with pytest.raises(ACPPromptTooLargeError) as exc_info:
            client.chat.completions.create(
                model="fake",
                messages=[{"role": "user", "content": msg}],
            )
    run_prompt.assert_not_called()
    assert exc_info.value.max_prompt_bytes == 400
    assert exc_info.value.prompt_bytes > 400


def test_non_bridge_prompt_under_limit_proceeds(tmp_path: Path) -> None:
    client = ACPClient(acp_cwd=str(tmp_path), max_prompt_bytes=10_000)
    with patch.object(client, "_run_prompt", return_value=("ok", "")) as run_prompt:
        completion = client.chat.completions.create(
            model="fake",
            messages=[{"role": "user", "content": "hello"}],
        )
    run_prompt.assert_called_once()
    assert completion.choices[0].message.content == "ok"


def test_bridge_prompt_guard_prevents_spawn_when_oversized(tmp_path: Path) -> None:
    client = ACPClient(acp_cwd=str(tmp_path), mcp_bridge=True, max_prompt_bytes=300)
    with patch.object(client, "_acquire_bridge_session") as acquire:
        with pytest.raises(ACPPromptTooLargeError) as exc_info:
            client.chat.completions.create(
                model="fake",
                messages=[{"role": "user", "content": "x" * 500}],
            )
    acquire.assert_not_called()
    assert exc_info.value.prompt_bytes > 300
    assert exc_info.value.max_prompt_bytes == 300


def test_bridge_prompt_blocks_rechecks_after_media_notes(tmp_path: Path) -> None:
    # Make rendered text fit under limit while image-omission note pushes it over.
    from agent.acp_client import _format_messages_as_prompt

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "check"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }]
    rendered_len = len(_format_messages_as_prompt(messages, model="fake", tools=None, tool_choice=None, bridge_mode=True).encode("utf-8"))
    client = ACPClient(acp_cwd=str(tmp_path), mcp_bridge=True, max_prompt_bytes=rendered_len + 5)
    sess = SimpleNamespace(agent_capabilities={"promptCapabilities": {"image": False, "audio": False}})
    with pytest.raises(ACPPromptTooLargeError) as exc_info:
        client._bridge_prompt_blocks(sess, messages, "fake", None, None)
    assert exc_info.value.prompt_bytes > rendered_len + 5


def test_error_classifier_and_limit_parser_handle_acp_prompt_too_large() -> None:
    err = ACPPromptTooLargeError(prompt_bytes=162_000, max_prompt_bytes=150_000)
    classified = classify_api_error(
        err,
        provider="antigravity-acp",
        model="gemini-4-hydrogen",
        approx_tokens=40_000,
        context_length=200_000,
        num_messages=20,
    )
    assert classified.reason == FailoverReason.payload_too_large
    assert classified.should_compress is True
    assert parse_payload_limit_bytes(str(err)) == 150_000


def test_none_limit_preserves_unbounded_behavior(tmp_path: Path) -> None:
    client = ACPClient(acp_cwd=str(tmp_path), max_prompt_bytes=None)
    big = "a" * 200_000
    with patch.object(client, "_run_prompt", return_value=("ok", "")) as run_prompt:
        completion = client.chat.completions.create(
            model="fake",
            messages=[{"role": "user", "content": big}],
        )
    run_prompt.assert_called_once()
    assert completion.choices[0].message.content == "ok"
