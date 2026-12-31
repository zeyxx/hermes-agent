"""Offline tests for opt-in MCP embedded_resource image encoding in ACP bridge."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.acp_client import ACPClient
from agent.acp_mcp_bridge import ParkedCall, ParkedMcpServer, _tool_result
from providers.base import ProviderProfile
from providers.model import AcpOptions


def test_acp_options_bridge_image_encoding_validation() -> None:
    assert AcpOptions().bridge_image_encoding == "image"
    assert AcpOptions(bridge_image_encoding="embedded_resource").bridge_image_encoding == "embedded_resource"
    with pytest.raises(ValueError, match="bridge_image_encoding"):
        AcpOptions(bridge_image_encoding="resource_link")


def test_provider_profile_forwards_bridge_image_encoding(tmp_path: Path) -> None:
    profile = ProviderProfile(
        name="acp-embed-test",
        display_name="ACP Embed Test",
        description="Test ACP profile forwarding bridge_image_encoding",
        auth_type="external_process",
        api_mode="chat_completions",
        base_url="acp://acp-embed-test",
        process_command="fake-cli",
        process_args=("acp",),
        use_builtin_acp=True,
        acp_options=AcpOptions(mcp_bridge=True, bridge_image_encoding="embedded_resource"),
    )
    client = profile.create_client(acp_cwd=str(tmp_path))
    assert isinstance(client, ACPClient)
    assert client._bridge_image_encoding == "embedded_resource"


def test_tool_result_default_keeps_image_blocks() -> None:
    payload = _tool_result(
        7,
        "ok",
        images=[("image/png", "iVBORw0KGgo=")],
    )
    assert payload["result"]["content"] == [
        {"type": "text", "text": "ok"},
        {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="},
    ]


def test_tool_result_embedded_resource_encoding() -> None:
    payload = _tool_result(
        42,
        "read this",
        images=[("image/png", "iVBORw0KGgo="), ("image/jpeg", "/9j/4AAQ")],
        image_encoding="embedded_resource",
    )
    assert payload["result"]["content"] == [
        {"type": "text", "text": "read this"},
        {
            "type": "resource",
            "resource": {
                "uri": "hermes://tool-result/42/image-1.png",
                "mimeType": "image/png",
                "blob": "iVBORw0KGgo=",
            },
        },
        {
            "type": "resource",
            "resource": {
                "uri": "hermes://tool-result/42/image-2.jpg",
                "mimeType": "image/jpeg",
                "blob": "/9j/4AAQ",
            },
        },
    ]


def test_tool_result_and_server_reject_unknown_encoding() -> None:
    with pytest.raises(ValueError, match="image_encoding"):
        _tool_result(1, "x", image_encoding="invalid")
    with pytest.raises(ValueError, match="image_encoding"):
        ParkedMcpServer([], image_encoding="invalid")


def test_parked_mcp_server_rpc_uses_configured_encoding() -> None:
    tool_spec = {"name": "vision_analyze", "description": "test", "inputSchema": {"type": "object"}}

    def on_call(call: ParkedCall) -> None:
        call.respond("loaded", images=[("image/png", "AAAA")])

    srv = ParkedMcpServer([tool_spec], on_call=on_call, image_encoding="embedded_resource")
    resp = srv._rpc(9, "tools/call", {"name": "vision_analyze", "arguments": {}})
    assert resp["result"]["content"] == [
        {"type": "text", "text": "loaded"},
        {
            "type": "resource",
            "resource": {
                "uri": "hermes://tool-result/9/image-1.png",
                "mimeType": "image/png",
                "blob": "AAAA",
            },
        },
    ]
