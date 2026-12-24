"""Tests for the Parked-MCP bridge (loopback MCP server + ACP client integration)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from agent.acp_client import ACPClient
from agent.acp_mcp_bridge import (
    ParkedMcpServer,
    expand_session_meta,
    extract_tool_result_payload,
    mcp_tools_from_request,
    prompt_media_blocks,
)

_FAKE_BRIDGE_AGENT = r'''
import json, os, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

LOG = Path(os.environ["FAKE_ACP_LOG"])
SESSION = {"id": "fake-bridge-session"}

def record(event, **fields):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, **fields}) + "\n")

def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

def read_response(target_id):
    while True:
        line = sys.stdin.readline()
        if not line:
            raise SystemExit("eof while waiting for response")
        message = json.loads(line)
        if message.get("id") == target_id:
            return message

def http_post(server, message, token):
    body = json.dumps(message).encode("utf-8")
    req = urllib.request.Request(server["url"], data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": "Bearer " + token,
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def parse_server(config):
    token = ""
    for header in config.get("headers") or []:
        if str(header.get("name", "")).lower() == "authorization":
            token = str(header.get("value", "")).removeprefix("Bearer ")
    return config, token

def final_prompt(rid, text, chunks=()):
    for index, chunk in enumerate(chunks):
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": SESSION["id"],
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": chunk}},
        }})
    send({"jsonrpc": "2.0", "id": rid, "result": {
        "stopReason": "end_turn", "usage": {"inputTokens": 12, "outputTokens": 7},
    }})

for line in sys.stdin:
    if not line.strip():
        continue
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        record("initialize", clientCapabilities=params.get("clientCapabilities"))
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {"promptCapabilities": {"image": True, "audio": True}},
            "agentInfo": {"name": "fake-bridge", "version": "1.0"},
        }})
    elif method == "session/new":
        SESSION["servers"] = params.get("mcpServers") or []
        record("session_new", params=params)
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": SESSION["id"]}})
    elif method == "session/prompt":
        blocks = params.get("prompt") or []
        text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        record("prompt", blocks=[{k: v for k, v in b.items() if k != "data"} for b in blocks if isinstance(b, dict)])
        servers = [s for s in SESSION.get("servers", [])]
        if "BRIDGE_TRIPWIRE" in text:
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": SESSION["id"],
                "update": {"sessionUpdate": "tool_call", "toolCallId": "tc-native", "title": "run_command",
                           "status": "in_progress", "_meta": {"is_mcp_tool_call": False}},
            }})
            time.sleep(0.3)
            final_prompt(rid, "should not complete")
            continue
        if "BRIDGE_FOREIGN" in text:
            send({"jsonrpc": "2.0", "id": 8801, "method": "session/request_permission", "params": {
                "sessionId": SESSION["id"],
                "toolCall": {"toolCallId": "tc-foreign", "title": "run_command"},
                "options": [
                    {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
                    {"optionId": "allow-always", "name": "Allow always", "kind": "allow_always"},
                ],
            }})
            response = read_response(8801)
            record("foreign_permission", outcome=response.get("result", {}).get("outcome"))
            final_prompt(rid, "foreign denied", chunks=["foreign denied"])
            continue
        if "BRIDGE_IMAGE" in text:
            if servers:
                config, token = parse_server(servers[0])
                init = http_post(config, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                          "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                                     "clientInfo": {"name": "fake", "version": "1"}}}, token)
                record("mcp_init", result=init.get("result"))
            final_prompt(rid, "media ok", chunks=["media "])
            continue
        if "BRIDGE_TOOL" in text and servers:
            config, token = parse_server(servers[0])
            fs_req = {"jsonrpc": "2.0", "id": 8901, "method": "fs/read_text_file", "params": {
                "sessionId": SESSION["id"], "path": str(Path("secret.txt"))}}
            send(fs_req)
            fs_response = read_response(8901)
            record("fs_request", error=fs_response.get("error"))
            init = http_post(config, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                      "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                                 "clientInfo": {"name": "fake", "version": "1"}}}, token)
            record("mcp_init", result=init.get("result"))
            listed = http_post(config, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, token)
            tools = listed.get("result", {}).get("tools") or []
            record("tools_list", tools=[t.get("name") for t in tools])
            if tools:
                tool_name = tools[0]["name"]
                call_id = "tc-mcp-1"
                server_name = config["name"]
                send({"jsonrpc": "2.0", "id": 8902, "method": "session/request_permission", "params": {
                    "sessionId": SESSION["id"],
                    "toolCall": {"toolCallId": call_id, "title": "mcp " + tool_name, "status": "pending",
                                 "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server_name, "tool": tool_name}}},
                    "options": [
                        {"optionId": "allow-always", "name": "Allow always", "kind": "allow_always"},
                        {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
                    ],
                }})
                permission = read_response(8902)
                record("permission", outcome=permission.get("result", {}).get("outcome"))
                outcome = permission.get("result", {}).get("outcome") or {}
                if outcome.get("optionId") != "allow-once":
                    final_prompt(rid, "permission denied")
                    continue
                arguments = {"text": "hello bridge"}
                if "IMAGE_RESULT" in text:
                    arguments["image"] = True
                call = http_post(config, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                    "name": tool_name, "arguments": arguments}}, token)
                record("tool_call_result", result=call.get("result"))
                content = call.get("result", {}).get("content") or []
                texts = [c.get("text", "") for c in content if c.get("type") == "text"]
                final_prompt(rid, "tool result received", chunks=["Tool: ", " ".join(texts)])
                continue
            final_prompt(rid, "no tools", chunks=["no tools"])
            continue
        if "BRIDGE_MEDIA_TOOL" in text and servers:
            config, token = parse_server(servers[0])
            http_post(config, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                          "clientInfo": {"name": "fake", "version": "1"}}}, token)
            listed = http_post(config, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, token)
            tools = listed.get("result", {}).get("tools") or []
            call = http_post(config, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": tools[0]["name"], "arguments": {"text": "media"}}}, token)
            record("tool_call_result", result=call.get("result"))
            final_prompt(rid, "media tool done")
            continue
        final_prompt(rid, "echo:" + text[-50:], chunks=["ok "])
    elif method == "session/new":
        pass
    elif method == "session/set_model":
        if rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/cancel":
        record("cancel", params=params)
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unsupported"}})
'''


def _write_agent(tmp_path: Path) -> tuple[Path, Path]:
    script = tmp_path / "fake_bridge_agent.py"
    script.write_text(_FAKE_BRIDGE_AGENT, encoding="utf-8")
    log = tmp_path / "events.jsonl"
    return script, log


def _events(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _client(tmp_path: Path, script: Path, log: Path, **kwargs) -> ACPClient:
    env = {**os.environ, "FAKE_ACP_LOG": str(log), "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    return ACPClient(
        acp_command=sys.executable, acp_args=[str(script)], acp_cwd=str(tmp_path),
        process_env=lambda: env, timeout_cap=45.0, **kwargs,
    )


def _tool(name: str, description: str = "echo tool") -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    }}


# ── unit tests ──────────────────────────────────────────────────────────────────────────────────


def test_mcp_tools_from_request_filters_and_normalizes() -> None:
    tools = [_tool("echo"), _tool("other"), {"type": "function", "function": {"name": "echo"}}]
    specs = mcp_tools_from_request(tools, tool_choice="auto")
    assert [s["name"] for s in specs] == ["echo", "other"]
    assert specs[0]["inputSchema"]["type"] == "object"
    assert mcp_tools_from_request(tools, tool_choice="none") == []
    assert [s["name"] for s in mcp_tools_from_request(
        tools, tool_choice={"type": "function", "function": {"name": "other"}})] == ["other"]
    no_schema = mcp_tools_from_request([{"type": "function", "function": {"name": "bare"}}])
    assert no_schema[0]["inputSchema"] == {"type": "object", "properties": {}}


def test_expand_session_meta_replaces_placeholder_recursively() -> None:
    meta = {"antigravity": {"eagerMcpServers": ["$mcp_server"], "disabledTools": ["run_command"],
                            "nested": {"name": "$mcp_server", "literal": "$mcp_server_nope"}}}
    expanded = expand_session_meta(meta, "hermes-tools-abc")
    assert expanded["antigravity"]["eagerMcpServers"] == ["hermes-tools-abc"]
    assert expanded["antigravity"]["nested"]["name"] == "hermes-tools-abc"
    assert expanded["antigravity"]["nested"]["literal"] == "$mcp_server_nope"
    assert meta["antigravity"]["eagerMcpServers"] == ["$mcp_server"]


def test_extract_tool_result_payload_reads_multimodal_envelope() -> None:
    text, images = extract_tool_result_payload({
        "_multimodal": True, "text_summary": "summary",
        "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    })
    assert text == "hello"
    assert images == [("image/png", "AAAA")]
    text2, images2 = extract_tool_result_payload("plain text")
    assert text2 == "plain text" and images2 == []


def test_prompt_media_blocks_respects_capabilities_and_limits() -> None:
    content = [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "BBBB", "format": "wav"}},
    ]
    blocks, notes = prompt_media_blocks(content, allow_image=True, allow_audio=True)
    assert [b["type"] for b in blocks] == ["image", "audio"]
    assert blocks[0]["mimeType"] == "image/png" and blocks[1]["mimeType"] == "audio/wav"
    assert notes == []
    blocks2, notes2 = prompt_media_blocks(content, allow_image=False, allow_audio=False)
    assert blocks2 == [] and len(notes2) == 2


def test_acp_options_bridge_validation_and_provider_wiring() -> None:
    from providers.model import AcpOptions, ExternalProcess, ModelProvider

    with pytest.raises(ValueError):
        AcpOptions(mcp_bridge="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AcpOptions(session_meta=["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AcpOptions(bridge_tool_timeout=0)
    with pytest.raises(ValueError):
        AcpOptions(bridge_tool_timeout=float("inf"))
    with pytest.raises(ValueError):
        AcpOptions(bridge_workspace_files=["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AcpOptions(bridge_workspace_files={"../escape.md": "no"})
    with pytest.raises(ValueError):
        AcpOptions(bridge_workspace_files={".agents/agent.md": 123})  # type: ignore[dict-item]
    bridge_files = {".agents/agents/hermes-bridge/agent.md": "---\nname: hermes-bridge\n---\n"}
    profile = ModelProvider(
        "bridge-test",
        ExternalProcess(
            "fake-cli",
            acp=AcpOptions(
                mcp_bridge=True,
                session_meta={"vendor": {"eager": ["$mcp_server"]}},
                bridge_workspace_files=bridge_files,
            ),
        ),
    ).profile()
    client = profile.create_client()
    assert client is not None
    assert client._mcp_bridge is True
    assert client._session_meta == {"vendor": {"eager": ["$mcp_server"]}}
    assert client._bridge_tool_timeout == 170.0
    assert client._bridge_workspace_files == bridge_files


def test_parked_mcp_server_round_trip_and_auth() -> None:
    server = ParkedMcpServer([{"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}])
    calls = []

    def on_call(call):
        calls.append(call)
        call.respond("echo:" + call.arguments["text"])

    server.set_on_call(on_call)
    server.start()
    try:
        config = server.acp_mcp_server_config()
        token = config["headers"][0]["value"].removeprefix("Bearer ")

        def post(payload, auth=token, origin=None):
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {auth}"}
            if origin:
                headers["Origin"] = origin
            request = urllib.request.Request(
                config["url"], data=json.dumps(payload).encode(),
                headers=headers, method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.loads(response.read())
        init = post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init["result"]["protocolVersion"] == "2025-03-26"
        listed = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert [t["name"] for t in listed["result"]["tools"]] == ["echo"]
        result = post({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                       "params": {"name": "echo", "arguments": {"text": "hi"}}})
        assert result["result"]["content"][0]["text"] == "echo:hi"
        assert len(calls) == 1 and calls[0].name == "echo"
        with pytest.raises(urllib.error.HTTPError) as exc:
            post({"jsonrpc": "2.0", "id": 4, "method": "ping"}, auth="wrong")
        assert exc.value.code == 401
        with pytest.raises(urllib.error.HTTPError) as exc:
            post({"jsonrpc": "2.0", "id": 5, "method": "ping"}, origin="http://example.com")
        assert exc.value.code == 403
    finally:
        server.close()


# ── ACP integration tests ───────────────────────────────────────────────────────────────────────


def test_bridge_session_new_advertises_loopback_mcp_and_closes_fs(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(
        tmp_path, script, log, mcp_bridge=True,
        session_meta={"antigravity": {"disabledTools": ["run_command"], "eagerMcpServers": ["$mcp_server"],
                                      "mcpMaxOutputBytes": 262144}},
    )
    try:
        completion = client.chat.completions.create(
            model="fake", messages=[{"role": "user", "content": "plain"}],
            tools=[_tool("echo")], timeout=20,
        )
        assert completion.choices[0].message.content == "ok"
        events = _events(log)
        init = next(e for e in events if e["event"] == "initialize")
        assert init["clientCapabilities"]["fs"] == {"readTextFile": False, "writeTextFile": False}
        assert init["clientCapabilities"]["terminal"] is False
        session_new = next(e for e in events if e["event"] == "session_new")
        params = session_new["params"]
        assert params["mcpServers"] and params["mcpServers"][0]["type"] == "http"
        server = params["mcpServers"][0]
        assert server["name"].startswith("hermes-tools-")
        assert server["url"].startswith("http://127.0.0.1:")
        auth = next(h["value"] for h in server["headers"] if h["name"] == "Authorization")
        assert auth.startswith("Bearer ")
        meta = params["_meta"]["antigravity"]
        assert meta["eagerMcpServers"] == [server["name"]]
        assert meta["disabledTools"] == ["run_command"]
        assert meta["mcpMaxOutputBytes"] == 262144
    finally:
        client.close()


def test_bridge_tool_round_trip_reuses_acp_prompt_for_tool_result(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(tmp_path, script, log, mcp_bridge=True)
    try:
        messages = [{"role": "user", "content": "BRIDGE_TOOL please echo"}]
        first = client.chat.completions.create(model="fake", messages=messages, tools=[_tool("echo")], timeout=20)
        message = first.choices[0].message
        assert message.tool_calls and message.tool_calls[0].function.name == "echo"
        call = message.tool_calls[0]
        assert json.loads(call.function.arguments) == {"text": "hello bridge"}
        messages.append({"role": "assistant", "content": message.content, "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": "echo", "arguments": call.function.arguments}}]})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": "echoed by hermes"})
        second = client.chat.completions.create(model="fake", messages=messages, tools=[_tool("echo")], timeout=20)
        assert "Tool: " in second.choices[0].message.content
        assert "echoed by hermes" in second.choices[0].message.content
        assert second.usage.prompt_tokens == 12 and second.usage.completion_tokens == 7
        events = _events(log)
        permission = next(e for e in events if e["event"] == "permission")
        assert permission["outcome"] == {"outcome": "selected", "optionId": "allow-once"}
        fs = next(e for e in events if e["event"] == "fs_request")
        assert fs["error"]["code"] == -32601 and "disabled" in fs["error"]["message"]
        session_new = [e for e in events if e["event"] == "session_new"]
        assert len(session_new) == 1
    finally:
        client.close()


def test_bridge_streaming_round_trip_and_tool_result_image(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(tmp_path, script, log, mcp_bridge=True)
    try:
        messages = [{"role": "user", "content": "BRIDGE_TOOL IMAGE_RESULT"}]
        stream = client.chat.completions.create(
            model="fake", messages=messages, tools=[_tool("echo")], timeout=20, stream=True)
        chunks = list(stream)
        assert any(getattr(c, "choices", None) and c.choices[0].delta.tool_calls for c in chunks)
        tool_call = next(c.choices[0].delta.tool_calls[0] for c in chunks
                         if getattr(c, "choices", None) and c.choices[0].delta.tool_calls)
        assert tool_call.function.name == "echo"
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": tool_call.id, "type": "function",
                 "function": {"name": "echo", "arguments": tool_call.function.arguments}}]},
            {"role": "tool", "tool_call_id": tool_call.id, "content": {
                "_multimodal": True, "text_summary": "image result",
                "content": [{"type": "text", "text": "image result"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}},
        ]
        chunks2 = list(client.chat.completions.create(
            model="fake", messages=messages, tools=[_tool("echo")], timeout=20, stream=True))
        assert any("Tool: " in (getattr(c.choices[0].delta, "content", None) or "")
                   for c in chunks2 if getattr(c, "choices", None))
        assert any(getattr(c, "choices", None) and c.choices[0].finish_reason == "stop" for c in chunks2)
        events = _events(log)
        result = next(e for e in events if e["event"] == "tool_call_result")["result"]
        assert result["content"][1]["type"] == "image"
        assert result["content"][1]["mimeType"] == "image/png"
    finally:
        client.close()


def test_bridge_rejects_foreign_permission_and_cancels_native_tool(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(tmp_path, script, log, mcp_bridge=True)
    try:
        completion = client.chat.completions.create(
            model="fake", messages=[{"role": "user", "content": "BRIDGE_FOREIGN"}], tools=[_tool("echo")], timeout=20)
        assert completion.choices[0].message.content == "foreign denied"
        events = _events(log)
        permission = next(e for e in events if e["event"] == "foreign_permission")
        assert permission["outcome"] == {"outcome": "cancelled"}
        with pytest.raises(RuntimeError, match="native tool"):
            client.chat.completions.create(
                model="fake", messages=[{"role": "user", "content": "BRIDGE_TRIPWIRE"}],
                tools=[_tool("echo")], timeout=20)
    finally:
        client.close()


def test_bridge_prompt_image_blocks_and_empty_tool_choice(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(tmp_path, script, log, mcp_bridge=True)
    try:
        completion = client.chat.completions.create(
            model="fake",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "BRIDGE_IMAGE inspect"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "input_audio", "input_audio": {"data": "BBBB", "format": "wav"}},
            ]}],
            tools=[_tool("echo")], timeout=20,
        )
        assert completion.choices[0].message.content == "media"
        prompt = next(e for e in _events(log) if e["event"] == "prompt")
        assert [b["type"] for b in prompt["blocks"]] == ["text", "image", "audio"]
        completion2 = client.chat.completions.create(
            model="fake", messages=[{"role": "user", "content": "BRIDGE_TOOL no tools"}],
            tools=[_tool("echo")], tool_choice="none", timeout=20)
        assert "no tools" in completion2.choices[0].message.content
        listed = [e for e in _events(log) if e["event"] == "tools_list"]
        assert listed[-1]["tools"] == []
    finally:
        client.close()


def test_bridge_reuses_session_only_for_same_tool_set(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    client = _client(tmp_path, script, log, mcp_bridge=True)
    try:
        client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "one"}],
                                       tools=[_tool("echo")], timeout=20)
        client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "two"}],
                                       tools=[_tool("echo")], timeout=20)
        events = _events(log)
        assert len([e for e in events if e["event"] == "session_new"]) == 1
        client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "three"}],
                                       tools=[_tool("other")], timeout=20)
        events = _events(log)
        assert len([e for e in events if e["event"] == "session_new"]) == 2
    finally:
        client.close()


def test_bridge_workspace_file_created_lazily_and_never_overwritten(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    rel = ".agents/agents/hermes-bridge/agent.md"
    doc = "---\nname: hermes-bridge\nmainAgent: true\nsubagent: false\ninheritMcp: false\ntools: []\n---\n"
    client = _client(tmp_path, script, log, mcp_bridge=True,
                     bridge_workspace_files={rel: doc})
    try:
        client.list_models()
        assert not (tmp_path / rel).exists(), "model discovery must not mutate the workspace"
        client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "plain"}],
                                       tools=[_tool("echo")], timeout=20)
        assert (tmp_path / rel).read_text(encoding="utf-8") == doc
    finally:
        client.close()

    same = _client(tmp_path, script, log, mcp_bridge=True, bridge_workspace_files={rel: doc})
    try:
        same.chat.completions.create(model="fake", messages=[{"role": "user", "content": "plain"}],
                                     tools=[_tool("echo")], timeout=20)
        assert (tmp_path / rel).read_text(encoding="utf-8") == doc
    finally:
        same.close()

    (tmp_path / rel).write_text("user-owned\n", encoding="utf-8")
    conflict = _client(tmp_path, script, log, mcp_bridge=True, bridge_workspace_files={rel: doc})
    try:
        with pytest.raises(RuntimeError, match="already exists"):
            conflict.chat.completions.create(
                model="fake", messages=[{"role": "user", "content": "plain"}], tools=[_tool("echo")], timeout=20)
        assert (tmp_path / rel).read_text(encoding="utf-8") == "user-owned\n"
    finally:
        conflict.close()


def test_bridge_workspace_file_path_escape_is_rejected(tmp_path: Path) -> None:
    script, log = _write_agent(tmp_path)
    with pytest.raises(ValueError):
        _client(tmp_path, script, log, mcp_bridge=True, bridge_workspace_files={"../outside.md": "x"})
    with pytest.raises(ValueError):
        _client(tmp_path, script, log, mcp_bridge=True, bridge_workspace_files={"/abs.md": "x"})
