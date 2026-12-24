"""SDK ACP bridge options must survive both plugin isolation modes."""

import json
import sys

import pytest

import providers
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.test_sdk_lifecycle import _forget_mirror, _model_package

_SERVER = r'''
import json, sys
state = {"init": None, "new": None}
def send(message):
    sys.stdout.write(json.dumps(message) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    msg = json.loads(line)
    method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if method == "initialize":
        state["init"] = params
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1, "agentCapabilities": {"promptCapabilities": {"image": True}},
            "agentInfo": {"name": "fake", "version": "1"}}})
    elif method == "session/new":
        state["new"] = params
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sdk-bridge-session"}})
    elif method == "session/prompt":
        text = json.dumps(state)
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "sdk-bridge-session",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unsupported"}})
'''

_SOURCE = f"""
from hermes_sdk import Plugin
from hermes_sdk.models import AcpOptions, ExternalProcess, ModelProvider
plugin = Plugin()
options = AcpOptions(
    mcp_bridge=True,
    session_meta={{"vendor": {{"eagerMcpServers": ["$mcp_server"], "disabledTools": ["run_command"]}}}},
    bridge_tool_timeout=33.0,
)
plugin.provider(ModelProvider("bridge-sdk", ExternalProcess({sys.executable!r}, args=("-c", {_SERVER!r}), acp=options)))
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_acp_bridge_options_survive_plugin_wire(tmp_path, monkeypatch, mode):
    _model_package(tmp_path, monkeypatch, mode, _SOURCE)
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("bridge-sdk")
            assert profile is not None, providers.plugin_load_errors()
            client = profile.create_client()
            assert client is not None
            try:
                assert client._mcp_bridge is True
                assert client._bridge_tool_timeout == 33.0
                completion = client.chat.completions.create(
                    model="bridge-sdk", messages=[{"role": "user", "content": "inspect"}], timeout=30)
                state = json.loads(completion.choices[0].message.content)
                assert state["init"]["clientCapabilities"]["fs"] == {"readTextFile": False, "writeTextFile": False}
                params = state["new"]
                server = params["mcpServers"][0]
                assert server["type"] == "http" and server["url"].startswith("http://127.0.0.1:")
                meta = params["_meta"]["vendor"]
                assert meta["eagerMcpServers"] == [server["name"]]
                assert meta["disabledTools"] == ["run_command"]
            finally:
                client.close()
        finally:
            _forget_mirror("bridge-sdk")
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
