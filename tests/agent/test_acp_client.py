"""Contracts of the public ACP stdio client (``agent.acp_client.ACPClient``) and its deprecated alias."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.acp_client import ACPClient
from agent.provider_projection import splice_provider_projection

_REPO = Path(__file__).resolve().parents[2]

_CATALOG_SERVER = """import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1", "configOptions": [{"id": "model", "category": "model", "options": [
            {"value": "open-model"},
            {"value": "policy-blocked", "_meta": {"vendorPolicy": "off"}},
            {"value": "copilot-gated", "_meta": {"copilotEnablement": "disabled"}},
        ]}]}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "hello"}}}}), flush=True)
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


class _VendorClient(ACPClient):
    default_command = "vendor-agent"
    default_args = ("--acp",)
    command_env_vars = ("VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH")
    args_env_var = "VENDOR_ACP_ARGS"
    marker_base_url = "acp://vendor"
    placeholder_model = "vendor-acp"
    label = "Vendor ACP"

    def model_entry_disabled(self, entry):
        return (entry.get("_meta") or {}).get("vendorPolicy") == "off"

    def early_exit_error(self, stderr_text):
        return "vendor CLI too old: " + stderr_text if "legacy build" in stderr_text else None


def _server(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "fake_agent.py"
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


_USAGE_SERVER = """import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1"}
    elif method == "session/prompt":
        prompt = "\\n".join(part.get("text", "") for part in request["params"]["prompt"])
        if "usage-sequence" in prompt:
            used_values = [11, 23]
        elif "invalid-string" in prompt:
            used_values = ["23"]
        elif "invalid-bool" in prompt:
            used_values = [True]
        elif "invalid-negative" in prompt:
            used_values = [-1]
        elif "invalid-zero" in prompt:
            used_values = [0]
        elif "invalid-null" in prompt:
            used_values = [None]
        elif "stream-usage" in prompt:
            used_values = [29]
        elif "subclass-signature" in prompt:
            used_values = [41]
        elif "concurrent-A" in prompt:
            used_values = [31]
        elif "concurrent-B" in prompt:
            used_values = [67]
        else:
            used_values = []
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "s1", "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "hello"}}}}), flush=True)
        for used in used_values:
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "s1", "update": {"sessionUpdate": "usage_update", "used": used, "size": 100}}}), flush=True)
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


def _completion(client: ACPClient, prompt: str, *, stream: bool = False):
    return client.chat.completions.create(
        model="test-acp", messages=[{"role": "user", "content": prompt}], timeout=30, stream=stream)


def test_usage_update_sets_latest_prompt_usage(tmp_path):
    command, *args = _server(tmp_path, _USAGE_SERVER)
    completion = _completion(ACPClient(command=command, args=args, acp_cwd=str(tmp_path)), "usage-sequence")
    usage = completion.usage
    assert completion.choices[0].message.content == "hello"
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (23, 0, 23)
    assert usage.prompt_tokens_details.cached_tokens == 0


def test_usage_is_zero_when_agent_sends_no_usage_update(tmp_path):
    command, *args = _server(tmp_path, _USAGE_SERVER)
    completion = _completion(ACPClient(command=command, args=args, acp_cwd=str(tmp_path)), "no-usage")
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens, completion.usage.total_tokens) == (0, 0, 0)


@pytest.mark.parametrize("prompt", ["invalid-string", "invalid-bool", "invalid-negative", "invalid-zero", "invalid-null"])
def test_invalid_usage_update_values_are_ignored(tmp_path, prompt):
    command, *args = _server(tmp_path, _USAGE_SERVER)
    completion = _completion(ACPClient(command=command, args=args, acp_cwd=str(tmp_path)), prompt)
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens, completion.usage.total_tokens) == (0, 0, 0)


def test_stream_usage_update_is_returned_on_the_trailing_chunk(tmp_path):
    command, *args = _server(tmp_path, _USAGE_SERVER)
    chunks = _completion(ACPClient(command=command, args=args, acp_cwd=str(tmp_path)), "stream-usage", stream=True)
    assert chunks[-1].usage.prompt_tokens == 29
    assert chunks[-1].usage.completion_tokens == 0
    assert chunks[-1].usage.total_tokens == 29
    assert chunks[-1].usage.prompt_tokens_details.cached_tokens == 0


def test_legacy_subclass_hook_signatures_still_work(tmp_path):
    class LegacyHooksClient(ACPClient):
        message_kinds: list[str]
        prompt_result: tuple[str, str]

        def _handle_server_message(
            self, msg, *, process, cwd, text_parts, reasoning_parts, allow_file_requests=True,
        ):
            if msg.get("method") == "session/update":
                self.message_kinds.append((msg.get("params") or {}).get("update", {}).get("sessionUpdate"))
            return super()._handle_server_message(
                msg, process=process, cwd=cwd, text_parts=text_parts,
                reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
            )

        def _run_prompt(self, prompt_text, *, timeout_seconds, model=None):
            self.prompt_result = super()._run_prompt(prompt_text, timeout_seconds=timeout_seconds, model=model)
            return self.prompt_result

    command, *args = _server(tmp_path, _USAGE_SERVER)
    client = LegacyHooksClient(command=command, args=args, acp_cwd=str(tmp_path))
    client.message_kinds = []
    completion = _completion(client, "subclass-signature")
    assert completion.choices[0].message.content == "hello"
    assert client.message_kinds == ["agent_message_chunk", "usage_update"]
    assert client.prompt_result == ("hello", "")
    assert completion.usage.prompt_tokens == 41


def test_concurrent_requests_keep_usage_updates_separate(tmp_path):
    command, *args = _server(tmp_path, _USAGE_SERVER)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    start = threading.Barrier(2)

    def send(prompt):
        start.wait(timeout=10)
        completion = _completion(client, prompt)
        return completion.choices[0].message.content, completion.usage.prompt_tokens

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(send, "concurrent-A")
        second = executor.submit(send, "concurrent-B")
        first_result, second_result = first.result(timeout=40), second.result(timeout=40)

    assert first_result[0] == second_result[0] == "hello"
    # The base implementation returns two zeroes; when usage is reported, each
    # concurrent completion must carry its own request's value.
    assert (first_result[1], second_result[1]) == (31, 67)


def test_subclass_launch_fallback_reads_its_env_vars_in_order(monkeypatch, tmp_path):
    for name in ("VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH", "VENDOR_ACP_ARGS"):
        monkeypatch.delenv(name, raising=False)
    client = _VendorClient(acp_cwd=str(tmp_path))
    assert (client._acp_command, client._acp_args, client.base_url, client.api_key) == (
        "vendor-agent", ["--acp"], "acp://vendor", "vendor-acp")

    monkeypatch.setenv("VENDOR_CLI_PATH", "/opt/second")
    monkeypatch.setenv("VENDOR_ACP_COMMAND", "/opt/first")
    monkeypatch.setenv("VENDOR_ACP_ARGS", "--acp --stdio")
    client = _VendorClient(acp_cwd=str(tmp_path))
    assert (client._acp_command, client._acp_args) == ("/opt/first", ["--acp", "--stdio"])
    # Explicit command/args (what runtime resolution passes) always win over the fallback.
    assert _VendorClient(command="x", args=["y"], acp_cwd=str(tmp_path))._acp_args == ["y"]


def test_model_entry_disabled_hook_owns_vendor_filtering(tmp_path):
    command, *args = _server(tmp_path, _CATALOG_SERVER)
    generic = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    vendor = _VendorClient(command=command, args=args, acp_cwd=str(tmp_path))
    # The generic client applies no vendor _meta policy; the subclass hook does.
    assert generic.list_models(timeout_seconds=30) == ["open-model", "policy-blocked", "copilot-gated"]
    assert vendor.list_models(timeout_seconds=30) == ["open-model", "copilot-gated"]
    completion = vendor.chat.completions.create(model="vendor-acp", messages=[{"role": "user", "content": "hi"}], timeout=30)
    assert (completion.choices[0].message.content, completion.model) == ("hello", "vendor-acp")


_TOOL_SERVER = """import json, sys
for line in sys.stdin:
    req = json.loads(line)
    method = req.get("method")
    result = {"sessionId": "s1"} if method == "session/new" else {"protocolVersion": 1}
    if method == "session/prompt":
        for update in [
            {"sessionUpdate": "tool_call", "toolCallId": "a", "kind": "read", "title": "private path",
             "_meta": {"tool_name": "read_file"}, "status": "in_progress", "rawInput": {"path": "private input"}},
            {"sessionUpdate": "tool_call", "toolCallId": "b", "kind": "fetch", "title": "private URL",
             "name": "sk-proj-" + "a9" * 20},
            {"sessionUpdate": "tool_call_update", "toolCallId": "b", "status": "failed"},
            {"sessionUpdate": "tool_call_update", "toolCallId": "a", "status": "completed", "rawOutput": "private output"},
            {"sessionUpdate": "tool_call_update", "toolCallId": "a", "status": "completed"},
            {"sessionUpdate": "tool_call", "toolCallId": "c", "status": "pending", "title": "not executed"},
            {"sessionUpdate": "agent_message_chunk", "content": {"text": "done"}},
        ]:
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update",
                              "params": {"sessionId": "s1", "update": update}}), flush=True)
        result = {"stopReason": "end_turn"}
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
"""


@pytest.mark.parametrize("stream", [False, True])
def test_vendor_tool_updates_reach_history_without_requesting_local_execution(tmp_path, stream):
    """Regression for #168310. Partial and repeated ACP updates describe the same work."""
    command, *args = _server(tmp_path, _TOOL_SERVER)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    messages = [{"role": "user", "content": "inspect the project"}]
    response = client.chat.completions.create(messages=messages, stream=stream, timeout=30)
    choice = (response[0] if stream else response).choices[0]
    answer = choice.delta if stream else choice.message
    assert choice.finish_reason == "stop" and answer.content == "done" and not answer.tool_calls

    agent = SimpleNamespace(provider="test-acp", _iters_since_skill=0)
    assert splice_provider_projection(agent, response, messages) == 3
    assert agent._iters_since_skill == 1
    _, request, read, fetch = messages
    calls = request["tool_calls"]
    assert [call["function"]["name"] for call in calls] == ["acp_read_file", "acp_fetch"]
    assert [call["id"] for call in calls] == [read["tool_call_id"], fetch["tool_call_id"]]
    assert "completed" in read["content"] and "failed" in fetch["content"]
    history = json.dumps(messages)
    assert "private" not in history and "sk-proj-" not in history


def test_errors_carry_the_subclass_label_and_early_exit_hook(tmp_path):
    missing = _VendorClient(command=str(tmp_path / "absent"), args=["--stdio"], acp_cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match=r"Could not start Vendor ACP command .*VENDOR_ACP_COMMAND/VENDOR_CLI_PATH"):
        missing.chat.completions.create(messages=[{"role": "user", "content": "x"}], timeout=10)

    command, *args = _server(tmp_path, "import sys; print('legacy build 1.0', file=sys.stderr); sys.exit(3)")
    with pytest.raises(RuntimeError, match="vendor CLI too old: legacy build 1.0"):
        _VendorClient(command=command, args=args, acp_cwd=str(tmp_path)).list_models(timeout_seconds=30)
    with pytest.raises(RuntimeError, match="ACP process exited early: legacy build 1.0"):
        ACPClient(command=command, args=args, acp_cwd=str(tmp_path)).list_models(timeout_seconds=30)


def test_malformed_vendor_model_options_fall_back_to_the_session_default(tmp_path):
    body = _CATALOG_SERVER.replace('result = {"sessionId": "s1", "configOptions": [', 'result = {"sessionId": "s1", "configOptions": 5, "x": [')
    command, *args = _server(tmp_path, body)
    completion = _VendorClient(command=command, args=args, acp_cwd=str(tmp_path)).chat.completions.create(
        model="open-model", messages=[{"role": "user", "content": "hi"}], timeout=30)
    assert completion.choices[0].message.content == "hello"


_FROZEN_SUBCLASS_PLUGIN = '''
"""Frozen shape of an out-of-tree ACP provider built on the deprecated alias (kimchi-acp-provider)."""
import os
from providers import register_provider
from providers.base import ProviderProfile
from agent.copilot_acp_client import CopilotACPClient as _Base


class _Mixin:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if (self._acp_command or "") in ("", "copilot"):
            self._acp_command = os.environ["FROZEN_AGENT"]
            self._acp_args = [os.environ["FROZEN_SCRIPT"]]
        if self.base_url == "acp://copilot":
            self.base_url = "acp://frozen"

    def _handle_server_message(self, msg, *, process, cwd, text_parts, reasoning_parts, allow_file_requests=True):
        handled = super()._handle_server_message(msg, process=process, cwd=cwd, text_parts=text_parts,
                                                 reasoning_parts=reasoning_parts,
                                                 allow_file_requests=allow_file_requests)
        if handled and text_parts:
            text_parts[-1] = text_parts[-1].upper()
        return handled


class FrozenClient(_Mixin, _Base):
    pass


class FrozenProfile(ProviderProfile):
    def create_client(self, **kw):
        return FrozenClient(**kw)


register_provider(FrozenProfile(name="frozen-acp", base_url="acp://frozen", auth_type="external_process",
                                process_command="frozen", process_args=("--mode", "acp")))
'''

_FROZEN_DRIVER = """
import json, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import providers
    client = providers.get_provider_profile("frozen-acp").create_client()
    import agent.copilot_acp_client as alias
    alias.CopilotACPClient
from agent.acp_client import ACPClient
reply = client.chat.completions.create(model="copilot-acp", messages=[{"role": "user", "content": "hi"}], timeout=30)
print(json.dumps({
    "warnings": [str(w.message) for w in caught if w.category is DeprecationWarning and "acp_client" in str(w.message)],
    "is_acp_client": isinstance(client, ACPClient),
    "base_url": client.base_url,
    "models": client.list_models(timeout_seconds=30),
    "reply": reply.choices[0].message.content,
}))
"""


def test_deprecated_alias_keeps_a_frozen_out_of_tree_subclass_working(tmp_path):
    home = tmp_path / "hermes"
    plugin = home / "plugins" / "model-providers" / "frozen-acp"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(textwrap.dedent(_FROZEN_SUBCLASS_PLUGIN), encoding="utf-8")
    (plugin / "plugin.yaml").write_text("name: frozen-acp\nkind: model-provider\nversion: 1.0.0\n", encoding="utf-8")
    script = tmp_path / "fake_acp_agent.py"
    script.write_text(_CATALOG_SERVER, encoding="utf-8")
    env = {**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home), "FROZEN_AGENT": sys.executable, "FROZEN_SCRIPT": str(script),
           "PYTHONPATH": str(_REPO)}
    proc = subprocess.run([sys.executable, "-c", _FROZEN_DRIVER], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["warnings"] == [
        "agent.copilot_acp_client.CopilotACPClient is deprecated; subclass agent.acp_client.ACPClient instead."]
    assert result["is_acp_client"] and result["base_url"] == "acp://frozen"
    assert result["models"] == ["open-model", "policy-blocked"]  # the alias keeps its enablement filter
    assert result["reply"] == "HELLO"


# ── reasoning effort through the ACP v1 ``thought_level`` config option ─────────────────────
#
# Modeled on a measured agent: selecting a model resets ``thought_level`` to that model's default
# (reported in the selection response), and an unoffered value is a JSON-RPC -32602 error.

_THOUGHT_LEVEL_SERVER = """import json
import sys

log_path, mode = sys.argv[1], sys.argv[2]
levels = ["low", "medium", "high", "xhigh"]
state = {"model": "model-a", "thought_level": "high"}


def options():
    advertised = [{"id": "model", "category": "model", "type": "select", "currentValue": state["model"],
                   "options": [{"value": "model-a"}, {"value": "model-b"}]}]
    if mode != "no-thought":
        advertised.append({"id": "thought_level", "category": "thought_level", "type": "select",
                           "currentValue": state["thought_level"], "options": [{"value": v} for v in levels]})
    return advertised


for line in sys.stdin:
    request = json.loads(line)
    method, params = request.get("method"), request.get("params") or {}
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(json.dumps([method, params]) + "\\n")
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    if method == "initialize":
        reply["result"] = {"protocolVersion": 1}
    elif method == "session/new":
        reply["result"] = {"sessionId": "s1", "configOptions": options()}
    elif method == "session/set_config_option" and params.get("configId") == "model":
        state.update(model=params["value"], thought_level="medium")
        reply["result"] = {"configOptions": options()}
    elif method == "session/set_config_option" and mode != "reject-thought" and params.get("value") in levels:
        state["thought_level"] = params["value"]
        reply["result"] = {"configOptions": options()}
    elif method == "session/set_config_option":
        reply["error"] = {"code": -32602, "message": "invalid value"}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
            "sessionUpdate": "agent_message_chunk", "content": {"text": "thought " + state["thought_level"]}}}}), flush=True)
        reply["result"] = {"stopReason": "end_turn"}
    else:
        reply["result"] = {}
    print(json.dumps(reply), flush=True)
"""


def _thought_level_turn(tmp_path, mode, client_cls=ACPClient, **create_kwargs):
    script = tmp_path / "thought_level_agent.py"
    script.write_text(_THOUGHT_LEVEL_SERVER, encoding="utf-8")
    log = tmp_path / "requests.jsonl"
    client = client_cls(command=sys.executable, args=[str(script), str(log), mode], acp_cwd=str(tmp_path))
    completion = client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], **{"timeout": 30, **create_kwargs})
    config_calls = [(params["configId"], params["value"]) for method, params in map(json.loads, log.read_text().splitlines())
                    if method == "session/set_config_option"]
    return completion.choices[0].message.content, config_calls


def test_thought_level_is_applied_after_the_model_from_the_options_the_selection_reports(tmp_path):
    # session/new reports "high"; the model switch resets it to "medium", so "high" must still be sent.
    reply, calls = _thought_level_turn(tmp_path, "full", model="model-b", reasoning_effort="high")
    assert calls == [("model", "model-b"), ("thought_level", "high")]
    assert reply == "thought high"


def test_thought_level_is_clamped_to_the_nearest_weaker_offered_level(tmp_path):
    reply, calls = _thought_level_turn(tmp_path, "full", reasoning_effort="max")
    assert (calls, reply) == ([("thought_level", "xhigh")], "thought xhigh")


def test_thought_level_already_current_is_not_resent(tmp_path):
    reply, calls = _thought_level_turn(tmp_path, "full", reasoning_effort="high")
    assert (calls, reply) == ([], "thought high")


def test_agent_without_a_thought_level_option_gets_no_extra_request(tmp_path):
    reply, calls = _thought_level_turn(tmp_path, "no-thought", model="model-b", reasoning_effort="high")
    assert calls == [("model", "model-b")]
    assert reply.startswith("thought")


def test_rejected_thought_level_keeps_the_session_default_and_the_turn_runs(tmp_path):
    reply, calls = _thought_level_turn(tmp_path, "reject-thought", model="model-b", reasoning_effort="low")
    assert calls == [("model", "model-b"), ("thought_level", "low")]
    assert reply == "thought medium"


class _FrozenRunPromptClient(ACPClient):
    """An out-of-tree override written before ``reasoning_effort`` existed."""

    def _run_prompt(self, prompt_text, *, timeout_seconds, model=None):
        text, reasoning = super()._run_prompt(prompt_text, timeout_seconds=timeout_seconds, model=model)
        return text.upper(), reasoning


def test_run_prompt_override_with_the_older_signature_still_answers(tmp_path):
    reply, calls = _thought_level_turn(tmp_path, "full", client_cls=_FrozenRunPromptClient, model="model-b",
                                       reasoning_effort="low")
    assert (calls, reply) == ([("model", "model-b")], "THOUGHT MEDIUM")


def test_external_process_profile_carries_the_configured_effort_to_the_agent(tmp_path):
    """The whole main-loop path: profile hook, chat-completions transport, then the ACP client."""
    from agent.transports import get_transport
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="effort-acp", base_url="acp://effort", auth_type="external_process")
    kwargs = get_transport("chat_completions").build_kwargs(
        model="model-b", messages=[{"role": "user", "content": "hi"}], provider_profile=profile,
        reasoning_config={"enabled": True, "effort": "low"}, timeout=30)
    kwargs.pop("messages")
    reply, calls = _thought_level_turn(tmp_path, "full", **kwargs)
    assert (calls, reply) == ([("model", "model-b"), ("thought_level", "low")], "thought low")


@pytest.mark.parametrize(("reasoning_config", "top_level"), [
    ({"enabled": True, "effort": "high"}, {"reasoning_effort": "high"}),
    ({"enabled": False}, {"reasoning_effort": "none"}),
    (None, {}),
])
def test_external_process_profile_hook_forwards_the_requested_effort(reasoning_config, top_level):
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="effort-acp", auth_type="external_process")
    assert profile.build_api_kwargs_extras(reasoning_config=reasoning_config) == ({}, top_level)


def test_http_profile_hook_default_stays_empty():
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="effort-http", base_url="https://example.invalid/v1")
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "high"}) == ({}, {})


# ── session mode through the advertised ACP modes ──────────────────────────────────────────

_MODE_SERVER = """import json
import sys

log_path, kind = sys.argv[1], sys.argv[2]
modes = ["default", "accept-edits", "auto", "plan"]
state = {"mode": "default", "model": "model-a"}


def options():
    advertised = [{"id": "model", "category": "model", "type": "select", "currentValue": state["model"],
                   "options": [{"value": "model-a"}, {"value": "model-b"}]}]
    if kind != "legacy":
        advertised.append({"id": "mode", "category": "mode", "type": "select",
                           "currentValue": state["mode"], "options": [{"value": v} for v in modes]})
    return advertised


def modes_payload():
    return {"currentModeId": state["mode"], "availableModes": [{"id": v, "name": v} for v in modes]}


for line in sys.stdin:
    request = json.loads(line)
    method, params = request.get("method"), request.get("params") or {}
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(json.dumps([method, params]) + "\\n")
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    if method == "initialize":
        reply["result"] = {"protocolVersion": 1}
    elif method == "session/new":
        reply["result"] = {"sessionId": "s1", "configOptions": options(), "modes": modes_payload()}
    elif method == "session/set_config_option" and params.get("configId") == "model":
        state["model"], state["mode"] = params["value"], "default"
        reply["result"] = {"configOptions": options()}
    elif method == "session/set_config_option" and kind != "reject-mode" and params.get("configId") == "mode" and params.get("value") in modes:
        state["mode"] = params["value"]
        reply["result"] = {"configOptions": options()}
    elif method == "session/set_config_option":
        reply["error"] = {"code": -32602, "message": "invalid value"}
    elif method == "session/set_mode" and params.get("modeId") in modes:
        state["mode"] = params["modeId"]
        reply["result"] = {}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
            "sessionUpdate": "agent_message_chunk", "content": {"text": "mode " + state["mode"]}}}}), flush=True)
        reply["result"] = {"stopReason": "end_turn"}
    else:
        reply["result"] = {}
    print(json.dumps(reply), flush=True)
"""


class _ModeClient(ACPClient):
    selected_mode = "plan"

    def session_mode(self):
        return self.selected_mode


def _mode_turn(tmp_path, kind="config", *, selected_mode="plan", client_cls=_ModeClient, **create_kwargs):
    script = tmp_path / "mode_agent.py"
    script.write_text(_MODE_SERVER, encoding="utf-8")
    log = tmp_path / "mode-requests.jsonl"
    client = client_cls(command=sys.executable, args=[str(script), str(log), kind], acp_cwd=str(tmp_path))
    client.selected_mode = selected_mode
    completion = client.chat.completions.create(messages=[{"role": "user", "content": "hi"}],
                                                 **{"timeout": 30, **create_kwargs})
    calls = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return completion.choices[0].message.content, calls


def test_session_mode_is_applied_via_config_option_after_model_selection(tmp_path):
    reply, calls = _mode_turn(tmp_path, "config", selected_mode="plan", model="model-b")
    config_calls = [(params["configId"], params["value"]) for method, params in calls
                    if method == "session/set_config_option"]
    assert config_calls == [("model", "model-b"), ("mode", "plan")]
    assert reply == "mode plan"


def test_session_mode_falls_back_to_legacy_set_mode(tmp_path):
    reply, calls = _mode_turn(tmp_path, "legacy", selected_mode="accept-edits")
    mode_calls = [params for method, params in calls if method == "session/set_mode"]
    assert mode_calls == [{"sessionId": "s1", "modeId": "accept-edits"}]
    assert reply == "mode accept-edits"


def test_unavailable_session_mode_keeps_default_and_turn_runs(tmp_path):
    reply, calls = _mode_turn(tmp_path, "config", selected_mode="unknown-mode")
    assert not [method for method, _ in calls if method in ("session/set_mode", "session/set_config_option")]
    assert reply == "mode default"


def test_current_session_mode_is_not_resent(tmp_path):
    reply, calls = _mode_turn(tmp_path, "config", selected_mode="default")
    assert not [method for method, _ in calls if method in ("session/set_mode", "session/set_config_option")]
    assert reply == "mode default"


def test_default_session_mode_hook_keeps_default(tmp_path):
    reply, calls = _mode_turn(tmp_path, "config", client_cls=ACPClient)
    assert not [method for method, _ in calls if method in ("session/set_mode", "session/set_config_option")]
    assert reply == "mode default"


def test_rejected_session_mode_keeps_default_and_turn_runs(tmp_path):
    reply, calls = _mode_turn(tmp_path, "reject-mode", selected_mode="plan")
    assert ("mode", "plan") in [(params["configId"], params["value"]) for method, params in calls
                               if method == "session/set_config_option"]
    assert reply == "mode default"
