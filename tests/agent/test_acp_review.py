"""One-shot delegation: assert the bytes crossing an actual stdio ACP boundary."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.acp_client import ACPClient
from agent.delegation_provider import DelegationProvider
from agent.subagents import child_run, routes, spawn


_TASK = {"option": "review", "goal": "Check this claim.", "context": "A supplied excerpt."}
_ROUTE = {"label": "review", "provider": "test-acp", "model": "chosen",
          "toolsets": [], "fallback_providers": []}
_POLICY = {"acp_review_routes": ["review"]}
_LOCK = """---
name: reader
mainAgent: true
subagent: false
inheritMcp: false
tools: []
---
"""
_FILE = ".agents/agents/reader/agent.md"

# A synthetic provider. Only the peer sees the request log; no model, home or network needed.
_PEER = r'''
import json, sys, time

log, mode = sys.argv[1:3]

def send(**fields):
    print(json.dumps({"jsonrpc": "2.0", **fields}), flush=True)

def notify_config(case, sid, option):
    model = {**option, "currentValue": "chosen"}
    options = [{"id": "mode", "category": "mode", "currentValue": "ask",
                "options": [{"value": "ask"}]}, model]
    if case == "drift": model["currentValue"] = "other"
    if case == "foreign": sid = "another-session"
    if case == "moved": model["id"] = "replacement"
    if case == "disabled": model["options"] = [{"value": "chosen", "disabled": True}]
    if case == "ambiguous": options.append(model)
    if case == "missing": options.pop()
    update = {"sessionUpdate": "config_option_update", "configOptions": options}
    extra = {"id": 88} if case == "request" else {}
    send(method="session/update", params={"sessionId": sid, "update": update}, **extra)

for line in sys.stdin:
    req = json.loads(line)
    with open(log, "a", encoding="utf-8") as out:
        out.write(line)
    method = req.get("method")
    sid = "session-1"
    offered = {"value": "chosen"}
    opt = {"id": "engine", "category": "model", "options": [offered], "currentValue": "old"}
    answer = {}
    if method == "session/new":
        if mode == "unknown": offered["value"] = "other"
        if mode == "disabled": offered["disabled"] = True
        if mode == "duplicate": opt["options"].append(offered)
        answer = {"sessionId": sid, "configOptions": [] if mode == "missing" else [opt]}
    if method == "session/set_config_option":
        if mode == "rejected":
            send(id=req["id"], error={"code": -1, "message": "private provider diagnostic"})
            continue
        if mode == "timeout": time.sleep(20)
        if mode == "permission": send(id=88, method="session/request_permission", params={})
        if mode == "file": send(id=89, method="fs/read_text_file", params={"path": "missing"})
        if mode != "mismatch": opt["currentValue"] = "chosen"
        if mode == "wrong-id": opt["id"] = "model"
        if mode == "revoked": offered["disabled"] = True
        if mode.startswith("before-"): notify_config(mode.removeprefix("before-"), sid, opt)
        if mode not in ("no-ack", "before-no-ack"):
            answer = {"configOptions": [opt, opt] if mode == "ambiguous" else [opt]}
        if mode == "wrong-session": answer["sessionId"] = "another-session"
    if method == "session/prompt":
        update = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Checked."}}
        if mode.startswith("during-"):
            send(method="session/update", params={"sessionId": sid, "update": {
                "sessionUpdate": "available_commands_update", "availableCommands": []}})
            send(method="session/update", params={"sessionId": sid, "update": {
                "sessionUpdate": "usage_update", "used": 1, "size": 100}})
            notify_config(mode.removeprefix("during-"), sid, opt)
        if mode == "tool": update["sessionUpdate"] = "tool_call"
        if mode == "cross-talk": sid = "foreign"
        if mode != "empty": send(method="session/update", params={"sessionId": sid, "update": update})
        if mode == "late-drift": notify_config("drift", sid, opt)
        answer = {"stopReason": "cancelled" if mode == "cancelled" else "end_turn",
                  "usage": {"inputTokens": 17, "outputTokens": 2}}
    send(id=req["id"], result=answer)
'''


class _Options(DelegationProvider):
    name = "test-options"

    def __init__(self, route):
        self.route = route

    def task_parameters(self, config):
        return {"option": {"type": "string"}}

    def route_task(self, task, config):
        return dict(self.route)


def _resolve(monkeypatch, route=_ROUTE, task=_TASK, policy=_POLICY, provider="test-acp"):
    monkeypatch.setattr(routes, "_active_provider", lambda _: _Options(route))
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_with_fallback", lambda cfg, **kw: (
        {"provider": provider, "api_key": "no-key-required", "command": sys.executable,
         "args": ["--agent", "reader"], "api_mode": "chat_completions"}, None))
    resolved, error = routes.resolve_task_routes([task], policy, SimpleNamespace(session_id="parent"))
    assert error is None
    return resolved[0]


def _client(tmp_path, mode):
    script = tmp_path / "peer.py"
    script.write_text(_PEER, encoding="utf-8")
    return ACPClient(command=sys.executable, acp_cwd=str(tmp_path), mcp_bridge=True,
                     args=[str(script), str(tmp_path / "wire"), mode, "--agent", "reader"],
                     timeout_cap=2 if mode == "timeout" else 8,
                     bridge_workspace_files={_FILE: _LOCK})


def _wire(tmp_path):
    return [json.loads(line) for line in (tmp_path / "wire").read_text(encoding="utf-8").splitlines()]


def _child(client):
    def ordinary_loop(user_message, **kwargs):
        reply = client.chat.completions.create(model="chosen", messages=[{"role": "user", "content": user_message}])
        return {"final_response": reply.choices[0].message.content, "api_calls": 1, "completed": True}

    return SimpleNamespace(session_id="child", model="chosen", provider="test-acp", client=client, _session_db=None,
                           _delegate_context=_TASK["context"], _delegate_review=("parent", "test-acp", "chosen"),
                           _delegate_route={"label": "review"}, run_conversation=ordinary_loop)


def _run(child):
    run = child_run._ChildRun(child, SimpleNamespace(session_id="parent"), 0, _TASK["goal"], "sa-1", None)
    try:
        result, error, deferred = run.await_child()
        assert error is None and not deferred
        return child_run._build_result_entry(child, result, 0, 0, child_run._SchemaOutcome(None, None, [], 0))
    finally:
        child.client.close()


def test_trusted_review_route_reaches_child_without_inheriting_tools(tmp_path, monkeypatch):
    route = _resolve(monkeypatch)
    assert route.error is None, route.error
    parent = SimpleNamespace(session_id="parent", model="parent-model", provider="parent-provider",
                             prefill_messages=[{"role": "system", "content": "private history"}],
                             enabled_toolsets=["terminal", "mcp"], request_overrides={})
    init = {}

    def build(**kwargs):
        init.update(kwargs)
        child = _child(_client(tmp_path, "ok"))
        del child._delegate_review
        return child

    monkeypatch.setattr("run_agent.AIAgent", build)
    children, error = spawn._build_children([_TASK], [None], [route], top_role="leaf", max_iterations=2,
                                             parent_agent=parent, live_deleg_id=None, live_writers=[])
    assert error is None
    child = children[0][2]
    assert init["enabled_toolsets"] == [] and not init["fallback_model"]
    assert not init["prefill_messages"] and init["skip_memory"] and init["skip_context_files"]
    assert child._delegate_role == "leaf" and child._delegate_resume is None
    assert _run(child)["review_receipt"]["model"] == "chosen"


@pytest.mark.parametrize("override", [{"toolsets": None}, {"toolsets": ["file"]}, {"fallback_providers": None},
                                      {"fallback_providers": [{"provider": "other"}]}, {"model": ""},
                                      {"provider": ""}, {"label": "fast"}, {"instructions": "read files"}])
def test_unpinned_route_is_refused(monkeypatch, override):
    assert _resolve(monkeypatch, {**_ROUTE, **override}).error


def test_no_implicit_review_or_provider_substitution(monkeypatch):
    assert _resolve(monkeypatch, policy={}).error
    assert _resolve(monkeypatch, task={"goal": "implicit"}).error
    assert _resolve(monkeypatch, provider="different").error
    for label in ("fast", "deep"):
        ordinary = _resolve(monkeypatch, {**_ROUTE, "label": label, "toolsets": None}, {**_TASK, "option": label})
        assert not ordinary.error and not getattr(ordinary, "review_only", False)


@pytest.mark.parametrize("extra", [{"images": ["image"]}, {"output_schema": {}}, {"context": ["history"]},
                                   {"toolsets": ["terminal"]}, {"acp_review_routes": ["review"]}])
def test_task_cannot_expand_review_policy(monkeypatch, extra):
    assert _resolve(monkeypatch, task={**_TASK, **extra}).error


@pytest.mark.parametrize("extra", [{"task_images": [["image"]]}, {"task_schemas": [{}]}, {"rebuild": [{}]}])
def test_no_indirect_retry_or_multimodal_child(monkeypatch, extra):
    route = _resolve(monkeypatch)
    assert not route.error
    kwargs = {"task_schemas": [None], **extra}
    children, error = spawn._build_children([_TASK], routes=[route], top_role="leaf", max_iterations=2,
                                             parent_agent=None, live_deleg_id=None, live_writers=[], **kwargs)
    assert children == [] and "cannot be resumed" in error


@pytest.mark.parametrize("mode", ["unknown", "missing", "disabled", "duplicate", "no-ack", "ambiguous",
                                  "rejected", "mismatch", "wrong-id", "wrong-session", "revoked", "permission", "file", "timeout",
                                  "before-no-ack", "before-drift", "before-foreign"])
def test_no_review_text_before_exact_confirmation(tmp_path, mode):
    entry = _run(_child(_client(tmp_path, mode)))
    requests = _wire(tmp_path)
    methods = [r.get("method") for r in requests]
    assert methods[:2] == ["initialize", "session/new"]
    assert "session/prompt" not in methods
    assert None not in methods  # no response granting a peer request
    assert _TASK["context"] not in json.dumps(requests) and _TASK["goal"] not in json.dumps(requests)
    assert methods.count("session/set_config_option") == (0 if mode in {"unknown", "missing", "disabled", "duplicate"} else 1)
    assert entry["status"] == "failed" and "review_receipt" not in entry
    assert not entry.get("model") and "private provider diagnostic" not in json.dumps(entry)


@pytest.mark.parametrize("mode", ["cancelled", "tool", "empty", "cross-talk", "during-drift", "during-foreign",
                                  "during-moved", "during-disabled", "during-ambiguous", "during-missing",
                                  "during-request", "late-drift"])
def test_no_receipt_for_unusable_completion(tmp_path, mode):
    entry = _run(_child(_client(tmp_path, mode)))
    methods = [r.get("method") for r in _wire(tmp_path)]
    assert methods.count("session/prompt") == 1 and None not in methods
    assert entry["status"] == "failed" and not entry["summary"] and "review_receipt" not in entry


@pytest.mark.parametrize("mode", ["ok", "before-stable", "during-stable"])
def test_one_session_one_prompt_one_receipt(tmp_path, mode):
    entry = _run(_child(_client(tmp_path, mode)))
    frames = _wire(tmp_path)
    assert [r["method"] for r in frames] == ["initialize", "session/new", "session/set_config_option", "session/prompt"]
    assert not any(frames[0]["params"]["clientCapabilities"].get("fs", {}).values())
    params = frames[1]["params"]
    assert params["mcpServers"] == [] and not Path(params["cwd"]).exists()
    assert frames[2]["params"] == {"sessionId": "session-1", "configId": "engine", "value": "chosen"}
    text = "CONTEXT:\nA supplied excerpt.\n\nTASK:\nCheck this claim."
    assert frames[3]["params"] == {"sessionId": "session-1", "prompt": [{"type": "text", "text": text}]}
    assert entry["summary"] == "Checked." and entry["status"] == "completed" and entry["api_calls"] == 1
    assert entry["tokens"] == {"input": 17, "output": 2}
    assert entry["review_receipt"] == {
        "parent_session_id": "parent", "child_session_id": "child", "provider": "test-acp", "model": "chosen",
        "request_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "answer_sha256": hashlib.sha256(b"Checked.").hexdigest(),
    }


@pytest.mark.parametrize("bad", ["history", "tools", "inherit", "pin", "stopped"])
def test_no_session_for_unsafe_execution(tmp_path, bad):
    child = _child(_client(tmp_path, "ok"))
    if bad == "history":
        child._delegate_continue_history = []
    if bad == "tools":
        child.client._bridge_workspace_files[_FILE] = _LOCK.replace("[]", "[terminal]")
    if bad == "inherit":
        child.client._bridge_workspace_files[_FILE] = _LOCK.replace("inheritMcp: false", "inheritMcp: true")
    if bad == "pin":
        child.model = "changed"
    if bad == "stopped":
        child._interrupt_requested = True
    entry = _run(child)
    assert entry["status"] == "failed" and not (tmp_path / "wire").exists()
