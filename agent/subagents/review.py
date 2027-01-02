"""One text exchange inside an admitted delegate child, never a second conversation loop."""

from __future__ import annotations

import re
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent.acp_client import (
    ACPClient, _ACPSession, _check_prompt_byte_limit, _effective_timeout, _model_selection_request,
    _usage_from_prompt_result,
)
from hermes_yaml import safe_load


def bind_review(child: Any, parent_id: str | None, provider: str | None, model: str | None) -> None:
    """Keep the original pins for verification and disable credential rotation."""
    child._delegate_review = (parent_id, provider, model)
    child._credential_pool = None


def _locked_agent(client: ACPClient) -> bool:
    """Require a provider-declared, selected agent with no native tools or inherited MCP."""
    args = client._acp_args
    if (not client._mcp_bridge or not client._select_model or args.count("--agent") != 1
            or any(arg.startswith("--agent=") for arg in args)):
        return False
    index = args.index("--agent") + 1
    if index >= len(args) or not re.fullmatch(r"[A-Za-z0-9_-]+", args[index]):
        return False
    name = args[index]
    path = f".agents/agents/{name}/agent.md"
    if set(client._bridge_workspace_files) != {path}:
        return False
    doc = client._bridge_workspace_files[path]
    header, delimiter, _ = doc.removeprefix("---\n").partition("\n---\n")
    if not doc.startswith("---\n") or not delimiter:
        return False
    policy = safe_load(header)
    return (isinstance(policy, dict) and policy.get("name") == name and policy.get("mainAgent") is True
            and policy.get("subagent") is False and policy.get("inheritMcp") is False and policy.get("tools") == [])


def _model_option(data: dict[str, Any], client: ACPClient, model: str) -> dict[str, Any]:
    """Require a single unambiguous enabled offer, including after selection."""
    options = data.get("configOptions")
    if not isinstance(options, list) or not all(isinstance(o, dict) for o in options):
        raise ValueError("Missing ACP model options.")
    option, = [o for o in options if "model" in (o.get("category"), o.get("id"))]
    key = option.get("id")
    if not isinstance(key, str) or not key.strip() or sum(o.get("id") == key for o in options) != 1:
        raise ValueError("Ambiguous ACP model selector.")
    choices = option.get("options")
    if not isinstance(choices, list):
        raise ValueError("Missing ACP model list.")
    entry, = [e for e in choices if e.get("value") == model]
    if any(item.get("disabled") or client.model_entry_disabled(item) for item in (option, entry)):
        raise ValueError("Disabled ACP model.")
    return option


def _confirm(session: _ACPSession, model: str) -> str:
    """Use the raw correlated reply, never the ordinary client's optimistic local state."""
    client = session.client
    sid = session.session["sessionId"]
    if not isinstance(sid, str) or sid != sid.strip() or not sid:
        raise ValueError("Invalid ACP session.")
    offered = _model_option(session.session, client, model)
    selection = _model_selection_request(session.session, model, placeholder=client.placeholder_model,
                                         disabled=client.model_entry_disabled)
    if not selection or selection[0] != "session/set_config_option":
        raise ValueError("No stable ACP model selection.")

    def require_selection(config: dict[str, Any]) -> None:
        confirmed = _model_option(config, client, model)
        if (config.get("sessionId", sid) != sid or confirmed["id"] != offered["id"]
                or confirmed.get("currentValue") != model):
            raise ValueError("Unconfirmed ACP model.")

    # A full config snapshot can arrive on either side of the response. It can
    # invalidate the selection, but never substitutes for the correlated reply.
    session.review_config_check = require_selection
    require_selection(session.request(*selection))
    return sid


def run_review(child: Any, text: str, timeout: float | None) -> dict[str, Any]:
    """No retries, tool server, reused session or partial answer. Never surface peer diagnostics."""
    calls = 0
    phase = "preflight"

    def stopped() -> bool:
        return getattr(child, "_interrupt_requested", False) is True

    try:
        parent, provider, model = child._delegate_review
        client = child.client
        ids = (parent, child.session_id, provider, model)
        if (not all(isinstance(v, str) and v.strip() and len(v) <= 256 for v in ids)
                or parent == child.session_id or (child.provider, child.model) != (provider, model)
                or getattr(child, "_fallback_activated", False) or stopped()
                or not isinstance(text, str) or not text.strip()
                or getattr(child, "_delegate_continue_history", None) is not None
                or getattr(child, "_delegate_images", None) or getattr(child, "_delegate_output_schema", None) is not None
                or not isinstance(client, ACPClient) or not _locked_agent(client)):
            raise ValueError("Unsafe review context.")
        _check_prompt_byte_limit(text, client._max_prompt_bytes)
        seconds = _effective_timeout(timeout)
        if client._timeout_cap is not None:
            seconds = min(seconds, client._timeout_cap)
        phase = "model confirmation"
        with TemporaryDirectory(prefix="hermes-review-") as root, closing(_ACPSession(
            client, seconds, allow_file_requests=False, review_cwd=str(Path(root).resolve()), cancelled=stopped,
        )) as session:
            sid = _confirm(session, model)
            phase = "completion"
            parts: list[str] = []
            calls = 1
            result = session.request("session/prompt", {
                "sessionId": sid, "prompt": [{"type": "text", "text": text}],
            }, text_parts=parts)
            usage = _usage_from_prompt_result(result)
            child.session_prompt_tokens = usage.prompt_tokens
            child.session_completion_tokens = usage.completion_tokens
            child.session_cost_status = "unknown"
            answer = "".join(parts)
            if (stopped() or result.get("sessionId", sid) != sid or result.get("stopReason") != "end_turn"
                    or answer.strip() in ("", "(empty)")):
                raise ValueError("Incomplete review.")
        return {"completed": True, "final_response": answer, "api_calls": 1, "review_receipt": {
            "parent_session_id": parent, "child_session_id": child.session_id, "provider": provider, "model": model,
            "request_sha256": sha256(text.encode()).hexdigest(), "answer_sha256": sha256(answer.encode()).hexdigest(),
        }}
    except Exception:  # health: allow BLE001 -- Arbitrary provider exceptions may contain private text; report only the phase.
        return {"failed": True, "api_calls": calls, "error": f"ACP review failed during {phase}."}
