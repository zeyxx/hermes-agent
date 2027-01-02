"""Generic ACP (Agent Client Protocol) stdio client behind a minimal OpenAI-client facade.

The public base for ``external_process`` model providers: a provider profile's
``create_client`` returns an :class:`ACPClient` (or a subclass). A client keeps one idle ACP
process/session alive (bounded, reaped after an idle TTL) and reuses it on the next prompt;
it starts a fresh session when none is idle, the child died, or concurrency needs another.
Prompts are sent as one formatted transcript, collected or streamed live as OpenAI deltas.

Subclasses customise the launch defaults and vendor quirks through class attributes
(``default_command``, ``default_args``, ``command_env_vars``, ``args_env_var``,
``marker_base_url``, ``placeholder_model``, ``label``, ``missing_command_hint``,
``unsupported_transport_hint``) and three hooks (:meth:`ACPClient.model_entry_disabled`,
:meth:`ACPClient.early_exit_error`, :meth:`ACPClient.permission_response`).
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import queue
import re
import shlex
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import IO, Any, cast

from agent.acp_mcp_bridge import (
    BRIDGE_IMAGE_ENCODINGS,
    ParkedCall,
    ParkedMcpServer,
    expand_session_meta,
    extract_tool_result_payload,
    mcp_tools_from_request,
    prompt_media_blocks,
    tools_signature,
)
from agent.acp_openai_bridge import (
    build_openai_tool_call as _build_openai_tool_call,
    completion_to_stream_chunks as _completion_to_stream_chunks,
    extract_tool_calls_from_text as _extract_tool_calls_from_text,
    render_tool_bridge_sections as _render_tool_bridge_sections,
)
from agent.file_safety import (
    get_nt_namespace_error, get_read_block_error, get_write_denied_error, is_write_approval_required)
from agent.redact import redact_sensitive_text
from agent.runtime_cwd import resolve_agent_cwd

logger = logging.getLogger(__name__)
_DEFAULT_TIMEOUT_SECONDS = 900.0
# Reuse one live ACP session across prompts on the same client; reap idle children after this.
_ACP_SESSION_IDLE_TTL_SECONDS = 300.0
_ACP_MAX_IDLE_SESSIONS = 2
# ACP JSON-RPC error code meaning "authentication required" (the agent CLI is not signed in).
_ACP_AUTH_REQUIRED = -32000


class ACPPromptTooLargeError(RuntimeError):
    """Raised before ``session/prompt`` when the rendered prompt exceeds ``max_prompt_bytes``."""

    def __init__(self, prompt_bytes: int, max_prompt_bytes: int) -> None:
        self.prompt_bytes = int(prompt_bytes)
        self.max_prompt_bytes = int(max_prompt_bytes)
        super().__init__(
            f"ACP prompt payload too large: {self.prompt_bytes} bytes exceeds "
            f"{self.max_prompt_bytes} bytes limit"
        )


def _validate_max_prompt_bytes(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("ACP max_prompt_bytes must be a positive integer or None")
    return value


def _check_prompt_byte_limit(prompt_text: str, max_prompt_bytes: int | None) -> None:
    if max_prompt_bytes is None:
        return
    prompt_bytes = len(prompt_text.encode("utf-8"))
    if prompt_bytes > max_prompt_bytes:
        raise ACPPromptTooLargeError(prompt_bytes, max_prompt_bytes)


_ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool", "context": "Context"}
# Probe verdicts per binary path (~50ms --help paid once per process). Only definitive
# True/False is cached, so a CLI installed mid-session is picked up.
_ACP_PROBE_CACHE: dict[str, bool] = {}
_PROMPT_PREAMBLE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Use ACP capabilities to complete tasks.",
    "IMPORTANT: If you take an action with a tool, you MUST output tool calls using <tool_call>{...}</tool_call> blocks with JSON exactly in OpenAI function-call shape.",
    "If no tool is needed, answer normally.",
)
_PROMPT_PREAMBLE_BRIDGE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Hermes tools are exposed to you as MCP tools on the MCP server configured for this session.",
    "Use those MCP tools to take actions; do not emit <tool_call> blocks in your text.",
    "If no tool is needed, answer normally.",
)
# Routing note idea from rhgo1749/hermes-antigravity-acp (MIT, issue #217): native-tool disabling
# metadata is not enforced by every agy runtime, so steer the model off native tools in addition to
# keeping the fail-closed tripwire. Zero-tool turns also need the note: a model may otherwise retry
# a native tool it remembers from earlier conversation.
_BRIDGE_TOOL_ROUTING_NOTE = (
    "Tool routing policy: this runtime's built-in/native tools (e.g. run_command, write_file, "
    "edit_file, read_file, search_web) are disabled by host policy — attempting one aborts the "
    "turn. Use only the declared MCP bridge tools for every action."
)
_BRIDGE_NO_TOOLS_ROUTING_NOTE = (
    "Tool routing policy: this turn declares no tools at all — the runtime's built-in/native tools "
    "(e.g. run_command, write_file, edit_file, read_file, search_web) and any MCP tool from earlier "
    "conversation are unavailable; attempting one aborts the turn immediately. Answer directly from "
    "the supplied conversation alone."
)
_INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}
_BRIDGE_COLLECT_WINDOW_SECONDS = 0.15


def _bridge_workspace_relpath(rel: str) -> PurePosixPath:
    """Validate a provider-declared bridge workspace path: relative, no escape, no backslash."""
    if not isinstance(rel, str) or not rel.strip() or "\\" in rel:
        raise ValueError(f"ACP bridge workspace path must stay inside the session workspace: {rel!r}")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"ACP bridge workspace path must stay inside the session workspace: {rel!r}")
    path = PurePosixPath(rel)
    if path.is_absolute():
        raise ValueError(f"ACP bridge workspace path must stay inside the session workspace: {rel!r}")
    return path


def _initialize_params(*, advertise_file_requests: bool) -> dict[str, Any]:
    """Initialize params for one session; bridge sessions must not advertise the ACP FS bridge."""
    if advertise_file_requests:
        return _INITIALIZE_PARAMS
    return {
        "protocolVersion": 1,
        "clientCapabilities": {
            "fs": {"readTextFile": False, "writeTextFile": False},
            "terminal": False,
        },
        "clientInfo": _INITIALIZE_PARAMS["clientInfo"],
    }
def _acp_supported(command: str, args: list[str], *, env: dict[str, str] | None = None) -> bool | None:
    """Tri-state ``--acp`` probe (a CLI without the flag exits 1 and the parent would wait the
    full child timeout for stdout that never arrives). True = help advertises --acp; False =
    help ran cleanly without it (caller fast-fails); None = inconclusive (binary missing /
    --help failed → normal spawn error). Skipped when ``--acp`` is not in ``args`` (custom transport)."""
    if "--acp" not in args:
        return True
    if (cached := _ACP_PROBE_CACHE.get(command)) is not None:
        return cached
    try:
        probe = subprocess.run(
            [command, "--help"],
            # Explicit codec because text=True alone decodes with the
            # locale default and crashes on non-ASCII help text under
            # GBK/CP932 locales.
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=5,
            stdin=subprocess.DEVNULL, env=_build_subprocess_env() if env is None else env,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if probe.returncode != 0:
        return None
    # ``--acp`` as a flag token; tolerate spacing and ``[--acp]`` variants.
    verdict = _ACP_PROBE_CACHE[command] = bool(re.search(r"(?:^|[\s\[])--acp(?:[\s=\],]|$)", probe.stdout, re.MULTILINE))
    return verdict


def _resolve_home_dir() -> str:
    """Stable HOME for child ACP processes; the temp dir as a last resort so the child never starts HOME-less."""
    if home := os.environ.get("HOME", "").strip():
        return home
    if (expanded := os.path.expanduser("~")) and expanded != "~":
        return expanded
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_dir.strip() or tempfile.gettempdir()  # windows-footgun: ok — POSIX fallback inside try/except (pwd import fails on Windows)
    except Exception:
        return tempfile.gettempdir()


def _build_subprocess_env() -> dict[str, str]:
    # Lazy: the env policy imports hermes_cli.config, and provider plugins import this module
    # while hermes_cli.config is still initializing (discovery runs from it).
    from hermes_constants import apply_subprocess_home_env
    from terminal_backends.local import served_model_cli_env

    # An ACP agent drives a model and needs the served profile's LLM provider credentials; Tier-1
    # secrets (bot tokens, GitHub auth, infra) are still stripped. See #29157.
    env = served_model_cli_env()
    env["HOME"] = _resolve_home_dir()
    apply_subprocess_home_env(env)
    return env


def _jsonrpc_result(message_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _jsonrpc_error(message_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}}


def _send_line(process: subprocess.Popen, stdin: IO[str], message: dict[str, Any]) -> None:
    """Write one JSON-RPC line to the CLI. A CLI that stopped reading because it is exiting (EPIPE, or
    EINVAL on a Windows pipe) is left to the caller's exit report; one alive but deaf raises now."""
    try:
        stdin.write(json.dumps(message) + "\n")
        stdin.flush()
    except OSError as exc:
        if not isinstance(exc, BrokenPipeError) and exc.errno != errno.EINVAL:
            raise
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)  # dying: report its exit text, not a bare EPIPE
        if process.poll() is None:  # alive but deaf: fail now, not after the whole request timeout
            raise


def _never_disabled(entry: dict[str, Any]) -> bool:
    return False


def _enabled_id_list(entries: Any, key: str, disabled: Callable[[dict[str, Any]], bool] = _never_disabled) -> list[str]:
    """Ordered unique ids of the entries ``disabled`` does not reject."""
    seen: set[str] = set()
    result: list[str] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        value = str(entry.get(key) or "").strip()
        if not value or value in seen or disabled(entry):
            continue
        seen.add(value)
        result.append(value)
    return result


def _model_config_option(session: dict[str, Any]) -> dict[str, Any] | None:
    return next((option for option in (session.get("configOptions") or []) if isinstance(option, dict)
                 and "model" in (option.get("category"), option.get("id"))), None)


def _mode_config_option(session: dict[str, Any]) -> dict[str, Any] | None:
    return next((option for option in (session.get("configOptions") or []) if isinstance(option, dict)
                 and "mode" in (option.get("category"), option.get("id"))), None)


def _thought_level_config_option(session: dict[str, Any]) -> dict[str, Any] | None:
    return next((option for option in (session.get("configOptions") or []) if isinstance(option, dict)
                 and "thought_level" in (str(option.get("id") or ""), str(option.get("category") or ""))), None)


def _session_model_ids(session: dict[str, Any], disabled: Callable[[dict[str, Any]], bool] = _never_disabled) -> list[str]:
    """Account-authorized model ids advertised by ``session/new`` in ACP v1 or its legacy extension."""
    if option := _model_config_option(session):
        return _enabled_id_list(option.get("options"), "value", disabled)
    return _legacy_session_model_ids(session, disabled)


def _legacy_session_model_ids(session: dict[str, Any], disabled: Callable[[dict[str, Any]], bool] = _never_disabled) -> list[str]:
    return _enabled_id_list((session.get("models") or {}).get("availableModels"), "modelId", disabled)


def _model_selection_request(
    session: dict[str, Any], requested_model: str, *, placeholder: str = "",
    disabled: Callable[[dict[str, Any]], bool] = _never_disabled,
) -> tuple[str, dict[str, str]] | None:
    """ACP request selecting ``requested_model`` for ``session``: stable v1
    ``session/set_config_option``, else the pre-stabilization ``session/set_model`` when no
    model config option is advertised. A reported model list is authoritative: unknown and
    ``disabled`` ids return None instead of being sent, as does the provider's ``placeholder``
    id (meaning "the session default")."""
    session_id = str(session.get("sessionId") or "").strip()
    requested_model = str(requested_model or "").strip()
    if not session_id or not requested_model or requested_model == placeholder:
        return None
    option = _model_config_option(session)
    if option:
        if requested_model not in _enabled_id_list(option.get("options"), "value", disabled):
            return None
        return "session/set_config_option", {"sessionId": session_id, "configId": str(option.get("id") or "model"), "value": requested_model}
    available = _legacy_session_model_ids(session, disabled)
    return None if available and requested_model not in available else ("session/set_model", {"sessionId": session_id, "modelId": requested_model})


def _session_mode_ids(session: dict[str, Any]) -> list[str]:
    """Mode ids ``session/new`` advertises in ``modes`` or the ACP v1 ``mode`` option."""
    modes = session.get("modes")
    advertised = _enabled_id_list(modes.get("availableModes"), "id") if isinstance(modes, dict) else []
    option = _mode_config_option(session)
    configured = _enabled_id_list(option.get("options"), "value") if option else []
    return list(dict.fromkeys([*advertised, *configured]))


def _session_mode_current(session: dict[str, Any]) -> str:
    modes = session.get("modes")
    current = str(modes.get("currentModeId") or "").strip() if isinstance(modes, dict) else ""
    if current:
        return current
    option = _mode_config_option(session)
    return str((option or {}).get("currentValue") or "").strip()


def _session_mode_request(session: dict[str, Any], requested_mode: str) -> tuple[str, dict[str, str]] | None:
    """ACP request selecting ``requested_mode``: the v1 ``mode`` config option when it
    offers the mode, else ``session/set_mode`` when the session advertises it. An
    unadvertised mode or the current mode returns None instead of being sent."""
    session_id = str(session.get("sessionId") or "").strip()
    requested_mode = str(requested_mode or "").strip()
    if not session_id or not requested_mode or requested_mode not in _session_mode_ids(session):
        return None
    if requested_mode == _session_mode_current(session):
        return None
    option = _mode_config_option(session)
    if option and requested_mode in _enabled_id_list(option.get("options"), "value"):
        return "session/set_config_option", {
            "sessionId": session_id, "configId": str(option.get("id") or "mode"), "value": requested_mode}
    return "session/set_mode", {"sessionId": session_id, "modeId": requested_mode}


def _sync_session_config_state(session: dict[str, Any], method: str, params: dict[str, Any], result: Any) -> None:
    """Reflect a successful config request in the cached session state.

    Idle ACP sessions are reused across turns; without updating the advertised
    current values, switching back to a previously-current mode (e.g. ``plan`` ->
    ``default``) looks like a no-op and is never sent to the agent.
    """
    if isinstance(result, dict) and isinstance(result.get("configOptions"), list):
        session["configOptions"] = result["configOptions"]
        mode_option = _mode_config_option(session)
        modes = session.get("modes")
        if mode_option is not None and isinstance(modes, dict):
            current = str(mode_option.get("currentValue") or "").strip()
            if current:
                modes["currentModeId"] = current
    config_id = str(params.get("configId") or "").strip()
    if method == "session/set_config_option" and config_id:
        value = params.get("value")
        for option in session.get("configOptions") or []:
            if isinstance(option, dict) and str(option.get("id") or "").strip() == config_id:
                option["currentValue"] = value
        mode_option = _mode_config_option(session)
        if mode_option is not None and str(mode_option.get("id") or "").strip() == config_id:
            modes = session.get("modes")
            if isinstance(modes, dict):
                modes["currentModeId"] = value
    elif method == "session/set_mode":
        value = params.get("modeId")
        modes = session.get("modes")
        if isinstance(modes, dict):
            modes["currentModeId"] = value
        option = _mode_config_option(session)
        if option is not None:
            option["currentValue"] = value


def _session_thought_level_request(session: dict[str, Any], requested_level: str) -> tuple[str, dict[str, str]] | None:
    """ACP request selecting ``requested_level`` through the advertised ``thought_level`` config option.

    An unadvertised level, an absent option, or the current level returns None instead of being sent."""
    session_id = str(session.get("sessionId") or "").strip()
    requested_level = str(requested_level or "").strip()
    option = _thought_level_config_option(session)
    if not session_id or not requested_level or option is None:
        return None
    if requested_level not in _enabled_id_list(option.get("options"), "value"):
        return None
    if requested_level == str(option.get("currentValue") or "").strip():
        return None
    return "session/set_config_option", {
        "sessionId": session_id, "configId": str(option.get("id") or "thought_level"), "value": requested_level}


_INTERNAL_NOTICE_PREFIXES = (
    "[ASYNC DELEGATION", "[CONTEXT COMPACTION", "[OUT-OF-BAND",
    "[INTERNAL NOTIFICATION", "[CRONJOB", "[BACKGROUND",
)
_DELIVERY_DONE_RE = re.compile(r"^\[ASYNC DELEGATION (?:BATCH )?COMPLETE — ([A-Za-z0-9_.:-]+)\]", re.MULTILINE)
_DELIVERY_FAILED_RE = re.compile(r"^\[ASYNC DELEGATION TASK FAILED — ([A-Za-z0-9_.:-]+)", re.MULTILINE)
_DISPATCH_WAIT_NOTE = (
    "Results are delivered only after you END YOUR TURN: do anything that does not "
    "depend on them, then stop with a one-line status."
)
_DISPATCH_WAIT_NOTE_REPLACEMENT = (
    "Their results arrive later as a separate Hermes internal event named [ASYNC DELEGATION ...]; "
    "when that event is present in this transcript, act on the delivered results immediately "
    "instead of reporting that agents are still running."
)
_MAX_TOOL_ARGS_CHARS = 4000


def _render_tool_calls(tool_calls: Any) -> str:
    """Assistant ``tool_calls`` as transcript lines (ACP has no tool-call channel)."""
    if not isinstance(tool_calls, list):
        return ""
    lines = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(function.get("name") or call.get("name") or "unknown")
        arguments = function.get("arguments")
        if arguments is None:
            arguments = call.get("arguments")
        if isinstance(arguments, (dict, list)):
            arguments = json.dumps(arguments, ensure_ascii=False)
        arguments = str(arguments or "")
        if len(arguments) > _MAX_TOOL_ARGS_CHARS:
            arguments = f"{arguments[:_MAX_TOOL_ARGS_CHARS]}…[+{len(arguments) - _MAX_TOOL_ARGS_CHARS} chars]"
        lines.append(f"[assistant tool_call] {name}({arguments})")
    return "\n".join(lines)


def _is_internal_event(role: str, body: str) -> bool:
    """Hermes-injected notices are not human turns, whatever role they were stored under."""
    return role != "assistant" and body.lstrip().startswith(_INTERNAL_NOTICE_PREFIXES)


def _runtime_state_section(messages: list[Any]) -> str:
    """Authoritative status of finished/failed background delegations found in the transcript."""
    done: list[str] = []
    failed: list[str] = []
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        if role == "assistant":
            continue
        text = _render_message_content(message.get("content"))
        for ident in _DELIVERY_DONE_RE.findall(text):
            if ident not in done:
                done.append(ident)
        for ident in _DELIVERY_FAILED_RE.findall(text):
            if ident not in failed:
                failed.append(ident)
    if not done and not failed:
        return ""
    lines = ["Hermes runtime state (authoritative, newer than any assistant line that says work is still running):"]
    for ident in done:
        lines.append(f"- Background delegation {ident}: FINISHED. Its consolidated results are delivered below as a Hermes internal event.")
    for ident in failed:
        lines.append(f"- Background delegation {ident}: a task FAILED as reported in the transcript below.")
    lines.append("- Act on the delivered results now. Do not answer that subagents are still running or that you are waiting for them; those earlier assistant lines are stale.")
    return "\n".join(lines)


def _format_messages_as_prompt(
    messages: list[dict[str, Any]], model: str | None = None, tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None, *, bridge_mode: bool = False,
) -> str:
    # Deliberately no "requested model" line: the model is applied for real via ACP session/set_model;
    # a prompt-text mention makes a substituted backend model FALSELY self-identify as the requested
    # one. In bridge mode the tool schemas travel over MCP instead of the prompt.
    if bridge_mode:
        sections: list[str] = [*_PROMPT_PREAMBLE_BRIDGE]
        choice = tool_choice.strip() if isinstance(tool_choice, str) else ""
        if choice == "none":
            sections.append("Hermes tools are disabled for this turn; do not call MCP tools.")
        elif choice in ("required", "any"):
            sections.append("At least one Hermes MCP tool call is required for this turn.")
        elif isinstance(tool_choice, dict):
            function = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
            chosen = str(function.get("name") or tool_choice.get("name") or "").strip()
            if chosen:
                sections.append(f"Tool choice: only the Hermes MCP tool '{chosen}' is available for this turn.")
        if mcp_tools_from_request(tools, tool_choice):
            sections.append(_BRIDGE_TOOL_ROUTING_NOTE)
        else:
            sections.append(_BRIDGE_NO_TOOLS_ROUTING_NOTE)
    else:
        sections = [*_PROMPT_PREAMBLE, *_render_tool_bridge_sections(tools, tool_choice)]
    state = _runtime_state_section(messages)
    if state:
        sections.append(state)
    transcript: list[str] = []
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        body = _render_message_content(message.get("content"))
        if role == "assistant":
            calls = _render_tool_calls(message.get("tool_calls"))
            body = "\n\n".join(part for part in (body, calls) if part)
        if not body:
            continue
        body = body.replace(_DISPATCH_WAIT_NOTE, _DISPATCH_WAIT_NOTE_REPLACEMENT)
        if _is_internal_event(role, body):
            transcript.append(f"Hermes internal event (not user input):\n{body}")
        else:
            transcript.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{body}")
    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    last = messages[-1] if messages else None
    last_role = str(last.get("role") or "").strip().lower() if isinstance(last, dict) else ""
    last_body = _render_message_content(last.get("content")) if isinstance(last, dict) else ""
    if _is_internal_event(last_role, last_body):
        sections.append(
            "The latest transcript entry is a Hermes internal event, not a human message. "
            "Produce the answer from the delivered results now."
        )
    else:
        sections.append("Continue the conversation from the latest user request.")
    return "\n\n".join(section.strip() for section in sections if section and section.strip())


def _usage_from_prompt_result(result: Any) -> Any:
    """OpenAI-shaped usage from an ACP ``session/prompt`` result (``usage`` or ``_meta``), zeros when absent."""
    raw: dict[str, Any] = {}
    if isinstance(result, dict):
        usage = result.get("usage")
        if isinstance(usage, dict):
            raw = usage
        else:
            meta = result.get("_meta")
            turn = ((meta.get("antigravity") or {}).get("turnUsage")) if isinstance(meta, dict) else None
            raw = turn if isinstance(turn, dict) else {}

    def number(*keys: str) -> int:
        for key in keys:
            value = raw.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return 0

    prompt_tokens = number("inputTokens", "input_tokens", "prompt_tokens")
    completion_tokens = number("outputTokens", "output_tokens", "completion_tokens")
    total_tokens = number("totalTokens", "total_tokens") or prompt_tokens + completion_tokens
    cached = number("cachedReadTokens", "cached_read_tokens", "cached_tokens")
    return SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class _ToolCallTextFilter:
    """Filter complete or split ``<tool_call>`` blocks out of incrementally streamed text."""

    START = "<tool_call>"
    END = "</tool_call>"

    def __init__(self) -> None:
        self.buffer = ""
        self.in_block = False

    @staticmethod
    def _partial_suffix(text: str, marker: str) -> int:
        for size in range(min(len(text), len(marker) - 1), 0, -1):
            if text.endswith(marker[:size]):
                return size
        return 0

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self.buffer += text
        visible: list[str] = []
        while self.buffer:
            if self.in_block:
                end = self.buffer.find(self.END)
                if end < 0:
                    keep = self._partial_suffix(self.buffer, self.END)
                    self.buffer = self.buffer[-keep:] if keep else ""
                    break
                self.buffer = self.buffer[end + len(self.END):]
                self.in_block = False
                continue
            start = self.buffer.find(self.START)
            if start >= 0:
                visible.append(self.buffer[:start])
                self.buffer = self.buffer[start + len(self.START):]
                self.in_block = True
                continue
            keep = self._partial_suffix(self.buffer, self.START)
            if keep:
                visible.append(self.buffer[:-keep])
                self.buffer = self.buffer[-keep:]
            else:
                visible.append(self.buffer)
                self.buffer = ""
            break
        return "".join(visible)

    def finish(self) -> str:
        tail, self.buffer = self.buffer, ""
        return "" if self.in_block else tail


class _StreamingSink(list):
    """List the ACP message handler appends to; forwards each append to the stream queue."""

    def __init__(self, events: queue.Queue, kind: str) -> None:
        super().__init__()
        self._events = events
        self._kind = kind

    def append(self, item: Any) -> None:
        super().append(item)
        self._events.put((self._kind, str(item)))


def _stream_delta_chunk(*, model: str, content: str | None = None, reasoning: str | None = None,
                        tool_calls: list[Any] | None = None, finish_reason: str | None = None) -> Any:
    delta = SimpleNamespace(role="assistant", content=content, reasoning=reasoning,
                            reasoning_content=reasoning, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
        model=model, usage=None,
    )


def _stream_usage_chunk(model: str, usage: Any) -> Any:
    return SimpleNamespace(choices=[], model=model, usage=usage)


def _tool_call_deltas(tool_calls: list[Any]) -> list[Any]:
    return [SimpleNamespace(
        index=index, id=call.id, type="function",
        function=SimpleNamespace(name=call.function.name, arguments=call.function.arguments or "{}"),
    ) for index, call in enumerate(tool_calls)]


def _render_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip()
        return content["content"].strip() if isinstance(content.get("content"), str) else json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts = [item if isinstance(item, str) else item["text"].strip() for item in content if isinstance(item, str)
                 or (isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip())]
        return "\n".join(parts).strip()
    return str(content).strip()


def _ensure_path_within_cwd(path_text: str, cwd: str, *, verb: str) -> Path:
    # Raw-string check BEFORE resolve(): resolving an NT-namespace path is the NTLM-leak trigger.
    if nt_error := get_nt_namespace_error(path_text, verb=verb):
        raise PermissionError(nt_error)
    if not Path(path_text).is_absolute():
        raise PermissionError("ACP file-system paths must be absolute.")
    resolved, root = Path(path_text).resolve(), Path(cwd).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path '{resolved}' is outside the session cwd '{root}'.") from exc
    return resolved


def _effective_timeout(timeout: Any) -> float:
    """Normalise a float or httpx.Timeout-like object to wall-clock seconds (largest component wins)."""
    if isinstance(timeout, (int, float)):
        return float(timeout)
    candidates = [getattr(timeout, attr, None) for attr in ("read", "write", "connect", "pool", "timeout")]
    return max((float(v) for v in candidates if isinstance(v, (int, float))), default=_DEFAULT_TIMEOUT_SECONDS)


def _fs_read_text_file(params: dict[str, Any], cwd: str) -> Any:
    path = _ensure_path_within_cwd(str(params.get("path") or ""), cwd, verb="Read")
    if block_error := get_read_block_error(str(path)):
        raise PermissionError(block_error)
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        content = ""
    line, limit = params.get("line"), params.get("limit")
    if isinstance(line, int) and line > 1:
        end = line - 1 + limit if isinstance(limit, int) and limit > 0 else None
        content = "".join(content.splitlines(keepends=True)[line - 1:end])
    return {"content": redact_sensitive_text(content, force=True) if content else content}


def _fs_write_text_file(params: dict[str, Any], cwd: str) -> Any:
    path = _ensure_path_within_cwd(str(params.get("path") or ""), cwd, verb="Write")
    if denied := get_write_denied_error(str(path)):
        raise PermissionError(denied)
    if is_write_approval_required(str(path)):  # soft-gated for interactive tools; the ACP shim has no human channel → fail closed
        raise PermissionError(f"Write denied: '{path}' requires interactive approval and cannot be written through the ACP file bridge.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(params.get("content") or ""), encoding="utf-8")
    return None


_FS_HANDLERS = {"fs/read_text_file": _fs_read_text_file, "fs/write_text_file": _fs_write_text_file}


def _bridge_envelope(frame: dict[str, Any]) -> dict[str, Any] | None:
    raw_input, args = frame.get("rawInput"), frame.get("args")
    if isinstance(raw_input, dict) and isinstance(args, dict):
        return raw_input if raw_input == args else None
    if raw_input is not None and args is not None and isinstance(raw_input, dict) != isinstance(args, dict):
        return None
    return raw_input if isinstance(raw_input, dict) else args if isinstance(args, dict) else None


def _bridge_meta_matches(frame: dict[str, Any], server_name: str, tool_names: frozenset[str]) -> bool:
    meta = frame.get("_meta")
    if not isinstance(meta, dict) or meta.get("is_mcp_tool_call") is not True:
        return False
    mcp = meta.get("mcp")
    return isinstance(mcp, dict) and mcp.get("server") == server_name and mcp.get("tool") in tool_names


def _bridge_legacy_tool_name(frame: dict[str, Any], server_name: str, tool_names: frozenset[str]) -> str | None:
    """Strict meta-less bridge frame shapes measured on older Antigravity CLI builds."""
    name = frame.get("name")
    if not isinstance(name, str) or not name:
        return None
    if name == "call_mcp_tool":
        envelope = _bridge_envelope(frame)
        if not isinstance(envelope, dict):
            return None
        server, tool = envelope.get("ServerName"), envelope.get("ToolName")
        arguments = envelope.get("Arguments")
        if server != server_name or not isinstance(tool, str) or tool not in tool_names:
            return None
        if arguments is not None and not isinstance(arguments, dict):
            return None
        return tool
    prefix = f"mcp_{server_name}_"
    if name.startswith(prefix) and name[len(prefix):] in tool_names:
        return name[len(prefix):]
    return None


def _bridge_frame_is_ours(frame: dict[str, Any], bridge: ParkedMcpServer) -> bool:
    meta = frame.get("_meta")
    if isinstance(meta, dict) and meta:
        return _bridge_meta_matches(frame, bridge.server_name, bridge.tool_names)
    call_id = str(frame.get("toolCallId") or "").strip()
    if call_id and bridge.is_known_call(call_id):
        return True
    return _bridge_legacy_tool_name(frame, bridge.server_name, bridge.tool_names) is not None


def _bridge_permission_response(params: dict[str, Any], bridge: ParkedMcpServer) -> dict[str, Any] | None:
    """Allow only a verified MCP bridge call, and only its offered ``allow_once`` option."""
    tool_call = params.get("toolCall")
    if not isinstance(tool_call, dict):
        return None
    if not _bridge_frame_is_ours(tool_call, bridge):
        return None
    for option in params.get("options") if isinstance(params.get("options"), list) else []:
        if isinstance(option, dict) and option.get("kind") == "allow_once":
            option_id = option.get("optionId")
            if isinstance(option_id, str) and option_id.strip():
                bridge.note_approved_call(str(tool_call.get("toolCallId") or "").strip())
                return {"outcome": "selected", "optionId": option_id}
    return None


class _ACPSession:
    """One ACP child process with its initialized JSON-RPC session."""

    def __init__(
        self, client: ACPClient, timeout_seconds: float, *, allow_file_requests: bool = True,
        bridge_tools: list[dict[str, Any]] | None = None,
        review_cwd: str | None = None, cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.client = client
        self._review = review_cwd is not None
        self.review_config_check: Callable[[dict[str, Any]], None] | None = None
        self._cancelled = cancelled
        if self._review and (allow_file_requests or bridge_tools is not None):
            raise ValueError("An ACP review cannot expose files or a tool bridge.")
        self.allow_file_requests = allow_file_requests
        self.bridge: ParkedMcpServer | None = None
        self.bridge_signature = ""
        self.agent_capabilities: dict[str, Any] = {}
        if bridge_tools is not None:
            self.allow_file_requests = False
            self.bridge = ParkedMcpServer(
                bridge_tools,
                tool_timeout=client._bridge_tool_timeout,
                image_encoding=client._bridge_image_encoding,
            )
            self.bridge.start()
            self.bridge_signature = tools_signature(bridge_tools)
        self._closed = False
        self.idle_timer: threading.Timer | None = None
        self.session: dict[str, Any] = {}
        self._write_lock = threading.Lock()
        try:
            if self.bridge is not None:
                client._prepare_bridge_workspace()
            if review_cwd is not None:
                client._prepare_bridge_workspace(cwd=review_cwd)
                raw_process = client._spawn(cwd=review_cwd)
            else:
                raw_process = client._spawn()
        except BaseException:
            if self.bridge is not None:
                self.bridge.close()
                self.bridge = None
            raise
        self.proc = raw_process
        self._stdin = cast(IO[str], raw_process.stdin)  # _spawn refuses a process without pipes
        self._inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=40)

        def _pump(stream, sink) -> None:
            for line in stream or ():
                sink(line)

        self._stdout_pump = threading.Thread(
            target=_pump, args=(raw_process.stdout, lambda line: self._inbox.put(self._decode(line))), daemon=True)
        self._stdout_pump.start()
        self._stderr_pump = threading.Thread(
            target=_pump, args=(raw_process.stderr, lambda line: self._stderr_tail.append(line.rstrip("\n"))), daemon=True)
        self._stderr_pump.start()
        self._request_ids = iter(range(1, 1 << 62))
        # One budget for the WHOLE first session (initialize + session/new + first prompt):
        # a hung CLI must not get 2x the caller's timeout on the foreground /model path.
        self.deadline = time.monotonic() + timeout_seconds
        try:
            initialized = self.request(
                "initialize", _initialize_params(advertise_file_requests=self.allow_file_requests))
            if isinstance(initialized, dict) and isinstance(initialized.get("agentCapabilities"), dict):
                self.agent_capabilities = initialized["agentCapabilities"]
            session_params: dict[str, Any] = {"cwd": review_cwd or client._acp_cwd, "mcpServers": []}
            if self.bridge is not None:
                session_params["mcpServers"] = [self.bridge.acp_mcp_server_config()]
                if client._session_meta:
                    meta = expand_session_meta(client._session_meta, self.bridge.server_name)
                    if meta:
                        session_params["_meta"] = meta
            session = self.request("session/new", session_params) or {}
            if not str(session.get("sessionId") or "").strip():
                raise RuntimeError(f"{client.label} did not return a sessionId.")
            self.session = session
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _decode(line: str) -> dict[str, Any]:
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {"raw": line.rstrip("\n")}

    def alive(self) -> bool:
        return not self._closed and self.proc.poll() is None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        timer, self.idle_timer = self.idle_timer, None
        if timer is not None:
            timer.cancel()
        bridge, self.bridge = self.bridge, None
        if bridge is not None:
            bridge.close()
        self.client._release_process(self.proc)

    def cancel_prompt(self) -> None:
        """Best-effort ACP ``session/cancel`` notification for the current session."""
        session_id = str(self.session.get("sessionId") or "").strip()
        if not session_id or not self.alive():
            return
        try:
            with self._write_lock:
                _send_line(self.proc, self._stdin, {
                    "jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": session_id}})
        except OSError:
            pass

    def _check_review_frame(self, msg: dict[str, Any], request_id: int, method: str) -> None:
        """Never enter a permission, tool or file handler during a text-only exchange."""
        if "method" not in msg:
            if type(msg.get("id")) is not int or msg["id"] != request_id:
                raise ValueError("Unexpected ACP review response.")
            return
        params = msg.get("params") or {}
        update = params.get("update") or {}
        kind = update.get("sessionUpdate")
        if ("id" in msg or "result" in msg or "error" in msg or msg["method"] != "session/update"
                or not self.session or params.get("sessionId") != self.session["sessionId"]):
            raise ValueError("Unexpected ACP review request or update.")
        if kind == "config_option_update" and self.review_config_check is not None:
            self.review_config_check(update)
            return
        if kind not in {"agent_message_chunk", "agent_thought_chunk", "usage_update",
                        "available_commands_update", "session_info_update"}:
            raise ValueError("Unexpected ACP review request or update.")
        if kind == "agent_message_chunk":
            content = update.get("content") or {}
            if method != "session/prompt" or content.get("type") != "text" or not isinstance(content.get("text"), str):
                raise ValueError("Unexpected ACP review content.")

    def request(self, method: str, params: dict[str, Any], *, text_parts: list[str] | None = None,
                reasoning_parts: list[str] | None = None) -> Any:
        client = self.client
        proc = self.proc
        request_id = next(self._request_ids)
        with self._write_lock:
            if self._review and (time.monotonic() >= self.deadline or (self._cancelled and self._cancelled())):
                raise TimeoutError("ACP review stopped before the request.")
            _send_line(proc, self._stdin, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        exit_deadline = None
        while True:
            now = time.monotonic()
            limit = min(self.deadline, exit_deadline or self.deadline)
            if now >= limit or (self._cancelled and self._cancelled()):
                break
            if exit_deadline is None and proc.poll() is not None:
                # A CLI that replies and exits can be seen dead before the pump queues its
                # last lines; keep reading what it wrote before calling it an early exit.
                exit_deadline = time.monotonic() + 1.0
            try:
                msg = self._inbox.get(timeout=min(0.1, max(0.01, limit - now)))
            except queue.Empty:
                # Check the queue only after seeing the pump finish: its last put can land
                # between this get's timeout and is_alive(), so a dead pump alone is not EOF.
                if exit_deadline is not None and not self._stdout_pump.is_alive() and self._inbox.empty():
                    break
                continue
            if self._review:
                self._check_review_frame(msg, request_id, method)
            if self.bridge is not None:
                handled = client._handle_server_message(
                    msg, process=proc, cwd=client._acp_cwd, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, allow_file_requests=self.allow_file_requests,
                    bridge=self.bridge,
                )
            else:
                handled = client._handle_server_message(
                    msg, process=proc, cwd=client._acp_cwd, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, allow_file_requests=self.allow_file_requests,
                )
            if handled or msg.get("id") != request_id:
                continue
            if "error" in msg:
                raise RuntimeError(client._request_error(method, msg.get("error") or {}))
            return msg.get("result")
        if proc.poll() is not None:
            # The pump can still hold the crash text when poll() first sees the exit; reading
            # it too early turned a dead CLI into a TimeoutError, which retries differently.
            self._stderr_pump.join(timeout=1.0)
            stderr_text = "\n".join(self._stderr_tail).strip()
            if (vendor_error := client.early_exit_error(stderr_text)) is not None:
                raise RuntimeError(vendor_error)
            raise RuntimeError(f"{client.label} process exited early: {stderr_text or f'exit code {proc.returncode}'}")
        raise TimeoutError(f"Timed out waiting for {client.label} response to {method}.")


class _BridgeTurn:
    """One ACP prompt kept alive across Hermes MCP tool rounds."""

    def __init__(self, client: ACPClient, session: _ACPSession, *, timeout_seconds: float) -> None:
        self.client = client
        self.session = session
        self.session_id = str(session.session.get("sessionId") or "").strip()
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.deferred: list[tuple[str, Any]] = []
        self.pending_calls: dict[str, ParkedCall] = {}
        self._pending_lock = threading.Lock()
        self.result: Any = None
        self.error: BaseException | None = None
        self.fatal_error: str | None = None
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.worker: threading.Thread | None = None
        self._aborted = False

    def _on_parked_call(self, call: ParkedCall) -> None:
        call_id = f"hermes_mcp_{uuid.uuid4().hex}"
        with self._pending_lock:
            self.pending_calls[call_id] = call
        # Hermes may spend real time executing the tool; do not let the ACP prompt request
        # time out while it is parked on the MCP response.
        self.session.deadline = max(
            self.session.deadline, time.monotonic() + self.client._bridge_tool_timeout + 60.0)
        self.events.put(("tool_call", {
            "id": call_id, "name": call.name,
            "arguments": json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")),
        }))

    def _on_foreign_tool(self, update: dict[str, Any]) -> None:
        title = str(update.get("title") or update.get("toolCallId") or "native tool")[:120]
        name = str(update.get("name") or "").strip()
        label = f"{name} ({title})" if name and title else (name or title)
        message = f"ACP agent tried to execute a native tool outside the Hermes MCP bridge: {label}"
        self.fatal_error = message
        self.session.cancel_prompt()
        with self._pending_lock:
            calls = list(self.pending_calls.values())
            self.pending_calls.clear()
        for call in calls:
            call.fail(message)
        self.events.put(("fatal", message))

    def start(self, prompt_blocks: list[dict[str, Any]]) -> None:
        bridge = self.session.bridge
        if bridge is None:
            raise RuntimeError("MCP bridge session has no bridge server.")
        bridge.set_on_call(self._on_parked_call)
        bridge.set_on_foreign_tool(self._on_foreign_tool)
        text_sink = _StreamingSink(self.events, "text")
        reasoning_sink = _StreamingSink(self.events, "reasoning")
        self.text_parts = text_sink
        self.reasoning_parts = reasoning_sink
        prompt = {"sessionId": self.session_id, "prompt": prompt_blocks}

        def worker() -> None:
            try:
                self.result = self.session.request(
                    "session/prompt", prompt, text_parts=text_sink, reasoning_parts=reasoning_sink)
            except BaseException as exc:  # health: allow BLE001 -- handed to the caller thread
                self.error = exc
            finally:
                self.events.put(("done", None))

        self.worker = threading.Thread(target=worker, name=f"acp-bridge-{self.session_id}", daemon=True)
        self.worker.start()

    def deliver_results(self, messages: list[dict[str, Any]]) -> int:
        delivered = 0
        for message in messages:
            if not isinstance(message, dict) or str(message.get("role") or "").strip().lower() != "tool":
                continue
            call_id = str(message.get("tool_call_id") or "").strip()
            if not call_id:
                continue
            with self._pending_lock:
                call = self.pending_calls.pop(call_id, None)
            if call is None:
                continue
            text, images = extract_tool_result_payload(message.get("content"))
            call.respond(text, images, is_error=bool(message.get("is_error")))
            delivered += 1
        return delivered

    def abort(self, reason: str) -> None:
        if self._aborted:
            return
        self._aborted = True
        if self.fatal_error is None:
            self.fatal_error = reason
        self.session.cancel_prompt()
        with self._pending_lock:
            calls = list(self.pending_calls.values())
            self.pending_calls.clear()
        for call in calls:
            call.fail(reason)
        self.events.put(("fatal", reason))
        self.session.close()


class ACPClient:
    """Minimal OpenAI-client-compatible facade over one ACP agent CLI spoken to on stdio.

    Construct it with the resolved ``command``/``args`` (what
    ``resolve_external_process_provider_credentials`` returns for the provider); the class
    attributes below are only the fallback when a caller passes neither.
    """

    # Declared for agent/auxiliary_client.py: this shim drives an ACP subprocess over stdio, so it is
    # already a complete client (never re-dispatch through a wire adapter) and async-safe as-is.
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    #: Binary and argv tail used when the caller passes no command/args; env vars win, in order.
    default_command: str = ""
    default_args: tuple[str, ...] = ()
    command_env_vars: tuple[str, ...] = ()
    args_env_var: str = ""
    #: Env var naming the ACP session mode id to select (empty = keep the agent default).
    mode_env_var: str = ""
    #: Env var naming the ACP ``thought_level`` config value to select (empty = keep the agent default).
    thought_level_env_var: str = ""
    #: Env var opting into answering native permission requests: only ``allow-once`` selects the
    #: request's offered ``allow_once`` option; anything else (including unset) cancels.
    permission_env_var: str = ""
    #: ``base_url`` reported when none is passed (an ``acp://`` marker, never dialled).
    marker_base_url: str = "acp://agent"
    #: Model id meaning "the session default": never sent as a model selection.
    placeholder_model: str = "acp"
    #: Product name in errors and log lines.
    label: str = "ACP"
    #: Error text after "Could not start <label> command '<cmd>'." (default names ``command_env_vars``).
    missing_command_hint: str = ""
    #: Sentence appended when the agent answers a request with ACP's auth-required error (code -32000),
    #: e.g. the CLI's own login command; None = the agent's message alone.
    auth_required_hint: str | None = None
    #: Error text after the ``--acp`` probe rejects the CLI.
    unsupported_transport_hint: str = (
        "Either install a CLI release that supports --acp, or point the provider at a working command/args pair.")

    def model_entry_disabled(self, entry: dict[str, Any]) -> bool:
        """True when an advertised model entry is unavailable to this account (vendor ``_meta``)."""
        return False

    def early_exit_error(self, stderr_text: str) -> str | None:
        """Error message for a CLI that exited before answering, or None for the generic one."""
        return None

    def enable_runtime_overrides(self) -> None:
        """Opt into profile-scoped ``/acp`` runtime overrides for mode and thought level.

        Clients only read the runtime store after this call; profiles without the
        hook keep the environment/default behavior unchanged.
        """
        self._runtime_overrides_enabled = True

    def _runtime_override(self, key: str) -> str | None:
        if not getattr(self, "_runtime_overrides_enabled", False):
            return None
        from agent import acp_runtime

        return acp_runtime.get_override(key)

    def session_mode(self) -> str | None:
        """ACP mode id to select after ``session/new``, or None to keep the agent default.

        The id must be one the session advertises (``modes.availableModes`` or the ACP v1
        ``mode`` config option); an unavailable mode is logged and ignored. Applied after
        model selection, which may reset other config options. Prefers a profile runtime
        override when :meth:`enable_runtime_overrides` was called, else the value of
        ``mode_env_var`` when that class attribute is set.
        """
        if not self.mode_env_var:
            return None
        override = self._runtime_override("mode")
        return override if override else os.getenv(self.mode_env_var, "").strip()

    def thought_level(self) -> str | None:
        """ACP ``thought_level`` value to select after ``session/new``, or None to keep the default.

        The value must be one the session advertises in its ``thought_level`` config option; an
        unavailable level is logged and ignored. Applied after model and mode selection.
        Prefers a profile runtime override when :meth:`enable_runtime_overrides` was called,
        else the value of ``thought_level_env_var`` when that class attribute is set.
        """
        if not self.thought_level_env_var:
            return None
        override = self._runtime_override("thought_level")
        return override if override else os.getenv(self.thought_level_env_var, "").strip()

    def permission_response(self, params: dict[str, Any]) -> dict[str, Any] | None:
        """ACP permission outcome for an agent's ``session/request_permission``, or None to cancel.

        Return an ACP ``RequestPermissionOutcome`` such as ``{"outcome": "selected",
        "optionId": "<offered id>"}`` or ``{"outcome": "cancelled"}``. ``params`` is the raw
        request (``toolCall``, ``options``, ...). By default every request is cancelled: Hermes
        has no human approval channel on this path. When ``permission_env_var`` names an
        environment variable set to exactly ``allow-once``, the request's offered
        ``allow_once`` option is selected; ``allow_always`` options are never selected, and a
        request without an ``allow_once`` option still cancels. Subclasses may override.
        Raising or returning an invalid outcome also cancels (fail closed).
        """
        policy = os.getenv(self.permission_env_var, "").strip().lower() if self.permission_env_var else ""
        if policy != "allow-once":
            return None
        options = params.get("options") if isinstance(params, dict) else None
        for option in options if isinstance(options, list) else []:
            if isinstance(option, dict) and option.get("kind") == "allow_once":
                option_id = option.get("optionId")
                if isinstance(option_id, str) and option_id.strip():
                    return {"outcome": "selected", "optionId": option_id}
        return None

    def _resolve_command(self) -> str:
        return next((v for name in self.command_env_vars if (v := os.getenv(name, "").strip())), "") or self.default_command

    def _resolve_args(self) -> list[str]:
        override = os.getenv(self.args_env_var, "").strip() if self.args_env_var else ""
        return shlex.split(override) or list(self.default_args)

    def _request_error(self, method: str, err: Any) -> str:
        text = f"{self.label} {method} failed: {(err.get('message') if isinstance(err, dict) else None) or err}"
        auth_required = isinstance(err, dict) and err.get("code") == _ACP_AUTH_REQUIRED
        return f"{text} {self.auth_required_hint}" if auth_required and self.auth_required_hint else text

    def _missing_command_hint(self) -> str:
        if self.missing_command_hint:
            return self.missing_command_hint
        return f"Install the agent CLI or set {'/'.join(self.command_env_vars)}." if self.command_env_vars else "Install the agent CLI."

    def __init__(
        self, *, api_key: str | None = None, base_url: str | None = None, default_headers: dict[str, str] | None = None,
        acp_command: str | None = None, acp_args: list[str] | None = None, acp_cwd: str | None = None, command: str | None = None,
        args: list[str] | None = None, process_env: Callable[[], dict[str, str]] | None = None,
        select_model: bool = True, timeout_cap: float | None = None,
        mcp_bridge: bool = False, session_meta: Mapping[str, Any] | None = None,
        bridge_tool_timeout: float = 170.0, bridge_workspace_files: Mapping[str, str] | None = None,
        max_prompt_bytes: int | None = None,
        bridge_image_encoding: str = "image",
        **_: Any,
    ):
        self.api_key, self.base_url = api_key or self.placeholder_model, base_url or self.marker_base_url
        self._default_headers = dict(default_headers or {})
        self._process_env = process_env or _build_subprocess_env
        self._select_model = select_model
        self._timeout_cap = timeout_cap
        self._mcp_bridge = bool(mcp_bridge)
        self._session_meta = dict(session_meta or {})
        self._bridge_tool_timeout = max(1.0, float(bridge_tool_timeout))
        self._max_prompt_bytes = _validate_max_prompt_bytes(max_prompt_bytes)
        if bridge_image_encoding not in BRIDGE_IMAGE_ENCODINGS:
            raise ValueError(
                f"ACP bridge_image_encoding must be one of {sorted(BRIDGE_IMAGE_ENCODINGS)}, "
                f"got {bridge_image_encoding!r}"
            )
        self._bridge_image_encoding = bridge_image_encoding
        if bridge_workspace_files is None:
            self._bridge_workspace_files: dict[str, str] = {}
        elif not isinstance(bridge_workspace_files, Mapping):
            raise ValueError("ACP bridge_workspace_files must be a mapping")
        else:
            self._bridge_workspace_files = {}
            for rel, content in bridge_workspace_files.items():
                _bridge_workspace_relpath(rel)
                if not isinstance(content, str):
                    raise ValueError("ACP bridge_workspace_files must map relative paths to strings")
                self._bridge_workspace_files[str(rel)] = content
        self._bridge_workspace_lock = threading.Lock()
        self._acp_command = acp_command or command or self._resolve_command()
        self._acp_args = list(acp_args or args or self._resolve_args())
        # The session's workspace, not the process cwd: under the gateway every turn runs in
        # the daemon (or a managed worker) whose own cwd is unrelated to the client's.
        self._acp_cwd = str(Path(acp_cwd or resolve_agent_cwd()).resolve())
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        self.is_closed = False
        # Clients are cached and shared across concurrent callers (auxiliary tasks, async
        # dispatch), so several ACP sessions can be live on one instance. Track every live
        # child — a single slot would let one session's teardown kill a sibling's process
        # while its own leaked.
        self._active_processes: set[subprocess.Popen[str]] = set()
        self._active_process_lock = threading.Lock()
        self._idle_sessions: list[_ACPSession] = []
        self._idle_sessions_lock = threading.Lock()
        self._bridge_turns: list[_BridgeTurn] = []
        self._bridge_turns_lock = threading.Lock()
        # Per-thread turn usage from the last ``session/prompt`` result (shared clients run concurrently).
        self._turn_usage = threading.local()

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()

    def _release_process(self, proc: subprocess.Popen[str]) -> None:
        """Reap one session's own child. ``is_closed`` flips only when the last live
        session drains — marking it while siblings still run would tell lifecycle code
        to rebuild a client that is mid-request."""
        with self._active_process_lock:
            self._active_processes.discard(proc)
            if not self._active_processes:
                self.is_closed = True
        self._terminate_process(proc)

    def close(self) -> None:
        with self._bridge_turns_lock:
            turns, self._bridge_turns = tuple(self._bridge_turns), []
        for turn in turns:
            turn.abort("ACP client closed")
        with self._idle_sessions_lock:
            idle, self._idle_sessions = tuple(self._idle_sessions), []
        for sess in idle:
            sess.close()
        with self._active_process_lock:
            procs, self._active_processes = tuple(self._active_processes), set()
        self.is_closed = True
        for proc in procs:
            self._terminate_process(proc)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _create_chat_completion(
        self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None, timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None, tool_choice: Any = None, stream: bool = False, **_: Any,
    ) -> Any:
        seconds = _effective_timeout(timeout)
        if self._timeout_cap is not None:
            seconds = min(seconds, self._timeout_cap)
        if self._mcp_bridge:
            return self._create_bridge_chat_completion(
                model=model, messages=messages or [], seconds=seconds, tools=tools, tool_choice=tool_choice, stream=stream)
        prompt_text = _format_messages_as_prompt(messages or [], model=model, tools=tools, tool_choice=tool_choice)
        _check_prompt_byte_limit(prompt_text, self._max_prompt_bytes)
        if stream and self._can_stream_prompt():
            return self._stream_chat_completion(
                prompt_text=prompt_text, model=model, timeout_seconds=seconds)
        self._turn_usage.value = None
        response_text, reasoning = self._run_prompt(
            prompt_text, timeout_seconds=seconds, model=model)
        # Subclasses overriding ``_run_prompt`` keep the 2-tuple contract and report zero usage.
        usage = getattr(self._turn_usage, "value", None) or _usage_from_prompt_result(None)
        tool_calls, cleaned_text = _extract_tool_calls_from_text(response_text)
        message = SimpleNamespace(
            content=cleaned_text, tool_calls=tool_calls, reasoning=reasoning or None, reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
            usage=usage,
            model=model or self.placeholder_model,
        )
        return _completion_to_stream_chunks(completion) if stream else completion

    def _create_bridge_chat_completion(
        self, *, model: str | None, messages: list[dict[str, Any]], seconds: float,
        tools: list[dict[str, Any]] | None, tool_choice: Any, stream: bool,
    ) -> Any:
        """Start or continue a Parked-MCP turn; return stream chunks or one OpenAI completion."""
        self._turn_usage.value = None
        turn = self._find_bridge_turn(messages)
        if turn is not None:
            turn.deliver_results(messages)
            turn.session.deadline = max(turn.session.deadline, time.monotonic() + seconds)
        else:
            rendered_text = _format_messages_as_prompt(
                messages, model=model, tools=tools, tool_choice=tool_choice, bridge_mode=True)
            _check_prompt_byte_limit(rendered_text, self._max_prompt_bytes)
            effective_tools = mcp_tools_from_request(tools, tool_choice)
            sess = self._acquire_bridge_session(seconds, effective_tools)
            turn = None
            try:
                self._apply_model_selection(sess.session, sess.request, model)
                self._apply_session_mode(sess.session, sess.request)
                self._apply_thought_level(sess.session, sess.request)
                prompt_blocks = self._bridge_prompt_blocks(
                    sess, messages, model, tools, tool_choice, rendered_text=rendered_text)
                turn = _BridgeTurn(self, sess, timeout_seconds=seconds)
                with self._bridge_turns_lock:
                    self._bridge_turns.append(turn)
                turn.start(prompt_blocks)
            except BaseException:
                if turn is not None:
                    self._abort_bridge_turn(turn, "failed to start ACP bridge turn")
                else:
                    sess.close()
                raise
        chunks = self._bridge_stream_chunks(turn, model or self.placeholder_model)
        if stream:
            return chunks
        return self._completion_from_bridge_chunks(chunks, model)

    def _bridge_prompt_blocks(
        self, session: _ACPSession, messages: list[dict[str, Any]], model: str | None,
        tools: list[dict[str, Any]] | None, tool_choice: Any,
        *, rendered_text: str | None = None,
    ) -> list[dict[str, Any]]:
        text = (
            rendered_text
            if rendered_text is not None
            else _format_messages_as_prompt(
                messages, model=model, tools=tools, tool_choice=tool_choice, bridge_mode=True)
        )
        capabilities = session.agent_capabilities.get("promptCapabilities")
        capabilities = capabilities if isinstance(capabilities, dict) else {}
        last_user = next(
            (m for m in reversed(messages) if isinstance(m, dict) and str(m.get("role") or "").strip().lower() == "user"),
            None,
        )
        media_blocks, notes = prompt_media_blocks(
            last_user.get("content") if isinstance(last_user, dict) else None,
            allow_image=bool(capabilities.get("image")), allow_audio=bool(capabilities.get("audio")),
        )
        if notes:
            text += "\n\n" + "\n".join(notes)
        _check_prompt_byte_limit(text, self._max_prompt_bytes)
        return [{"type": "text", "text": text}, *media_blocks]

    def _find_bridge_turn(self, messages: list[dict[str, Any]]) -> _BridgeTurn | None:
        tool_ids = {
            str(m.get("tool_call_id") or "").strip()
            for m in messages
            if isinstance(m, dict) and str(m.get("role") or "").strip().lower() == "tool"
        }
        tool_ids.discard("")
        if not tool_ids:
            return None
        with self._bridge_turns_lock:
            turns = list(self._bridge_turns)
        for turn in reversed(turns):
            with turn._pending_lock:
                if any(call_id in turn.pending_calls for call_id in tool_ids):
                    return turn
        return None

    def _next_bridge_event(self, turn: _BridgeTurn) -> tuple[str, Any]:
        if turn.deferred:
            return turn.deferred.pop(0)
        return turn.events.get()

    def _collect_bridge_calls(self, turn: _BridgeTurn, first: dict[str, Any]) -> list[dict[str, Any]]:
        calls = [first]
        deadline = time.monotonic() + _BRIDGE_COLLECT_WINDOW_SECONDS
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                kind, payload = turn.events.get(timeout=min(remaining, 0.02))
            except queue.Empty:
                continue
            if kind == "tool_call":
                calls.append(payload)
            else:
                turn.deferred.append((kind, payload))
        return calls

    def _bridge_stream_chunks(self, turn: _BridgeTurn, model_name: str) -> Iterator[Any]:
        """Stream one Hermes model response; a parked MCP call ends the response at tool_calls."""
        while True:
            kind, payload = self._next_bridge_event(turn)
            if kind == "text":
                if payload:
                    yield _stream_delta_chunk(model=model_name, content=str(payload))
            elif kind == "reasoning":
                if payload:
                    yield _stream_delta_chunk(model=model_name, reasoning=str(payload))
            elif kind == "tool_call":
                calls = self._collect_bridge_calls(turn, payload)
                tool_calls = [
                    _build_openai_tool_call(call_id=str(call["id"]), name=str(call["name"]), arguments=str(call["arguments"]))
                    for call in calls
                ]
                yield _stream_delta_chunk(
                    model=model_name, tool_calls=_tool_call_deltas(tool_calls), finish_reason="tool_calls")
                return
            elif kind == "fatal":
                message = str(payload)
                self._abort_bridge_turn(turn, message)
                raise RuntimeError(message)
            else:  # done
                if turn.worker is not None:
                    turn.worker.join(timeout=5.0)
                if turn.fatal_error:
                    message = turn.fatal_error
                    self._abort_bridge_turn(turn, message)
                    raise RuntimeError(message)
                if turn.error is not None:
                    error = turn.error
                    self._finish_bridge_turn(turn, reusable=False)
                    raise error
                usage = _usage_from_prompt_result(turn.result if isinstance(turn.result, dict) else None)
                self._turn_usage.value = usage
                full_text = "".join(str(part) for part in turn.text_parts)
                tool_calls, _cleaned = _extract_tool_calls_from_text(full_text)
                if tool_calls:
                    self._finish_bridge_turn(turn, reusable=True)
                    yield _stream_delta_chunk(
                        model=model_name, tool_calls=_tool_call_deltas(tool_calls), finish_reason="tool_calls")
                else:
                    self._finish_bridge_turn(turn, reusable=True)
                    yield _stream_delta_chunk(model=model_name, finish_reason="stop")
                yield _stream_usage_chunk(model_name, usage)
                return

    def _completion_from_bridge_chunks(self, chunks: Iterator[Any], model: str | None) -> Any:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[Any] = []
        finish_reason: str | None = None
        usage = _usage_from_prompt_result(None)
        for chunk in chunks:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            for choice in getattr(chunk, "choices", []) or []:
                delta = choice.delta
                if getattr(delta, "content", None):
                    content_parts.append(str(delta.content))
                if getattr(delta, "reasoning", None):
                    reasoning_parts.append(str(delta.reasoning))
                for call in getattr(delta, "tool_calls", None) or []:
                    function = call.function
                    tool_calls.append(_build_openai_tool_call(
                        call_id=str(call.id), name=str(function.name), arguments=str(function.arguments)))
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        message = SimpleNamespace(
            content="".join(content_parts).strip(), tool_calls=tool_calls,
            reasoning="".join(reasoning_parts) or None,
            reasoning_content="".join(reasoning_parts) or None, reasoning_details=None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=message, finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"))],
            usage=usage, model=model or self.placeholder_model,
        )

    def _finish_bridge_turn(self, turn: _BridgeTurn, *, reusable: bool) -> None:
        with self._bridge_turns_lock:
            if turn in self._bridge_turns:
                self._bridge_turns.remove(turn)
        if turn.session.bridge is not None:
            turn.session.bridge.set_on_call(None)
            turn.session.bridge.set_on_foreign_tool(None)
        if reusable and not turn._aborted and turn.session.alive():
            self._release_prompt_session(turn.session, reusable=True)
        else:
            turn.session.close()

    def _abort_bridge_turn(self, turn: _BridgeTurn, reason: str) -> None:
        with self._bridge_turns_lock:
            if turn in self._bridge_turns:
                self._bridge_turns.remove(turn)
        turn.abort(reason)

    def _prepare_bridge_workspace(self, *, cwd: str | None = None) -> None:
        """Create provider-declared bridge files lazily, never overwriting a different file."""
        if not self._bridge_workspace_files:
            return
        root = Path(cwd or self._acp_cwd).resolve()
        with self._bridge_workspace_lock:
            for rel, content in self._bridge_workspace_files.items():
                path = _bridge_workspace_relpath(rel)
                target = root.joinpath(*path.parts)
                if not target.resolve(strict=False).is_relative_to(root):
                    raise ValueError(f"ACP bridge workspace path escapes the session workspace: {rel!r}")
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.parent.resolve().is_relative_to(root):
                        raise ValueError(f"ACP bridge workspace path escapes the session workspace: {rel!r}")
                    try:
                        with open(target, "x", encoding="utf-8") as handle:
                            handle.write(content)
                    except FileExistsError:
                        if not target.is_file():
                            raise RuntimeError(
                                f"{self.label} bridge workspace path already exists and is not a file: {rel}") from None
                        try:
                            existing = target.read_text(encoding="utf-8-sig")
                        except OSError as exc:
                            raise RuntimeError(
                                f"{self.label} bridge workspace file is unreadable: {rel}: {exc}") from exc
                        if existing != content:
                            raise RuntimeError(
                                f"{self.label} bridge workspace file already exists with different content: {rel}"
                            ) from None
                except OSError as exc:
                    raise RuntimeError(f"{self.label} could not prepare bridge workspace file {rel}: {exc}") from exc

    def _spawn(self, *, cwd: str | None = None) -> subprocess.Popen[str]:
        # Fast-fail when the CLI rejects --acp (else the parent waits the full child timeout for stdout that
        # never arrives). ``None`` falls through to the spawn's established start error.
        env = self._process_env()
        if _acp_supported(self._acp_command, self._acp_args, env=env) is False:
            preview = " ".join(self._acp_args[:3]) if self._acp_args else "(none)"
            raise RuntimeError(
                f"ACP transport not supported by '{self._acp_command}': `{preview}` is rejected as an unknown option. This "
                "usually means the CLI is an older release (e.g. Claude Code v2.x) or a different tool than expected. "
                + self.unsupported_transport_hint
            )
        try:
            from hermes_cli._subprocess_compat import windows_hide_flags  # hide the Windows console flash (#56747); pipes intact for the ACP wire

            # Hide the console the CLI child would otherwise flash on Windows (#56747). Hide-only — stdio
            # pipes stay intact for the ACP wire.
            proc = subprocess.Popen(
                [self._acp_command] + self._acp_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding='utf-8', errors='replace', bufsize=1, cwd=cwd or self._acp_cwd, env=env,
                creationflags=windows_hide_flags(),
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start {self.label} command '{self._acp_command}'. {self._missing_command_hint()}") from exc
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError(f"{self.label} process did not expose stdin/stdout pipes.")
        with self._active_process_lock:
            self._active_processes.add(proc)
            self.is_closed = False
        return proc

    @contextlib.contextmanager
    def _session(
        self, timeout_seconds: float, *, allow_file_requests: bool = True
    ) -> Iterator[tuple[dict[str, Any], Callable[..., Any]]]:
        """Start one short-lived ACP process and yield its ``session/new`` result plus request callable."""
        sess = _ACPSession(self, timeout_seconds, allow_file_requests=allow_file_requests)
        try:
            yield sess.session, sess.request
        finally:
            sess.close()

    def _acquire_prompt_session(self, timeout_seconds: float) -> _ACPSession:
        """Reuse an idle live session for the same client or start a fresh one."""
        while True:
            with self._idle_sessions_lock:
                sess = self._idle_sessions.pop() if self._idle_sessions else None
            if sess is None:
                return _ACPSession(self, timeout_seconds)
            timer, sess.idle_timer = sess.idle_timer, None
            if timer is not None:
                timer.cancel()
            if sess.alive():
                sess.deadline = time.monotonic() + timeout_seconds
                return sess
            sess.close()

    def _acquire_bridge_session(self, timeout_seconds: float, tools: list[dict[str, Any]]) -> _ACPSession:
        """Reuse an idle bridge session only when it exposes the same MCP tool set."""
        signature = tools_signature(tools)
        while True:
            with self._idle_sessions_lock:
                match = next(
                    (i for i, s in enumerate(self._idle_sessions)
                     if s.bridge is not None and s.bridge_signature == signature),
                    None,
                )
                sess = self._idle_sessions.pop(match) if match is not None else None
            if sess is None:
                return _ACPSession(self, timeout_seconds, bridge_tools=tools)
            timer, sess.idle_timer = sess.idle_timer, None
            if timer is not None:
                timer.cancel()
            if sess.alive():
                sess.deadline = time.monotonic() + timeout_seconds
                return sess
            sess.close()

    def _release_prompt_session(self, sess: _ACPSession, *, reusable: bool) -> None:
        """Keep a healthy idle session (bounded, TTL-reaped); close it otherwise."""
        if reusable and sess.alive() and not self.is_closed:
            with self._idle_sessions_lock:
                if len(self._idle_sessions) < _ACP_MAX_IDLE_SESSIONS:
                    self._idle_sessions.append(sess)
                    timer = threading.Timer(
                        _ACP_SESSION_IDLE_TTL_SECONDS, self._expire_idle_session, args=(sess,))
                    timer.daemon = True
                    sess.idle_timer = timer
                    timer.start()
                    return
        sess.close()

    def _expire_idle_session(self, sess: _ACPSession) -> None:
        with self._idle_sessions_lock:
            if sess not in self._idle_sessions:
                return
            self._idle_sessions.remove(sess)
            sess.idle_timer = None
        sess.close()

    @contextlib.contextmanager
    def _prompt_session(self, timeout_seconds: float) -> Iterator[tuple[dict[str, Any], Callable[..., Any]]]:
        sess = self._acquire_prompt_session(timeout_seconds)
        reusable = False
        try:
            yield sess.session, sess.request
            reusable = True
        finally:
            self._release_prompt_session(sess, reusable=reusable)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return the enabled models advertised by a short-lived authenticated ACP session."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            return _session_model_ids(session, self.model_entry_disabled)

    def _can_stream_prompt(self) -> bool:
        """True when the stock prompt loop can stream live ACP updates without breaking overrides."""
        return (
            "_run_prompt" not in self.__dict__
            and type(self)._run_prompt is ACPClient._run_prompt
            and type(self)._handle_server_message is ACPClient._handle_server_message
        )

    def _stream_chat_completion(self, *, prompt_text: str, model: str | None, timeout_seconds: float) -> Iterator[Any]:
        """Stream live ``session/update`` chunks as OpenAI deltas; parse tool calls at turn end."""
        model_name = model or self.placeholder_model
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._turn_usage.value = None
        with self._prompt_session(timeout_seconds) as (session, request):
            session_id = str(session.get("sessionId") or "").strip()
            self._apply_model_selection(session, request, model)
            self._apply_session_mode(session, request)
            self._apply_thought_level(session, request)
            text_parts = _StreamingSink(events, "text")
            reasoning_parts = _StreamingSink(events, "reasoning")
            prompt = {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]}
            outcome: dict[str, Any] = {}

            def _worker() -> None:
                try:
                    outcome["result"] = request(
                        "session/prompt", prompt, text_parts=text_parts, reasoning_parts=reasoning_parts)
                except Exception as exc:  # health: allow BLE001 -- stored and re-raised on the generator thread
                    outcome["error"] = exc
                finally:
                    events.put(("done", None))

            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()
            text_filter = _ToolCallTextFilter()
            while True:
                kind, payload = events.get()
                if kind == "text":
                    visible = text_filter.feed(payload)
                    if visible:
                        yield _stream_delta_chunk(model=model_name, content=visible)
                elif kind == "reasoning":
                    if payload:
                        yield _stream_delta_chunk(model=model_name, reasoning=payload)
                else:
                    break
            worker.join()
            if "error" in outcome:
                raise outcome["error"]
            usage = _usage_from_prompt_result(outcome.get("result"))
            self._turn_usage.value = usage
            tail = text_filter.finish()
            if tail:
                yield _stream_delta_chunk(model=model_name, content=tail)
            tool_calls, _cleaned = _extract_tool_calls_from_text("".join(text_parts))
            if tool_calls:
                yield _stream_delta_chunk(
                    model=model_name, tool_calls=_tool_call_deltas(tool_calls), finish_reason="tool_calls")
            else:
                yield _stream_delta_chunk(model=model_name, finish_reason="stop")
            yield _stream_usage_chunk(model_name, usage)

    def _apply_model_selection(self, session: dict[str, Any], request: Callable[..., Any], model: str | None) -> None:
        """Apply the requested model over ACP; any failure keeps the session default."""
        if not self._select_model:
            return
        requested_model = str(model or "").strip()
        if not requested_model or requested_model == self.placeholder_model:
            return
        try:
            selection = _model_selection_request(
                session, requested_model, placeholder=self.placeholder_model, disabled=self.model_entry_disabled)
            if selection is not None:
                result = request(*selection)
                _sync_session_config_state(session, *selection, result)
            else:
                logger.warning("%s does not offer model %r; using the session default.", self.label, requested_model)
        # _request raises RuntimeError/TimeoutError/OSError (broken pipe); vendor ``session/new`` payload
        # drift (e.g. a non-list ``configOptions``) raises TypeError/AttributeError in the parsers.
        # Either way model choice degrades to the session default instead of failing the turn.
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s model selection for %r failed; continuing with the session default: %s",
                           self.label, requested_model, exc)

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        # No `--model` spawn flag: agent CLIs may validate it (an unknown id aborts the spawn) yet ignore it
        # for the session, so the model is applied over ACP after session/new instead.
        with self._prompt_session(timeout_seconds) as (session, request):
            session_id = str(session.get("sessionId") or "").strip()
            self._apply_model_selection(session, request, model)
            self._apply_session_mode(session, request)
            self._apply_thought_level(session, request)
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            prompt = {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]}
            result = request("session/prompt", prompt, text_parts=text_parts, reasoning_parts=reasoning_parts)
            self._turn_usage.value = _usage_from_prompt_result(result)
            return "".join(text_parts), "".join(reasoning_parts)

    def _apply_session_mode(self, session: dict[str, Any], request: Callable[..., Any]) -> None:
        """Select :meth:`session_mode` through the advertised mode; any failure keeps the session default."""
        try:
            requested = str(self.session_mode() or "").strip()
            if not requested:
                return
            if not _session_mode_ids(session):
                logger.warning("%s offers no session modes; mode %r is not applied.", self.label, requested)
                return
            selection = _session_mode_request(session, requested)
            if selection is None:
                if requested != _session_mode_current(session):
                    logger.warning("%s does not offer session mode %r; keeping the session default.", self.label, requested)
                return
            result = request(*selection)
            _sync_session_config_state(session, *selection, result)
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s session mode selection failed; keeping the session default: %s", self.label, exc)

    def _apply_thought_level(self, session: dict[str, Any], request: Callable[..., Any]) -> None:
        """Select :meth:`thought_level` through the advertised ``thought_level`` option; failures keep the default."""
        try:
            requested = str(self.thought_level() or "").strip()
            if not requested:
                return
            option = _thought_level_config_option(session)
            if option is None:
                logger.warning("%s offers no thought_level option; level %r is not applied.", self.label, requested)
                return
            selection = _session_thought_level_request(session, requested)
            if selection is None:
                if requested != str(option.get("currentValue") or "").strip():
                    logger.warning("%s does not offer thought level %r; keeping the session default.", self.label, requested)
                return
            result = request(*selection)
            _sync_session_config_state(session, *selection, result)
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s thought level selection failed; keeping the session default: %s", self.label, exc)

    def _handle_server_message(
        self, msg: dict[str, Any], *, process: subprocess.Popen[str], cwd: str, text_parts: list[str] | None, reasoning_parts: list[str] | None,
        allow_file_requests: bool = True, bridge: ParkedMcpServer | None = None,
    ) -> bool:
        """Consume a server->client message; True when handled (notification or request answered)."""
        method = msg.get("method")
        if not isinstance(method, str):
            return False
        if method == "session/update":
            update = (msg.get("params") or {}).get("update") or {}
            if not isinstance(update, dict):
                return True
            update_kind = str(update.get("sessionUpdate") or "").strip()
            if bridge is not None and update_kind in ("tool_call", "tool_call_update"):
                if _bridge_frame_is_ours(update, bridge):
                    bridge.note_known_call(str(update.get("toolCallId") or "").strip())
                elif str(update.get("status") or "").strip() in ("in_progress", "completed"):
                    # Upstream's tripwire for native tools that slipped past disabledTools:
                    # close on any running tool call not attributable to our loopback MCP server.
                    bridge.report_foreign_tool(update)
                    return True
            content = update.get("content") or {}
            chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
            sinks = {"agent_message_chunk": text_parts, "agent_thought_chunk": reasoning_parts}
            if chunk_text and (sink := sinks.get(update_kind)) is not None:
                sink.append(chunk_text)
            return True
        if process.stdin is None:
            return True
        message_id = msg.get("id")
        if method == "session/request_permission":
            params = msg.get("params")
            outcome = None
            if bridge is not None:
                outcome = _bridge_permission_response(params if isinstance(params, dict) else {}, bridge)
            else:
                try:
                    outcome = self.permission_response(params if isinstance(params, dict) else {})
                except Exception as exc:
                    logger.exception("%s permission_response failed; cancelling permission request: %s", self.label, exc)
            valid = (
                isinstance(outcome, dict)
                and outcome.get("outcome") in ("selected", "cancelled")
                and (outcome.get("outcome") != "selected" or isinstance(outcome.get("optionId"), str) and outcome["optionId"])
            )
            if not valid:
                outcome = {"outcome": "cancelled"}
            response = _jsonrpc_result(message_id, {"outcome": outcome})
        elif method in _FS_HANDLERS:
            if bridge is not None or not allow_file_requests:
                response = _jsonrpc_error(message_id, -32601, "File access is disabled for Hermes MCP bridge sessions.")
            else:
                try:
                    response = _jsonrpc_result(message_id, _FS_HANDLERS[method](msg.get("params") or {}, cwd))
                except Exception as exc:
                    response = _jsonrpc_error(message_id, -32602, str(exc))
        else:
            response = _jsonrpc_error(message_id, -32601, f"ACP client method '{method}' is not supported by Hermes yet.")
        _send_line(process, process.stdin, response)
        return True
