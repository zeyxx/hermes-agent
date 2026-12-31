"""Loopback MCP bridge for ACP tool calls whose execution stays in Hermes.

An ACP agent normally executes its own tools. This bridge exposes the current Hermes request's
tools to the ACP agent as a loopback Streamable-HTTP MCP server instead. A ``tools/call`` request
parks until Hermes returns the tool result; the ACP prompt that issued it stays alive across the
Hermes tool round. The architecture follows the Parked-MCP idea used by
``rhgo1749/hermes-antigravity-acp`` (MIT); this is an independent implementation for Hermes core.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.server
import json
import re
import secrets
import socketserver
import threading
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

# ACP agents negotiate the MCP protocol version on initialize; this is the version the qualified
# Antigravity CLI accepts and it is also understood by current MCP clients.
_MCP_PROTOCOL_VERSION = "2025-03-26"
_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_DEFAULT_TOOL_TIMEOUT_SECONDS = 170.0
_MAX_TOOL_RESULT_TEXT_BYTES = 8 * 1024 * 1024
_MAX_TOOL_RESULT_IMAGES = 8
_MAX_TOOL_RESULT_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_PROMPT_IMAGES = 8
_MAX_PROMPT_AUDIOS = 4
_MAX_PROMPT_AUDIO_BYTES = 2 * 1024 * 1024
_MCP_SERVER_PLACEHOLDER = "$mcp_server"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DATA_URL_RE = re.compile(r"^data:([a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+);base64,(.*)$", re.DOTALL)
_IMAGE_PART_TYPES = frozenset({"image_url", "input_image", "image"})
_AUDIO_PART_TYPES = frozenset({"audio", "input_audio"})
BRIDGE_IMAGE_ENCODINGS = frozenset({"image", "embedded_resource"})
_IMAGE_MIME_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}

# ── tool schema conversion ───────────────────────────────────────────────────────────────────


def _tool_spec(name: str, description: Any, parameters: Any) -> dict[str, Any] | None:
    name = str(name or "").strip()
    if not name:
        return None
    schema = parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
    if not isinstance(schema.get("type"), str) and "anyOf" not in schema and "oneOf" not in schema:
        schema = {**schema, "type": "object"}
    return {"name": name, "description": str(description or ""), "inputSchema": schema}


def mcp_tools_from_request(tools: list[dict[str, Any]] | None, tool_choice: Any = None) -> list[dict[str, Any]]:
    """Convert Hermes/OpenAI tool declarations to MCP tool descriptors, honouring tool_choice."""
    requested_name = ""
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
        requested_name = str(function.get("name") or tool_choice.get("name") or "").strip()
    elif isinstance(tool_choice, str) and tool_choice.strip() == "none":
        return []

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "").strip()
        if not name or name in seen or (requested_name and name != requested_name):
            continue
        spec = _tool_spec(name, function.get("description"), function.get("parameters"))
        if spec is not None:
            seen.add(name)
            specs.append(spec)
    return specs


def tools_signature(tools: list[dict[str, Any]]) -> str:
    """Stable digest of MCP tool descriptors, used to avoid reusing a session with a stale tool set."""
    canonical = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def expand_session_meta(meta: Any, server_name: str) -> Any:
    """Copy vendor ``session/new`` metadata, substituting the generated MCP server name.

    A list item or string exactly equal to ``$mcp_server`` becomes ``server_name``. This lets a
    provider plugin declare vendor metadata such as ``eagerMcpServers`` without the core knowing
    the vendor key.
    """
    if isinstance(meta, dict):
        return {str(k): expand_session_meta(v, server_name) for k, v in meta.items()}
    if isinstance(meta, list):
        return [expand_session_meta(v, server_name) for v in meta]
    if isinstance(meta, tuple):
        return [expand_session_meta(v, server_name) for v in meta]
    if isinstance(meta, str) and meta == _MCP_SERVER_PLACEHOLDER:
        return server_name
    return meta


# ── parked tool calls ──────────────────────────────────────────────────────────────────────────


@dataclass(eq=False)
class ParkedCall:
    """One MCP ``tools/call`` waiting for its Hermes execution result."""

    name: str
    arguments: dict[str, Any]
    _done: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _text: str = ""
    _is_error: bool = False
    _images: list[tuple[str, str]] = field(default_factory=list)
    _answered: bool = False

    def respond(self, text: str, images: list[tuple[str, str]] | None = None, *, is_error: bool = False) -> None:
        with self._lock:
            if self._answered:
                return
            self._text, self._is_error = str(text or ""), bool(is_error)
            self._images = list(images or [])
            self._answered = True
        self._done.set()

    def fail(self, message: str) -> None:
        self.respond(message, is_error=True)

    def wait(self, timeout: float) -> bool:
        return self._done.wait(timeout)

    def result(self) -> tuple[str, bool, list[tuple[str, str]]]:
        with self._lock:
            return self._text, self._is_error, list(self._images)


class _LoopbackHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ParkedMcpServer:
    """Loopback Streamable-HTTP MCP server whose ``tools/call`` waits for Hermes."""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        *,
        on_call: Callable[[ParkedCall], None] | None = None,
        tool_timeout: float = _DEFAULT_TOOL_TIMEOUT_SECONDS,
        image_encoding: str = "image",
    ) -> None:
        if image_encoding not in BRIDGE_IMAGE_ENCODINGS:
            raise ValueError(
                f"ACP bridge image_encoding must be one of {sorted(BRIDGE_IMAGE_ENCODINGS)}, got {image_encoding!r}"
            )
        self.server_name = f"hermes-tools-{secrets.token_hex(4)}"
        self._token = secrets.token_urlsafe(32)
        self._path = f"/mcp/{secrets.token_urlsafe(12)}"
        self._tools = {str(t["name"]): t for t in tools if isinstance(t, dict) and t.get("name")}
        self._on_call = on_call
        self._on_foreign_tool: Callable[[dict[str, Any]], None] | None = None
        self._approved_call_ids: set[str] = set()
        self._known_call_ids: set[str] = set()
        self._tool_timeout = max(1.0, float(tool_timeout))
        self._image_encoding = image_encoding
        self._lock = threading.Lock()
        self._live: set[ParkedCall] = set()
        self._retired = False
        self._httpd: _LoopbackHTTPServer | None = None

    @property
    def tool_names(self) -> frozenset[str]:
        return frozenset(self._tools)

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("MCP bridge server is not running")
        return f"http://127.0.0.1:{self._httpd.server_address[1]}{self._path}"

    def acp_mcp_server_config(self) -> dict[str, Any]:
        """The ACP ``HttpMcpServer`` entry passed to ``session/new``."""
        return {
            "type": "http",
            "name": self.server_name,
            "url": self.url,
            "headers": [{"name": "Authorization", "value": f"Bearer {self._token}"}],
        }

    def set_on_call(self, callback: Callable[[ParkedCall], None] | None) -> None:
        self._on_call = callback

    def set_on_foreign_tool(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self._on_foreign_tool = callback

    def note_approved_call(self, tool_call_id: str) -> None:
        if tool_call_id:
            with self._lock:
                self._approved_call_ids.add(tool_call_id)
                self._known_call_ids.add(tool_call_id)

    def note_known_call(self, tool_call_id: str) -> None:
        if tool_call_id:
            with self._lock:
                if len(self._known_call_ids) < 4096:
                    self._known_call_ids.add(tool_call_id)

    def is_known_call(self, tool_call_id: str) -> bool:
        with self._lock:
            return bool(tool_call_id) and (
                tool_call_id in self._approved_call_ids or tool_call_id in self._known_call_ids
            )

    def report_foreign_tool(self, update: dict[str, Any]) -> None:
        callback = self._on_foreign_tool
        if callback is not None:
            callback(update)

    def start(self) -> ParkedMcpServer:
        bridge = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 30.0

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, status: int, payload: Any = None) -> None:
                body = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                if body:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _guarded(self) -> bool:
                if self.path.split("?", 1)[0] != bridge._path:
                    self._send(404, {"error": "not found"})
                    return False
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).hostname not in _LOOPBACK_HOSTS:
                    self._send(403, {"error": "forbidden origin"})
                    return False
                host = self.headers.get("Host")
                if host and urlparse("//" + host).hostname not in _LOOPBACK_HOSTS:
                    self._send(403, {"error": "forbidden host"})
                    return False
                auth = self.headers.get("Authorization") or ""
                expected = f"Bearer {bridge._token}"
                if not hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
                    self._send(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self) -> None:
                if self._guarded():
                    self._send(405)

            def do_DELETE(self) -> None:
                if self._guarded():
                    self._send(200)

            def do_POST(self) -> None:
                if not self._guarded():
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    length = 0
                if not 0 < length <= _MAX_REQUEST_BYTES:
                    self._send(400, {"error": "invalid request body size"})
                    return
                try:
                    message = json.loads(self.rfile.read(length))
                except (ValueError, OSError):
                    self._send(400, _rpc_error(None, -32700, "Parse error"))
                    return
                if not isinstance(message, dict):
                    self._send(400, _rpc_error(None, -32600, "Invalid Request"))
                    return
                if message.get("id") is None:
                    self._send(202)
                    return
                response = bridge._rpc(message.get("id"), message.get("method"), message.get("params"))
                if response is None:
                    self._send(202)
                    return
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self._send(200, response)

        self._httpd = _LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, name=f"mcp-bridge-{self.server_name}", daemon=True).start()
        return self

    def retire(self) -> None:
        """Fail every parked call and reject later calls until the server is closed."""
        with self._lock:
            self._retired = True
            live = list(self._live)
        for call in live:
            call.fail("Hermes MCP bridge session is closed.")

    def close(self) -> None:
        self.retire()
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            with contextlib.suppress(Exception):
                httpd.shutdown()
            with contextlib.suppress(Exception):
                httpd.server_close()

    def _rpc(self, req_id: Any, method: Any, params: Any) -> dict[str, Any] | None:
        if method == "initialize":
            return {
                "jsonrpc": "2.0", "id": req_id,
                "result": {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.server_name, "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            tools = [
                {"description": "", "inputSchema": {"type": "object", "properties": {}}, **spec}
                for spec in self._tools.values()
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        if method == "tools/call":
            return self._tool_call(req_id, params)
        return _rpc_error(req_id, -32601, f"Method not found: {method}")

    def _tool_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "Invalid params")
        name = str(params.get("name") or "").strip()
        arguments = params.get("arguments")
        arguments = {} if arguments is None else arguments
        if not isinstance(arguments, dict):
            return _rpc_error(req_id, -32602, "Tool arguments must be an object")
        if name not in self._tools:
            return _rpc_error(req_id, -32602, f"Undeclared tool: {name}")
        with self._lock:
            if self._retired:
                return _tool_result(req_id, "Hermes MCP bridge session is closed.", is_error=True)
        call = ParkedCall(name=name, arguments=arguments)
        with self._lock:
            self._live.add(call)
        try:
            callback = self._on_call
            if callback is None:
                call.fail("Hermes has no active prompt waiting for this tool call.")
            else:
                callback(call)
            if not call.wait(self._tool_timeout):
                call.fail(f"Hermes tool call did not return within {self._tool_timeout:g}s.")
            text, is_error, images = call.result()
            return _tool_result(
                req_id, text, is_error=is_error, images=images, image_encoding=self._image_encoding,
            )
        except Exception as exc:  # health: allow BLE001 -- a bridge failure must answer the agent, not wedge it
            return _tool_result(req_id, f"Hermes MCP bridge error: {exc}", is_error=True)
        finally:
            with self._lock:
                self._live.discard(call)


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(
    req_id: Any, text: str, *, is_error: bool = False, images: list[tuple[str, str]] | None = None,
    image_encoding: str = "image",
) -> dict[str, Any]:
    if image_encoding not in BRIDGE_IMAGE_ENCODINGS:
        raise ValueError(
            f"ACP bridge image_encoding must be one of {sorted(BRIDGE_IMAGE_ENCODINGS)}, got {image_encoding!r}"
        )
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_TOOL_RESULT_TEXT_BYTES:
        text = encoded[:_MAX_TOOL_RESULT_TEXT_BYTES].decode("utf-8", "replace")
        text += f"\n[truncated {len(encoded) - _MAX_TOOL_RESULT_TEXT_BYTES} bytes]"
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for idx, (mime, data) in enumerate(list(images or [])[:_MAX_TOOL_RESULT_IMAGES], start=1):
        if len(data.encode("ascii", "ignore")) > _MAX_TOOL_RESULT_IMAGE_BYTES:
            continue
        if image_encoding == "embedded_resource":
            ext = _IMAGE_MIME_EXTENSIONS.get(mime, "bin")
            content.append({
                "type": "resource",
                "resource": {
                    "uri": f"hermes://tool-result/{req_id}/image-{idx}.{ext}",
                    "mimeType": mime,
                    "blob": data,
                },
            })
        else:
            content.append({"type": "image", "mimeType": mime, "data": data})
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": bool(is_error)}}


# ── Hermes content extraction ──────────────────────────────────────────────────────────────────


def parse_data_url(value: Any) -> tuple[str, str] | None:
    """Return ``(mime_type, base64_data)`` for a base64 data URL, else None."""
    if not isinstance(value, str):
        return None
    match = _DATA_URL_RE.match(value.strip())
    if not match:
        return None
    mime, data = match.group(1).lower(), match.group(2).strip()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if not data:
        return None
    return mime, data


def _image_url_from_part(part: dict[str, Any]) -> str:
    for key in ("image_url", "url", "image"):
        value = part.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            nested = value.get("url")
            if isinstance(nested, str):
                return nested
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        data, mime = source.get("data"), source.get("media_type") or source.get("mime_type")
        if isinstance(data, str) and isinstance(mime, str):
            return f"data:{mime};base64,{data}"
    return ""


def _audio_from_part(part: Any) -> tuple[str, str] | None:
    if not isinstance(part, dict):
        return None
    data = part.get("data")
    mime = part.get("mimeType") or part.get("mime_type")
    if isinstance(data, str) and isinstance(mime, str) and mime.startswith("audio/"):
        return mime, data
    value = part.get("audio_url") or part.get("input_audio") or part.get("audio")
    if isinstance(value, dict):
        data = value.get("data")
        mime = value.get("mimeType") or value.get("mime_type")
        fmt = value.get("format")
        if isinstance(data, str) and isinstance(mime, str) and mime.startswith("audio/"):
            return mime, data
        if isinstance(data, str) and isinstance(fmt, str):
            return f"audio/{fmt}", data
    url = value if isinstance(value, str) else (value.get("url") if isinstance(value, dict) else "")
    if parsed := parse_data_url(url):
        if parsed[0].startswith("audio/"):
            return parsed
    return None


def extract_tool_result_payload(content: Any) -> tuple[str, list[tuple[str, str]]]:
    """Text + image parts from a Hermes tool-message content (string, parts, or multimodal envelope)."""
    images: list[tuple[str, str]] = []
    if isinstance(content, dict) and content.get("_multimodal") is True:
        parts = content.get("content") if isinstance(content.get("content"), list) else []
        texts = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
        for part in parts:
            if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
                parsed = parse_data_url(_image_url_from_part(part))
                if parsed and parsed[0].startswith("image/"):
                    images.append(parsed)
        text = "\n".join(t for t in texts if t)
        if not text and content.get("text_summary"):
            text = str(content["text_summary"])
        return text, images
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict):
                if part.get("type") in _IMAGE_PART_TYPES:
                    parsed = parse_data_url(_image_url_from_part(part))
                    if parsed and parsed[0].startswith("image/"):
                        images.append(parsed)
                elif "text" in part:
                    texts.append(str(part.get("text") or ""))
        return "\n".join(t for t in texts if t), images
    if isinstance(content, str):
        return content, images
    if content is None:
        return "", images
    return json.dumps(content, ensure_ascii=False, default=str), images


def prompt_media_blocks(
    content: Any, *, allow_image: bool, allow_audio: bool, max_images: int = _MAX_PROMPT_IMAGES,
    max_audios: int = _MAX_PROMPT_AUDIOS,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ACP image/audio content blocks from one Hermes message's parts.

    Returns ``(blocks, omitted_notes)``. Unsupported or oversized media is reported as a short
    text note so the ACP agent knows it was omitted rather than silently lost.
    """
    if not isinstance(content, list):
        return [], []
    blocks: list[dict[str, Any]] = []
    notes: list[str] = []
    images = audios = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype in _IMAGE_PART_TYPES:
            parsed = parse_data_url(_image_url_from_part(part))
            if not parsed or not parsed[0].startswith("image/"):
                notes.append("[image omitted: only base64 data-URL images can be forwarded]")
                continue
            if not allow_image or images >= max_images:
                notes.append("[image omitted: prompt image support unavailable or attachment limit reached]")
                continue
            images += 1
            blocks.append({"type": "image", "mimeType": parsed[0], "data": parsed[1]})
        elif ptype in _AUDIO_PART_TYPES:
            parsed = _audio_from_part(part)
            if not parsed:
                notes.append("[audio omitted: unsupported audio payload]")
                continue
            mime, data = parsed
            if not allow_audio or audios >= max_audios or len(data.encode("ascii", "ignore")) > _MAX_PROMPT_AUDIO_BYTES:
                notes.append("[audio omitted: prompt audio support unavailable or clip too large]")
                continue
            audios += 1
            blocks.append({"type": "audio", "mimeType": mime, "data": data})
    return blocks, notes
