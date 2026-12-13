"""Zero-dependency stdio MCP JSON-RPC 2.0 server (newline & Content-Length framing)."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from agent_memory.adapters.mcp_tools import MCP_TOOLS, McpToolDispatcher
from agent_memory.domain import AgentMemoryError


class McpStdioServer:
    """Minimal dual-framed JSON-RPC 2.0 MCP server over stdio."""

    def __init__(self, dispatcher: McpToolDispatcher) -> None:
        self._dispatcher = dispatcher

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
            proto = str(client_proto) if client_proto else "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agent-memory", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._jsonrpc_error(req_id, -32602, "params must be an object")
            tool_name = params.get("name")
            args = params.get("arguments")
            if args is None:
                args = {}
            if not isinstance(tool_name, str) or not isinstance(args, dict):
                return self._jsonrpc_error(
                    req_id,
                    -32602,
                    "tools/call requires string 'name' and object 'arguments'",
                )
            try:
                payload = self._dispatcher.dispatch(tool_name, args)
            except (AgentMemoryError, ValueError, TypeError) as exc:
                err_obj = {"error": type(exc).__name__, "message": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj)}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                },
            }

        return self._jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")

    @staticmethod
    def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def serve(
        self,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> None:
        in_stream = stdin or sys.stdin.buffer
        out_stream = stdout or sys.stdout.buffer
        while True:
            first_line = in_stream.readline()
            if not first_line:
                break
            stripped = first_line.strip()
            if not stripped:
                continue

            use_content_length = stripped.lower().startswith(b"content-length:")
            if use_content_length:
                headers: dict[str, str] = {}
                line = first_line
                while True:
                    s = line.decode("utf-8", errors="replace").strip()
                    if not s:
                        break
                    if ":" in s:
                        k, _, v = s.partition(":")
                        headers[k.strip().lower()] = v.strip()
                    line = in_stream.readline()
                    if not line:
                        return
                length = int(headers.get("content-length", "0"))
                if length <= 0:
                    continue
                body = in_stream.read(length)
            else:
                body = stripped

            try:
                req = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                resp = self._jsonrpc_error(None, -32700, f"Parse error: {exc}")
            else:
                if not isinstance(req, dict):
                    resp = self._jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")
                else:
                    resp = self.handle_request(req)

            if resp is not None:
                encoded = json.dumps(resp, separators=(",", ":")).encode("utf-8")
                if use_content_length:
                    header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
                    out_stream.write(header + encoded)
                else:
                    out_stream.write(encoded + b"\n")
                out_stream.flush()
