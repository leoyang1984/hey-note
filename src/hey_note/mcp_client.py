"""Minimal pure-stdlib stdio JSON-RPC 2.0 MCP client for hey-note."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from typing import Any


class StdioMCPClient:
    """Connects to a local MCP server over stdio JSON-RPC 2.0 (zero external dependencies)."""

    def __init__(
        self,
        name: str,
        command: list[str],
        env: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        if not command or not all(isinstance(c, str) and c for c in command):
            raise ValueError(f"Invalid MCP command for server {name!r}")
        self.name = name
        self.command = list(command)
        self._env = env
        self._timeout = timeout
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._closed = False

    def start(self) -> None:
        merged_env = os.environ.copy()
        if self._env:
            merged_env.update({str(k): str(v) for k, v in self._env.items()})
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=merged_env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "hey-note", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        with self._lock:
            proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None or proc.poll() is not None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")

        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            result_holder: dict[str, Any] = {}
            err_holder: list[Exception] = []

            def _read_until_match() -> None:
                try:
                    while True:
                        line = proc.stdout.readline()  # type: ignore[union-attr]
                        if not line:
                            err_holder.append(RuntimeError(f"MCP server {self.name!r} closed stdout"))
                            return
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict) and obj.get("id") == req_id:
                            result_holder["obj"] = obj
                            return
                except Exception as exc:
                    err_holder.append(exc)

            reader = threading.Thread(target=_read_until_match, daemon=True)
            reader.start()
            reader.join(timeout=self._timeout)
            if reader.is_alive():
                raise TimeoutError(f"MCP server {self.name!r} timed out on {method}")
            if err_holder:
                raise err_holder[0]
            resp = result_holder.get("obj") or {}
            if "error" in resp:
                raise RuntimeError(f"MCP error on {method}: {resp['error']}")
            res = resp.get("result")
            return res if isinstance(res, dict) else {"value": res}

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        raw_tools = res.get("tools") or []
        return [t for t in raw_tools if isinstance(t, dict) and t.get("name")]

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        is_error = bool(res.get("isError", False))
        parts: list[str] = []
        raw_content = res.get("content") or []
        if isinstance(raw_content, list):
            for item in raw_content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
        if not parts and "structuredContent" in res:
            parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
        text = "\n".join(parts).strip()
        if len(text) > 2400:
            text = text[:2400] + "…"
        return {"ok": not is_error, "content": text}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._proc = None
