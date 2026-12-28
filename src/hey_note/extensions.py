"""Dynamic loader for user-defined custom_tools.json and stdio MCP servers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from .config import PROJECT_ROOT
from .mcp_client import StdioMCPClient
from .tools import ToolRegistry, ToolSpec
from .web_tools import _build_minimal_env, detect_proxy_env, shape_awr_tool_result

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_]+")
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_VALID_RISKS = ("read", "write", "confirm")


@dataclass
class ExtensionLoadReport:
    config_path: Path | None = None
    loaded_custom: list[str] = field(default_factory=list)
    loaded_mcp: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    mcp_clients: list[StdioMCPClient] = field(default_factory=list)


def _substitute_argv(command: list[str], args: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for token in command:
        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in args:
                raise ValueError(f"missing_arg:{key}")
            val = str(args[key])
            if val.startswith("~"):
                val = str(Path(val).expanduser())
            return val

        argv.append(_PLACEHOLDER_RE.sub(_repl, token))
    return argv


def _sanitize_slug(raw: str) -> str:
    return _SAFE_NAME_RE.sub("_", raw.strip()).strip("_").lower() or "tool"


def load_extensions_into_registry(
    registry: ToolRegistry,
    config_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    explicit_proxy: str = "",
) -> ExtensionLoadReport:
    """Load optional custom CLI tools (shell=False) and whitelisted stdio MCP tools."""
    report = ExtensionLoadReport()
    resolved: Path | None = None
    if config_path is not None and config_path.is_file():
        resolved = config_path
    else:
        default_path = project_root / "custom_tools.json"
        if default_path.is_file():
            resolved = default_path

    if resolved is None:
        return report

    report.config_path = resolved
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        report.errors.append(f"invalid_json:{exc}")
        return report

    if not isinstance(data, dict):
        report.errors.append("config_must_be_object")
        return report

    # 1. Local custom argv tools (shell=False, never override built-in tools)
    raw_tools = data.get("tools") or []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if not isinstance(item, dict) or item.get("enabled", True) is False:
                continue
            name = str(item.get("name", "")).strip()
            if not name or registry.get(name) is not None:
                report.errors.append(f"skip_tool:{name or 'unnamed'}")
                continue
            command = item.get("command")
            if not isinstance(command, list) or not command or not all(
                isinstance(c, str) and c for c in command
            ):
                report.errors.append(f"invalid_command:{name}")
                continue
            risk = str(item.get("risk_level", "confirm")).strip().lower()
            if risk not in _VALID_RISKS:
                risk = "confirm"
            try:
                timeout_sec = max(1.0, min(60.0, float(item.get("timeout_seconds", 10))))
            except (TypeError, ValueError):
                timeout_sec = 10.0
            raw_env = item.get("env")
            tool_env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else None
            description = str(item.get("description", f"自定义工具 {name}")).strip()
            cap_summary = str(item.get("capability_summary", description)).strip()
            params = item.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}

            def _make_handler(
                cmd_tpl: list[str],
                t_sec: float,
                extra_env: dict[str, str] | None,
            ):
                def _run(args: dict[str, Any]) -> dict[str, Any]:
                    try:
                        argv = _substitute_argv(cmd_tpl, args)
                    except ValueError as exc:
                        return {"ok": False, "error": str(exc)}
                    try:
                        merged_env = _build_minimal_env(extra_env)
                        proc = subprocess.run(
                            argv,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=t_sec,
                            env=merged_env,
                            shell=False,
                            check=False,
                        )
                        stdout = (proc.stdout or "").strip()[:4000]
                        stderr = (proc.stderr or "").strip()[:500]
                        return {
                            "ok": proc.returncode == 0,
                            "returncode": proc.returncode,
                            "stdout": stdout,
                            "stderr": stderr,
                        }
                    except subprocess.TimeoutExpired:
                        return {"ok": False, "error": "command_timeout"}
                    except OSError as exc:
                        return {"ok": False, "error": str(exc)}

                return _run

            registry.register(
                ToolSpec(
                    name=name,
                    description=description,
                    parameters=params,
                    handler=_make_handler(list(command), timeout_sec, tool_env),
                    capability_summary=cap_summary,
                    risk_level=risk,
                )
            )
            report.loaded_custom.append(name)

    # 2. Lightweight stdio MCP servers (whitelist + default confirm risk gate)
    raw_servers = data.get("mcp_servers") or []
    if isinstance(raw_servers, list):
        for srv in raw_servers:
            if not isinstance(srv, dict) or srv.get("enabled", False) is not True:
                continue
            srv_name = _sanitize_slug(str(srv.get("name", "mcp")))
            command = srv.get("command")
            if not isinstance(command, list) or not command:
                report.errors.append(f"invalid_mcp_command:{srv_name}")
                continue
            env: dict[str, str] = {}
            if srv.get("inherit_system_proxy") is True:
                env.update(detect_proxy_env(explicit_proxy))
            if isinstance(srv.get("env"), dict):
                env.update({str(k): str(v) for k, v in srv["env"].items()})
            try:
                srv_timeout = max(5.0, min(60.0, float(srv.get("timeout_seconds", 30.0))))
            except (TypeError, ValueError):
                srv_timeout = 30.0
            try:
                max_out_chars = max(2000, min(64000, int(srv.get("max_output_chars", 16000))))
            except (TypeError, ValueError):
                max_out_chars = 16000
            allow_raw = srv.get("allow_tools") or []
            allow_set = {str(x).strip() for x in allow_raw if isinstance(x, str) and x.strip()}
            ro_raw = srv.get("read_only_tools") or []
            ro_set = {str(x).strip() for x in ro_raw if isinstance(x, str) and x.strip()}
            default_risk = str(srv.get("default_risk_level", "confirm")).strip().lower()
            if default_risk not in _VALID_RISKS:
                default_risk = "confirm"

            client = StdioMCPClient(
                srv_name,
                list(command),
                env=env or None,
                timeout=srv_timeout,
                max_output_chars=max_out_chars,
            )
            try:
                client.start()
                remote_tools = client.list_tools()
            except Exception as exc:
                client.close()
                report.errors.append(f"mcp_connect_failed:{srv_name}:{exc}")
                continue

            report.mcp_clients.append(client)
            for rt in remote_tools:
                orig_name = str(rt.get("name", "")).strip()
                if not orig_name:
                    continue
                if allow_set and orig_name not in allow_set:
                    continue
                reg_name = f"mcp_{srv_name}_{_sanitize_slug(orig_name)}"
                if registry.get(reg_name) is not None:
                    continue
                risk = "read" if orig_name in ro_set else default_risk
                desc = str(rt.get("description", f"MCP 工具 {orig_name}（来自 {srv_name}）")).strip()
                schema = rt.get("inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}

                def _make_mcp_handler(mcp_c: StdioMCPClient, tool_n: str, srv_n: str, is_awr_fmt: bool):
                    def _call(args: dict[str, Any]) -> dict[str, Any]:
                        try:
                            raw_res = mcp_c.call_tool(tool_n, args)
                            if is_awr_fmt:
                                return shape_awr_tool_result(tool_n, raw_res)
                            return raw_res
                        except Exception as exc:
                            return {"ok": False, "error": str(exc)}

                    return _call

                use_awr_shaper = (srv_name == "awr") or (str(srv.get("format", "")).lower() == "awr")
                registry.register(
                    ToolSpec(
                        name=reg_name,
                        description=desc,
                        parameters=schema,
                        handler=_make_mcp_handler(client, orig_name, srv_name, use_awr_shaper),
                        capability_summary=f"MCP({srv_name})：{desc[:60]}",
                        risk_level=risk,
                    )
                )
                report.loaded_mcp.append(reg_name)

    return report
