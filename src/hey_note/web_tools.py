"""Helpers for Agent Web Reader (AWR) MCP shaping, proxy detection, and W2K archiving."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from .config import PROJECT_ROOT
from .obsidian_note import _check_volume_mounted

_SCUTIL_KV_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$")


def _build_minimal_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Pass only safe runtime + proxy vars (never leak API keys or HA tokens to Node)."""
    env: dict[str, str] = {}
    for key in (
        "PATH", "HOME", "TMPDIR", "USER", "LOGNAME", "SHELL", "LANG",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "all_proxy", "no_proxy",
        "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS",
    ):
        val = os.environ.get(key)
        if val:
            env[key] = val
    for key, val in os.environ.items():
        if key.startswith("LC_") and val:
            env[key] = val
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def detect_proxy_env(explicit_proxy: str = "") -> dict[str, str]:
    """Resolve HTTP/HTTPS/NO_PROXY env vars for Node subprocesses (works inside LaunchAgent apps)."""
    explicit = (explicit_proxy or "").strip()
    no_proxy_existing = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
    base_no_proxy = no_proxy_existing or "localhost,127.0.0.1,::1"
    if explicit:
        return {
            "HTTP_PROXY": explicit,
            "HTTPS_PROXY": explicit,
            "http_proxy": explicit,
            "https_proxy": explicit,
            "NO_PROXY": base_no_proxy,
            "no_proxy": base_no_proxy,
        }

    existing: dict[str, str] = {}
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        val = os.environ.get(key, "").strip()
        if val:
            existing[key] = val
    if existing.get("HTTPS_PROXY") or existing.get("https_proxy") or existing.get("HTTP_PROXY") or existing.get("http_proxy"):
        existing.setdefault("NO_PROXY", base_no_proxy)
        existing.setdefault("no_proxy", base_no_proxy)
        return existing

    if sys.platform != "darwin":
        return {}
    try:
        proc = subprocess.run(
            ["scutil", "--proxy"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0:
            return {}
        parsed: dict[str, str] = {}
        exceptions: list[str] = []
        in_exceptions = False
        for line in proc.stdout.splitlines():
            if "ExceptionsList" in line and "{" in line:
                in_exceptions = True
                continue
            if in_exceptions:
                if "}" in line:
                    in_exceptions = False
                else:
                    em = re.match(r"^\s*\d+\s*:\s*(.+?)\s*$", line)
                    if em:
                        exceptions.append(em.group(1))
                continue
            m = _SCUTIL_KV_RE.match(line)
            if m:
                parsed[m.group(1)] = m.group(2)
        env: dict[str, str] = {}
        if parsed.get("HTTPEnable") == "1" and parsed.get("HTTPProxy") and parsed.get("HTTPPort"):
            url = f"http://{parsed['HTTPProxy']}:{parsed['HTTPPort']}"
            env["HTTP_PROXY"] = url
            env["http_proxy"] = url
        if parsed.get("HTTPSEnable") == "1" and parsed.get("HTTPSProxy") and parsed.get("HTTPSPort"):
            url = f"http://{parsed['HTTPSProxy']}:{parsed['HTTPSPort']}"
            env["HTTPS_PROXY"] = url
            env["https_proxy"] = url
        if env:
            exc_list = exceptions or ["localhost", "127.0.0.1", "::1"]
            np_val = ",".join(dict.fromkeys([*exc_list, "localhost", "127.0.0.1", "::1"]))
            env["NO_PROXY"] = np_val
            env["no_proxy"] = np_val
        return env
    except Exception:
        return {}


def resolve_node_binary() -> str:
    """Locate Node.js binary even when launched from Finder/LaunchServices without shell PATH."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "node",
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return ""


def _resolve_repo_cli(configured: str, rel_subpath: str, project_root: Path) -> Path | None:
    raw = (configured or "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
        return p if p.is_file() else None
    for base in (project_root.parent, Path.home() / "Code"):
        candidate = (base / "agent-web-reader" / rel_subpath).resolve()
        if candidate.is_file():
            return candidate
    return None


def resolve_awr_cli(configured: str = "", project_root: Path = PROJECT_ROOT) -> Path | None:
    return _resolve_repo_cli(configured, "awr/dist/interfaces/cli/index.js", project_root)


def resolve_w2k_cli(configured: str = "", project_root: Path = PROJECT_ROOT) -> Path | None:
    return _resolve_repo_cli(configured, "w2k/dist/interfaces/cli/index.js", project_root)


def shape_awr_tool_result(
    tool_name: str,
    result: dict[str, Any],
    max_body_chars: int = 10000,
) -> dict[str, Any]:
    """Parse AWR schema_version 1.0 JSON into a compact structured dict with untrusted_content flag."""
    raw = result.get("content")
    if not isinstance(raw, str) or not raw.strip():
        return {
            "ok": bool(result.get("ok", False)),
            "untrusted_content": True,
            "error": "empty_awr_response" if not result.get("ok") else "",
            "content": "",
        }
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        # Preserve raw text if AWR returned non-JSON error text.
        return {
            "ok": bool(result.get("ok", False)),
            "untrusted_content": True,
            "content": raw[:max_body_chars],
            "truncated": bool(result.get("truncated", False) or len(raw) > max_body_chars),
        }

    if not isinstance(data, dict):
        return {"ok": bool(result.get("ok", False)), "untrusted_content": True, "content": raw[:max_body_chars]}

    if data.get("status") == "error" or not result.get("ok", True):
        err = data.get("error") if isinstance(data.get("error"), dict) else {}
        return {
            "ok": False,
            "untrusted_content": True,
            "error_code": str(err.get("code") or "AWR_ERROR"),
            "error": str(err.get("message") or "网页读取失败"),
            "recovery_hint": str(err.get("recovery_hint") or ""),
        }

    quality = data.get("quality") if isinstance(data.get("quality"), dict) else {}
    q_status = str(quality.get("status") or "")
    if q_status == "fail":
        return {
            "ok": False,
            "untrusted_content": True,
            "error_code": "LOW_QUALITY_CONTENT",
            "error": "提取到的正文质量不足（可能是登录墙、动态壳或错误页），已拒绝当成完整文章总结。",
            "quality_warnings": quality.get("warnings") or [],
        }

    src = data.get("source") if isinstance(data.get("source"), dict) else {}
    content_obj = data.get("content") if isinstance(data.get("content"), dict) else {}
    body = str(content_obj.get("body") or "")
    total_chars = len(body)
    truncated = bool(result.get("truncated", False))
    if total_chars > max_body_chars:
        body = body[:max_body_chars] + "\n…（已按长度预算截断，可使用 outline / section_id 继续分段读取）"
        truncated = True

    shaped_content: dict[str, Any] = {
        "body": body,
        "total_chars": total_chars,
        "truncated": truncated,
    }
    for k in ("outline", "section", "next_cursor", "has_more"):
        if k in content_obj and content_obj[k] is not None:
            shaped_content[k] = content_obj[k]

    # read_urls batch results pass through items concisely
    if "items" in data and isinstance(data["items"], list):
        return {
            "ok": True,
            "untrusted_content": True,
            "tool": tool_name,
            "items": data["items"],
        }

    return {
        "ok": True,
        "untrusted_content": True,
        "source": {
            k: src[k]
            for k in ("title", "final_url", "requested_url", "author", "site", "published_at", "language")
            if src.get(k)
        },
        "quality": {
            "status": q_status or "pass",
            "warnings": quality.get("warnings") or [],
        },
        "content": shaped_content,
    }


def parse_w2k_collect_output(
    returncode: int,
    stdout: str,
    stderr: str,
    fallback_url: str,
) -> dict[str, Any]:
    """Parse W2K `collect --format json` output into a verified result dict."""
    raw = (stdout or "").strip()
    if raw:
        try:
            item = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            item = None
        if isinstance(item, dict):
            if item.get("status") == "ok" and returncode == 0:
                action = str(item.get("action") or "created")
                file_path = str(item.get("filePath") or "")
                filename = str(item.get("filename") or (Path(file_path).name if file_path else ""))
                stem = Path(filename).stem if filename else ""
                return {
                    "ok": True,
                    "action": action,
                    "file_path": file_path,
                    "filename": filename,
                    "wikilink": f"[[{stem}]]" if stem else "",
                    "title": str(item.get("title") or ""),
                    "url": str(item.get("url") or fallback_url),
                    "deduplicated": action in ("skipped_duplicate", "skipped_existing"),
                }
            if item.get("status") == "error":
                err = item.get("error") if isinstance(item.get("error"), dict) else {}
                return {
                    "ok": False,
                    "error_code": str(err.get("code") or "W2K_ERROR"),
                    "error": str(err.get("message") or "网页归档失败"),
                    "recovery_hint": str(err.get("recovery_hint") or ""),
                }
    err_msg = (stderr or stdout or "W2K 执行失败").strip()[:400]
    return {
        "ok": False,
        "error_code": "W2K_EXEC_FAILED",
        "error": err_msg,
    }


def run_w2k_collect(
    url: str,
    output_dir: str,
    tags: list[str] | None = None,
    update: bool = False,
    w2k_cli_path: str = "",
    proxy_url: str = "",
    timeout_sec: float = 45.0,
    project_root: Path = PROJECT_ROOT,
    allowed_base_dir: str = "",
) -> dict[str, Any]:
    """Run W2K CLI deterministically to archive a full webpage into an Obsidian clippings directory."""
    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        return {"ok": False, "error_code": "INVALID_URL", "error": "仅支持 http:// 或 https:// 网址归档。"}

    clean_out = (output_dir or "").strip()
    if not clean_out:
        return {
            "ok": False,
            "error_code": "W2K_OUTPUT_DIR_NOT_CONFIGURED",
            "error": "未配置 W2K_OUTPUT_DIR，拒绝猜测写入目录。请在 .env 中配置 W2K_OUTPUT_DIR。",
        }

    out_path = Path(clean_out).expanduser()
    try:
        _check_volume_mounted(out_path)
    except OSError as exc:
        return {"ok": False, "error_code": "VOLUME_NOT_MOUNTED", "error": str(exc)}

    if allowed_base_dir.strip():
        base_resolved = Path(allowed_base_dir).expanduser().resolve()
        out_resolved = out_path.resolve()
        if not out_resolved.is_relative_to(base_resolved):
            return {
                "ok": False,
                "error_code": "OUTPUT_DIR_NOT_ALLOWED",
                "error": "归档目录超出已配置的 W2K_OUTPUT_DIR 范围，已拒绝写入。",
            }

    node_bin = resolve_node_binary()
    if not node_bin:
        return {"ok": False, "error_code": "NODE_NOT_FOUND", "error": "未找到 Node.js 运行环境。"}

    cli_path = resolve_w2k_cli(w2k_cli_path, project_root=project_root)
    if cli_path is None:
        return {"ok": False, "error_code": "W2K_CLI_NOT_FOUND", "error": "未找到 W2K CLI（dist/interfaces/cli/index.js）。"}

    argv = [node_bin, str(cli_path), "collect", clean_url, "--output", str(out_path), "--format", "json"]
    for t in tags or []:
        clean_t = str(t).strip().lstrip("#")
        if clean_t:
            argv.append(f"--tag={clean_t}")
    if update:
        argv.append("--update")
    # Pass proxy solely via environment variables (never expose credentials in `ps aux` argv).
    proxy_env = detect_proxy_env(proxy_url)
    env = _build_minimal_env({**proxy_env, "W2K_OUTPUT_DIR": str(out_path)})

    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(5.0, float(timeout_sec)),
            env=env,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "W2K_TIMEOUT", "error": f"网页归档超时（>{timeout_sec:.0f}s）。"}
    except OSError as exc:
        return {"ok": False, "error_code": "W2K_OS_ERROR", "error": str(exc)}

    return parse_w2k_collect_output(proc.returncode, proc.stdout, proc.stderr, fallback_url=clean_url)
