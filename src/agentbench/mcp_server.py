from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

from mcp import types

from .executors import make_executor
from .models import CommandSpec
from .telemetry import configure_telemetry, span

T = TypeVar("T")
WORKSPACE = Path(os.environ.get("AGENTBENCH_WORKSPACE", ".")).resolve()
RUN_ID = os.environ.get("AGENTBENCH_RUN_ID", "unknown")
PHASE = os.environ.get("AGENTBENCH_PHASE", "unknown")
EVENT_PATH = Path(os.environ.get("AGENTBENCH_TOOL_EVENTS", WORKSPACE / ".tool-events.jsonl"))
WRITE_MODE = os.environ.get("AGENTBENCH_WRITE_MODE", "none")
FROZEN = json.loads(os.environ.get("AGENTBENCH_FROZEN_FILES", "{}"))
EXECUTOR = make_executor(
    os.environ.get("AGENTBENCH_EXECUTOR", "local"),
    WORKSPACE,
    image=os.environ.get(
        "AGENTBENCH_DOCKER_IMAGE", "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
    ),
    default_timeout=int(os.environ.get("AGENTBENCH_COMMAND_TIMEOUT", "600")),
)


def _path(relative: str) -> Path:
    if not relative or "\x00" in relative:
        raise ValueError("invalid path")
    candidate = (WORKSPACE / relative).resolve()
    if candidate != WORKSPACE and WORKSPACE not in candidate.parents:
        raise ValueError("path escapes workspace")
    return candidate


def _relative(path: Path) -> str:
    return path.relative_to(WORKSPACE).as_posix()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_writable(path: Path) -> None:
    relative = _relative(path)
    if WRITE_MODE == "none":
        raise PermissionError(f"writes are disabled during {PHASE}")
    if WRITE_MODE == "tests" and not (
        relative.startswith("tests/")
        or "/tests/" in relative
        or Path(relative).name.startswith("test_")
        or Path(relative).name.endswith("_test.py")
        or Path(relative).name.endswith("_test.go")
    ):
        raise PermissionError("test phase may only modify recognized test files")
    if relative in FROZEN:
        current = _digest(path) if path.exists() else "missing"
        if current == FROZEN[relative]:
            raise PermissionError(f"generated test is frozen: {relative}")
        raise PermissionError(f"frozen test was modified outside the tool server: {relative}")


def _record(name: str, started: float, ok: bool, detail: dict[str, Any]) -> None:
    EVENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.time(),
        "run_id": RUN_ID,
        "phase": PHASE,
        "tool": name,
        "ok": ok,
        "duration_seconds": time.monotonic() - started,
        **detail,
    }
    with EVENT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


async def _instrument(name: str, call: Callable[[], Awaitable[T]], **detail: Any) -> T:
    started = time.monotonic()
    try:
        with span(f"tool.{name}", {"agentbench.run_id": RUN_ID, "agentbench.phase": PHASE}):
            result = await call()
        _record(name, started, True, detail)
        return result
    except Exception as exc:
        _record(
            name,
            started,
            False,
            {**detail, "error": type(exc).__name__, "message": str(exc)[:1000]},
        )
        raise


async def list_files(pattern: str = "**/*", limit: int = 500) -> list[str]:
    """List non-git files in the workspace, bounded by limit."""

    async def call() -> list[str]:
        items = []
        for path in WORKSPACE.glob(pattern):
            if path.is_file() and ".git" not in path.parts:
                items.append(_relative(path))
                if len(items) >= min(limit, 2000):
                    break
        return sorted(items)

    return await _instrument("list_files", call, pattern=pattern)


async def read_file(path: str, start_line: int = 1, end_line: int = 400) -> str:
    """Read a bounded, numbered range from a UTF-8 text file."""

    async def call() -> str:
        target = _path(path)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(lines), end_line, start + 999)
        return "\n".join(f"{index}: {lines[index - 1]}" for index in range(start, end + 1))

    return await _instrument("read_file", call, path=path)


async def search(query: str, path: str = ".", limit: int = 200) -> str:
    """Search repository text with a regular expression."""

    async def call() -> str:
        target = _path(path)
        if not shutil.which("rg"):
            return _python_search(query, target, min(limit, 500))
        process = await asyncio.create_subprocess_exec(
            "rg",
            "--line-number",
            "--color=never",
            "--max-count",
            str(min(limit, 500)),
            "--",
            query,
            str(target),
            cwd=WORKSPACE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode not in (0, 1):
            raise RuntimeError(stderr.decode(errors="replace"))
        return stdout[-500_000:].decode(errors="replace")

    return await _instrument("search", call, query=query, path=path)


def _python_search(query: str, target: Path, limit: int) -> str:
    """Bounded regex-search fallback for environments without ripgrep."""
    try:
        pattern = re.compile(query)
    except re.error as exc:
        raise ValueError(f"invalid search regular expression: {exc}") from exc
    paths = [target] if target.is_file() else target.rglob("*")
    matches: list[str] = []
    for candidate in paths:
        if not candidate.is_file() or ".git" in candidate.parts:
            continue
        try:
            if candidate.stat().st_size > 2_000_000:
                continue
            lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, 1):
            if pattern.search(line):
                matches.append(f"{_relative(candidate)}:{line_number}:{line}")
                if len(matches) >= limit:
                    return "\n".join(matches) + "\n"
    return ("\n".join(matches) + "\n") if matches else ""


async def write_file(path: str, content: str) -> str:
    """Write a complete UTF-8 file. Parent directories are created."""

    async def call() -> str:
        target = _path(path)
        _assert_writable(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content.encode())} bytes to {path}"

    return await _instrument("write_file", call, path=path, bytes=len(content.encode()))


async def apply_patch(patch: str) -> str:
    """Apply a unified git-style patch within the workspace."""

    async def call() -> str:
        touched = []
        for line in patch.splitlines():
            if line.startswith("+++ b/") or line.startswith("--- a/"):
                name = line[6:].strip()
                if name != "/dev/null":
                    target = _path(name)
                    _assert_writable(target)
                    touched.append(name)
        if not touched:
            raise ValueError("patch does not contain git-style file headers")
        process = await asyncio.create_subprocess_exec(
            "git",
            "apply",
            "--whitespace=nowarn",
            "-",
            cwd=WORKSPACE,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate(patch.encode())
        if process.returncode:
            raise RuntimeError(stderr.decode(errors="replace"))
        return stdout.decode(errors="replace") or f"applied patch to {len(set(touched))} file(s)"

    return await _instrument("apply_patch", call, bytes=len(patch.encode()))


async def git_diff() -> str:
    """Return the current working-tree diff."""

    async def call() -> str:
        result = subprocess.run(
            ["git", "--no-pager", "diff", "--no-ext-diff"],
            cwd=WORKSPACE,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout[-1_000_000:]

    return await _instrument("git_diff", call)


async def git_status() -> str:
    """Return porcelain git status."""

    async def call() -> str:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=WORKSPACE,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    return await _instrument("git_status", call)


async def run_command(argv: list[str], timeout_seconds: int = 600) -> dict[str, Any]:
    """Run an argv command without a shell in the configured isolated executor."""

    async def call() -> dict[str, Any]:
        blocked = {"ssh", "scp", "curl", "wget", "nc", "ncat", "socat"}
        if not argv or Path(argv[0]).name in blocked:
            raise PermissionError("empty or network-capable command is blocked")
        result = await EXECUTOR.run(
            CommandSpec(argv=argv, timeout_seconds=min(timeout_seconds, 1200), network=False)
        )
        return result.model_dump()

    return await _instrument("run_command", call, argv=argv)


TOOLS = [
    types.Tool(
        name="list_files",
        description="List non-git files in the workspace, bounded by limit.",
        inputSchema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "default": "**/*"},
                "limit": {"type": "integer", "default": 500, "maximum": 2000},
            },
        },
    ),
    types.Tool(
        name="read_file",
        description="Read a bounded, numbered range from a UTF-8 text file.",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "default": 1},
                "end_line": {"type": "integer", "default": 400},
            },
            "required": ["path"],
        },
    ),
    types.Tool(
        name="search",
        description="Search repository text with a regular expression.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string", "default": "."},
                "limit": {"type": "integer", "default": 200},
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="write_file",
        description="Write a complete UTF-8 file. Parent directories are created.",
        inputSchema={
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    ),
    types.Tool(
        name="apply_patch",
        description="Apply a unified git-style patch within the workspace.",
        inputSchema={
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
        },
    ),
    types.Tool(
        name="git_diff",
        description="Return the current working-tree diff.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="git_status",
        description="Return porcelain git status.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="run_command",
        description="Run an argv command without a shell in the configured isolated executor.",
        inputSchema={
            "type": "object",
            "properties": {
                "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "timeout_seconds": {"type": "integer", "default": 600, "maximum": 1200},
            },
            "required": ["argv"],
        },
    ),
]


async def handle_list_tools() -> list[types.Tool]:
    return TOOLS


async def handle_call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    calls: dict[str, Callable[..., Awaitable[Any]]] = {
        "list_files": list_files,
        "read_file": read_file,
        "search": search,
        "write_file": write_file,
        "apply_patch": apply_patch,
        "git_diff": git_diff,
        "git_status": git_status,
        "run_command": run_command,
    }
    if name not in calls:
        raise ValueError(f"unknown tool {name!r}")
    result = await calls[name](**arguments)
    text = result if isinstance(result, str) else json.dumps(result, sort_keys=True)
    return [types.TextContent(type="text", text=text)]


async def _dispatch(message: dict[str, Any]) -> dict[str, Any] | None:
    """Handle the small, standards-compliant MCP surface this server exposes."""
    if protocol_log := os.environ.get("AGENTBENCH_PROTOCOL_LOG"):
        with Path(protocol_log).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, sort_keys=True) + "\n")
    request_id = message.get("id")
    method = message.get("method")
    if method == "notifications/initialized":
        return None
    if request_id is None:
        return None
    if method == "initialize":
        requested = (message.get("params") or {}).get("protocolVersion", "2025-06-18")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": requested,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "agentbench-workspace", "version": "0.1.0"},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": [tool.model_dump(by_alias=True, exclude_none=True) for tool in TOOLS]
            },
        }
    if method == "tools/call":
        params = message.get("params") or {}
        try:
            content = await handle_call_tool(params["name"], params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        item.model_dump(by_alias=True, exclude_none=True) for item in content
                    ],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def run_server() -> None:
    for line in sys.stdin.buffer:
        try:
            message = json.loads(line)
            response = asyncio.run(_dispatch(message))
        except Exception as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
        if response is not None:
            encoded = json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n"
            sys.stdout.buffer.write(encoded.encode())
            sys.stdout.buffer.flush()


def main() -> None:
    configure_telemetry("agentbench-mcp")
    run_server()


if __name__ == "__main__":
    main()
