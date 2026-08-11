from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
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

MAX_LIST_LIMIT = 1000
MAX_SCANNED_FILES = 100_000
MAX_LIST_OFFSET = MAX_SCANNED_FILES
MAX_READ_LINES = 2000
MAX_READ_BYTES = 50_000
MAX_LINE_CHARS = 2000
MAX_DIFF_BYTES = 50_000
UTF8_BOM = b"\xef\xbb\xbf"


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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounded(value: int, *, minimum: int, maximum: int, name: str) -> int:
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return min(value, maximum)


def _is_binary(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    text = sample.decode("utf-8", errors="replace")
    return text.count("\ufffd") / max(len(text), 1) > 0.1


def _read_utf8(path: Path) -> tuple[str, bool]:
    raw = path.read_bytes()
    if _is_binary(raw[:4096]):
        raise ValueError(f"binary file cannot be edited as UTF-8 text: {_relative(path)}")
    bom = raw.startswith(UTF8_BOM)
    payload = raw[len(UTF8_BOM) :] if bom else raw
    try:
        return payload.decode("utf-8"), bom
    except UnicodeDecodeError as exc:
        raise ValueError(f"file is not valid UTF-8 text: {_relative(path)}") from exc


def _atomic_write(path: Path, content: str, *, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    previous_mode = path.stat().st_mode & 0o777 if path.exists() else None
    payload = (UTF8_BOM if bom else b"") + content.encode("utf-8")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(previous_mode if previous_mode is not None else 0o644)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _diff(old: str, new: str, path: str) -> tuple[str, bool, int, int]:
    lines = list(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )
    additions = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
    deletions = sum(line.startswith("-") and not line.startswith("---") for line in lines)
    rendered = "".join(lines)
    encoded = rendered.encode("utf-8")
    if len(encoded) <= MAX_DIFF_BYTES:
        return rendered, False, additions, deletions
    clipped = encoded[:MAX_DIFF_BYTES].decode("utf-8", errors="ignore")
    return clipped + "\n... diff truncated ...\n", True, additions, deletions


def _write_result(path: Path, old: str, new: str, before: str | None) -> dict[str, Any]:
    relative = _relative(path)
    patch, truncated, additions, deletions = _diff(old, new, relative)
    return {
        "path": relative,
        "created": before is None,
        "bytes_written": path.stat().st_size,
        "before_sha256": before,
        "after_sha256": _digest(path),
        "additions": additions,
        "deletions": deletions,
        "diff": patch,
        "diff_truncated": truncated,
    }


def _matches_glob(relative: Path, pattern: str) -> bool:
    return relative.match(pattern) or (
        pattern.startswith("**/") and relative.match(pattern.removeprefix("**/"))
    )


def _use_file_line_endings(value: str, file_content: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\n", "\r\n") if "\r\n" in file_content else normalized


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
        encoded_result = json.dumps(result, ensure_ascii=False, default=str).encode("utf-8")
        result_meta: dict[str, Any] = {"output_bytes": len(encoded_result)}
        if isinstance(result, dict):
            for key in (
                "backend",
                "bytes_returned",
                "count",
                "diff_truncated",
                "lines_returned",
                "patch_truncated",
                "truncated",
            ):
                if key in result:
                    result_meta[key] = result[key]
        _record(name, started, True, {**detail, "result": result_meta})
        return result
    except Exception as exc:
        _record(
            name,
            started,
            False,
            {**detail, "error": type(exc).__name__, "message": str(exc)[:1000]},
        )
        raise


async def list_files(
    pattern: str = "**/*",
    path: str = ".",
    limit: int = 100,
    offset: int = 0,
    include_ignored: bool = False,
) -> dict[str, Any]:
    """List files with explicit pagination and truncation metadata."""

    async def call() -> dict[str, Any]:
        if not pattern or "\x00" in pattern or Path(pattern).is_absolute():
            raise ValueError("pattern must be a non-empty relative glob")
        page_limit = _bounded(limit, minimum=1, maximum=MAX_LIST_LIMIT, name="limit")
        page_offset = _bounded(offset, minimum=0, maximum=MAX_LIST_OFFSET, name="offset")
        target = _path(path)
        if not target.is_dir():
            raise ValueError(f"list path is not a directory: {path}")

        items: list[str] = []
        scan_truncated = False
        backend = "pathlib"
        rg = shutil.which("rg")
        if rg:
            backend = "ripgrep"
            argv = [rg, "--files", "--glob", pattern, "--glob", "!.git/**"]
            if include_ignored:
                argv.extend(["--hidden", "--no-ignore"])
            argv.extend(["--", str(target)])
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=WORKSPACE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            assert process.stdout is not None
            async for raw_line in process.stdout:
                candidate = Path(raw_line.decode(errors="replace").rstrip("\n"))
                resolved = candidate if candidate.is_absolute() else WORKSPACE / candidate
                try:
                    items.append(_relative(resolved.resolve()))
                except ValueError:
                    continue
                if len(items) >= MAX_SCANNED_FILES:
                    scan_truncated = True
                    process.terminate()
                    break
            _, stderr = await process.communicate()
            if process.returncode not in (0, 1, -15):
                raise RuntimeError(stderr.decode(errors="replace"))
        elif (WORKSPACE / ".git").exists() and not include_ignored:
            backend = "git"
            result = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=WORKSPACE,
                check=False,
                capture_output=True,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors="replace"))
            for raw_name in result.stdout.split(b"\x00"):
                if not raw_name:
                    continue
                candidate = WORKSPACE / raw_name.decode(errors="replace")
                try:
                    relative_to_target = candidate.relative_to(target)
                except ValueError:
                    continue
                if not candidate.is_file() or not _matches_glob(relative_to_target, pattern):
                    continue
                items.append(_relative(candidate.resolve()))
                if len(items) >= MAX_SCANNED_FILES:
                    scan_truncated = True
                    break
        else:
            for candidate in target.glob(pattern):
                if not candidate.is_file() or ".git" in candidate.parts:
                    continue
                try:
                    items.append(_relative(candidate.resolve()))
                except ValueError:
                    continue
                if len(items) >= MAX_SCANNED_FILES:
                    scan_truncated = True
                    break

        items = sorted(set(items))
        page = items[page_offset : page_offset + page_limit]
        truncated = scan_truncated or page_offset + len(page) < len(items)
        return {
            "paths": page,
            "count": len(page),
            "offset": page_offset,
            "limit": page_limit,
            "truncated": truncated,
            "next_offset": page_offset + len(page) if truncated and page else None,
            "scanned": len(items),
            "scan_truncated": scan_truncated,
            "backend": backend,
            "pattern": pattern,
            "path": _relative(target) if target != WORKSPACE else ".",
        }

    return await _instrument("list_files", call, pattern=pattern, path=path, offset=offset)


async def read_file(
    path: str,
    start_line: int = 1,
    limit: int = 400,
    max_bytes: int = MAX_READ_BYTES,
    end_line: int | None = None,
) -> dict[str, Any]:
    """Stream a bounded, numbered range from a UTF-8 text file."""

    async def call() -> dict[str, Any]:
        target = _path(path)
        if not target.is_file():
            suggestions = sorted(
                candidate.name
                for candidate in target.parent.glob(f"{target.stem}*")
                if candidate.is_file()
            )[:3]
            hint = f"; similar files: {', '.join(suggestions)}" if suggestions else ""
            raise FileNotFoundError(f"file not found: {path}{hint}")
        start = _bounded(start_line, minimum=1, maximum=10_000_000, name="start_line")
        line_limit = _bounded(limit, minimum=1, maximum=MAX_READ_LINES, name="limit")
        byte_limit = _bounded(
            max_bytes, minimum=1024, maximum=MAX_READ_BYTES, name="max_bytes"
        )
        if end_line is not None:
            if end_line < start:
                raise ValueError("end_line must not be before start_line")
            line_limit = min(line_limit, end_line - start + 1)

        with target.open("rb") as handle:
            sample = handle.read(4096)
            if _is_binary(sample):
                raise ValueError(f"binary file cannot be read as text: {path}")
            handle.seek(0)
            rendered: list[str] = []
            returned_bytes = 0
            next_line: int | None = None
            total_lines = 0
            long_lines_truncated = 0
            for number, raw_line in enumerate(handle, 1):
                total_lines = number
                if number < start:
                    continue
                if len(rendered) >= line_limit:
                    next_line = number
                    break
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if number == 1:
                    text = text.removeprefix("\ufeff")
                if len(text) > MAX_LINE_CHARS:
                    text = text[:MAX_LINE_CHARS] + "… [line truncated]"
                    long_lines_truncated += 1
                output_line = f"{number}: {text}"
                size = len(output_line.encode("utf-8")) + 1
                if rendered and returned_bytes + size > byte_limit:
                    next_line = number
                    break
                if size > byte_limit:
                    encoded = output_line.encode("utf-8")[:byte_limit]
                    output_line = encoded.decode("utf-8", errors="ignore") + "… [byte limit]"
                    size = len(output_line.encode("utf-8"))
                rendered.append(output_line)
                returned_bytes += size

        truncated = next_line is not None
        return {
            "path": _relative(target),
            "content": "\n".join(rendered),
            "start_line": start,
            "end_line": start + len(rendered) - 1 if rendered else None,
            "lines_returned": len(rendered),
            "bytes_returned": returned_bytes,
            "truncated": truncated,
            "next_start_line": next_line,
            "total_lines": None if truncated else total_lines,
            "long_lines_truncated": long_lines_truncated,
            "sha256": _digest(target),
        }

    return await _instrument("read_file", call, path=path, start_line=start_line)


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


async def write_file(
    path: str,
    content: str,
    overwrite: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Create a UTF-8 file, or explicitly overwrite a known version."""

    async def call() -> dict[str, Any]:
        target = _path(path)
        _assert_writable(target)
        exists = target.exists()
        if exists and not target.is_file():
            raise ValueError(f"write target is not a regular file: {path}")
        before = _digest(target) if exists else None
        if exists and not overwrite:
            raise FileExistsError(
                "file already exists; use edit_file for targeted changes or set overwrite=true "
                "with expected_sha256 for an intentional full replacement"
            )
        if exists and not expected_sha256:
            raise ValueError("expected_sha256 is required when overwriting an existing file")
        if expected_sha256 is not None and expected_sha256 != before:
            raise ValueError(
                f"stale file: expected sha256 {expected_sha256}, current sha256 {before}"
            )
        old, bom = _read_utf8(target) if exists else ("", False)
        _atomic_write(target, content, bom=bom)
        return _write_result(target, old, content, before)

    return await _instrument("write_file", call, path=path, bytes=len(content.encode()))


async def edit_file(
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Replace exact, current text in a UTF-8 file."""

    async def call() -> dict[str, Any]:
        target = _path(path)
        _assert_writable(target)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        if not old_text:
            raise ValueError("old_text must be non-empty; use write_file to create a file")
        if old_text == new_text:
            raise ValueError("old_text and new_text are identical")
        before = _digest(target)
        if expected_sha256 is not None and expected_sha256 != before:
            raise ValueError(
                f"stale file: expected sha256 {expected_sha256}, current sha256 {before}"
            )
        old, bom = _read_utf8(target)
        matched_text = _use_file_line_endings(old_text, old)
        replacement_text = _use_file_line_endings(new_text, old)
        occurrences = old.count(matched_text)
        if occurrences == 0:
            raise ValueError("old_text was not found exactly; re-read the file and retry")
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"old_text matched {occurrences} locations; provide more context "
                "or set replace_all=true"
            )
        new = (
            old.replace(matched_text, replacement_text)
            if replace_all
            else old.replace(matched_text, replacement_text, 1)
        )
        _atomic_write(target, new, bom=bom)
        result = _write_result(target, old, new, before)
        result["replacements"] = occurrences if replace_all else 1
        return result

    return await _instrument("edit_file", call, path=path)


async def apply_patch(patch: str) -> dict[str, Any]:
    """Apply a unified git-style patch within the workspace."""

    async def call() -> dict[str, Any]:
        touched: list[str] = []
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                try:
                    fields = shlex.split(line)
                except ValueError as exc:
                    raise ValueError(f"invalid diff header: {line}") from exc
                if len(fields) == 4:
                    for name in fields[2:4]:
                        if name.startswith(("a/", "b/")):
                            touched.append(name[2:])
            if line.startswith("+++ b/") or line.startswith("--- a/"):
                name = line[6:].strip()
                if name != "/dev/null":
                    touched.append(name)
        if not touched:
            raise ValueError("patch does not contain git-style file headers")
        touched = sorted(set(touched))
        before: dict[str, str | None] = {}
        for name in touched:
            target = _path(name)
            _assert_writable(target)
            before[name] = _digest(target) if target.is_file() else None
        check = await asyncio.create_subprocess_exec(
            "git",
            "apply",
            "--check",
            "--whitespace=nowarn",
            "-",
            cwd=WORKSPACE,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, check_stderr = await check.communicate(patch.encode())
        if check.returncode:
            raise RuntimeError(f"patch preflight failed: {check_stderr.decode(errors='replace')}")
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
        files = []
        for name in touched:
            target = _path(name)
            files.append(
                {
                    "path": name,
                    "before_sha256": before[name],
                    "after_sha256": _digest(target) if target.is_file() else None,
                }
            )
        encoded = patch.encode("utf-8")
        return {
            "changed_files": files,
            "count": len(files),
            "patch_bytes": len(encoded),
            "patch_sha256": hashlib.sha256(encoded).hexdigest(),
            "message": stdout.decode(errors="replace") or "patch applied successfully",
        }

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
        description=(
            "List workspace files matching a relative glob. Results are deterministic, paginated, "
            "gitignore-aware when ripgrep is available, and explicitly report truncation."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "default": "**/*"},
                "path": {"type": "string", "default": "."},
                "limit": {"type": "integer", "default": 100, "maximum": MAX_LIST_LIMIT},
                "offset": {"type": "integer", "default": 0, "maximum": MAX_LIST_OFFSET},
                "include_ignored": {"type": "boolean", "default": False},
            },
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    ),
    types.Tool(
        name="read_file",
        description=(
            "Read a bounded, numbered UTF-8 text range. Returns sha256, byte/line limits, "
            "truncation, and next_start_line for continuation. Rejects binary files."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "default": 1},
                "limit": {"type": "integer", "default": 400, "maximum": MAX_READ_LINES},
                "max_bytes": {
                    "type": "integer",
                    "default": MAX_READ_BYTES,
                    "maximum": MAX_READ_BYTES,
                },
                "end_line": {
                    "type": "integer",
                    "description": "Deprecated inclusive end; limit is preferred.",
                },
            },
            "required": ["path"],
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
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
        annotations=types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    ),
    types.Tool(
        name="write_file",
        description=(
            "Create a complete UTF-8 file. Existing files require overwrite=true and the "
            "sha256 returned by read_file; prefer edit_file for targeted changes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
                "expected_sha256": {"type": "string"},
            },
            "required": ["path", "content"],
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
        ),
    ),
    types.Tool(
        name="edit_file",
        description=(
            "Replace exact text in an existing UTF-8 file. The match must be unique unless "
            "replace_all=true. An optional expected_sha256 rejects stale edits."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "replace_all": {"type": "boolean", "default": False},
                "expected_sha256": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
        ),
    ),
    types.Tool(
        name="apply_patch",
        description="Apply a unified git-style patch within the workspace.",
        inputSchema={
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
        ),
    ),
    types.Tool(
        name="git_diff",
        description="Return the current working-tree diff.",
        inputSchema={"type": "object", "properties": {}},
        annotations=types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    ),
    types.Tool(
        name="git_status",
        description="Return porcelain git status.",
        inputSchema={"type": "object", "properties": {}},
        annotations=types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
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
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
        ),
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
        "edit_file": edit_file,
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
