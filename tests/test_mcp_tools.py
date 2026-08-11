import hashlib
import subprocess
from pathlib import Path

import pytest

from agentbench import mcp_server


def configure(monkeypatch, tmp_path: Path, mode: str = "code") -> None:
    monkeypatch.setattr(mcp_server, "WORKSPACE", tmp_path)
    monkeypatch.setattr(mcp_server, "EVENT_PATH", tmp_path / "tool-events.jsonl")
    monkeypatch.setattr(mcp_server, "WRITE_MODE", mode)
    monkeypatch.setattr(mcp_server, "PHASE", "implement")
    monkeypatch.setattr(mcp_server, "FROZEN", {})


async def test_search_falls_back_when_ripgrep_is_unavailable(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "source.go").write_text("package demo\n\nfunc findNeedle() {}\n")
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp_server.shutil, "which", lambda executable: None)

    result = await mcp_server.search(r"func findNeedle", ".")

    assert "source.go:3:func findNeedle() {}" in result


async def test_list_files_reports_pagination_and_truncation(monkeypatch, tmp_path: Path) -> None:
    for name in ("a.py", "b.py", "c.txt"):
        (tmp_path / name).write_text(name)
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp_server.shutil, "which", lambda executable: None)

    first = await mcp_server.list_files("*.py", limit=1)
    second = await mcp_server.list_files("*.py", limit=1, offset=first["next_offset"])

    assert first["paths"] == ["a.py"]
    assert first["truncated"] is True
    assert first["next_offset"] == 1
    assert second["paths"] == ["b.py"]
    assert second["truncated"] is False


async def test_list_files_fallback_respects_gitignore(monkeypatch, tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    (tmp_path / "visible.py").write_text("visible\n")
    (tmp_path / "ignored.py").write_text("ignored\n")
    configure(monkeypatch, tmp_path)
    monkeypatch.setattr(mcp_server.shutil, "which", lambda executable: None)

    result = await mcp_server.list_files("*.py")

    assert result["paths"] == ["visible.py"]
    assert result["backend"] == "git"


async def test_read_file_is_numbered_bounded_and_hashes_content(
    monkeypatch, tmp_path: Path
) -> None:
    target = tmp_path / "large.py"
    target.write_text("one\ntwo\nthree\nfour\n")
    configure(monkeypatch, tmp_path)

    result = await mcp_server.read_file("large.py", start_line=2, limit=2)

    assert result["content"] == "2: two\n3: three"
    assert result["truncated"] is True
    assert result["next_start_line"] == 4
    assert result["total_lines"] is None
    assert result["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()


async def test_read_file_rejects_binary_content(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "image.bin").write_bytes(b"abc\x00def")
    configure(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="binary"):
        await mcp_server.read_file("image.bin")


async def test_write_file_requires_explicit_versioned_overwrite(
    monkeypatch, tmp_path: Path
) -> None:
    target = tmp_path / "existing.py"
    target.write_text("old\n")
    configure(monkeypatch, tmp_path)

    with pytest.raises(FileExistsError, match="already exists"):
        await mcp_server.write_file("existing.py", "new\n")
    with pytest.raises(ValueError, match="expected_sha256"):
        await mcp_server.write_file("existing.py", "new\n", overwrite=True)
    with pytest.raises(ValueError, match="stale file"):
        await mcp_server.write_file(
            "existing.py", "new\n", overwrite=True, expected_sha256="0" * 64
        )

    before = hashlib.sha256(target.read_bytes()).hexdigest()
    result = await mcp_server.write_file(
        "existing.py", "new\n", overwrite=True, expected_sha256=before
    )

    assert target.read_text() == "new\n"
    assert result["before_sha256"] == before
    assert result["after_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert result["diff"]


async def test_write_file_creates_parent_directories(monkeypatch, tmp_path: Path) -> None:
    configure(monkeypatch, tmp_path, "tests")

    result = await mcp_server.write_file("tests/unit/test_new.py", "def test_new(): pass\n")

    assert result["created"] is True
    assert (tmp_path / "tests/unit/test_new.py").is_file()
    assert (tmp_path / "tests/unit/test_new.py").stat().st_mode & 0o777 == 0o644


async def test_edit_file_requires_unique_exact_match(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("value = 1\nvalue = 1\n")
    configure(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="matched 2 locations"):
        await mcp_server.edit_file("app.py", "value = 1", "value = 2")

    result = await mcp_server.edit_file(
        "app.py", "value = 1", "value = 2", replace_all=True
    )

    assert target.read_text() == "value = 2\nvalue = 2\n"
    assert result["replacements"] == 2


async def test_edit_file_rejects_stale_hash_without_writing(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("value = 1\n")
    configure(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="stale file"):
        await mcp_server.edit_file(
            "app.py", "value = 1", "value = 2", expected_sha256="f" * 64
        )

    assert target.read_text() == "value = 1\n"


async def test_edit_file_preserves_bom_crlf_and_mode(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "script.py"
    target.write_bytes(mcp_server.UTF8_BOM + b"one\r\ntwo\r\n")
    target.chmod(0o755)
    configure(monkeypatch, tmp_path)

    await mcp_server.edit_file("script.py", "one\ntwo", "one\nchanged")

    assert target.read_bytes() == mcp_server.UTF8_BOM + b"one\r\nchanged\r\n"
    assert target.stat().st_mode & 0o777 == 0o755


async def test_apply_patch_preflights_and_returns_file_hashes(monkeypatch, tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    target = tmp_path / "app.py"
    target.write_text("value = 1\n")
    configure(monkeypatch, tmp_path)
    patch = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-value = 1
+value = 2
"""

    result = await mcp_server.apply_patch(patch)

    assert target.read_text() == "value = 2\n"
    assert result["count"] == 1
    assert result["changed_files"][0]["before_sha256"]
    assert result["changed_files"][0]["after_sha256"]
