import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test_stdio_server_lists_controlled_tools(tmp_path: Path) -> None:
    (tmp_path / "example.py").write_text("value = 1\n")
    env = {
        **os.environ,
        "AGENTBENCH_WORKSPACE": str(tmp_path),
        "AGENTBENCH_WRITE_MODE": "none",
        "AGENTBENCH_TOOL_EVENTS": str(tmp_path / "tools.jsonl"),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentbench.mcp_server"],
        env=env,
    )
    async with (
        stdio_client(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        result = await session.list_tools()
        listing = await session.call_tool("list_files", {"pattern": "*.py"})
    assert {tool.name for tool in result.tools} == {
        "apply_patch",
        "edit_file",
        "git_diff",
        "git_status",
        "list_files",
        "read_file",
        "run_command",
        "search",
        "write_file",
    }
    tools = {tool.name: tool for tool in result.tools}
    assert tools["read_file"].annotations is not None
    assert tools["read_file"].annotations.readOnlyHint is True
    assert tools["edit_file"].annotations is not None
    assert tools["edit_file"].annotations.destructiveHint is True
    payload = json.loads(listing.content[0].text)  # type: ignore[union-attr]
    assert payload["paths"] == ["example.py"]
    assert payload["truncated"] is False
