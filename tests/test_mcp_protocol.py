import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test_stdio_server_lists_controlled_tools(tmp_path: Path) -> None:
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
    assert {tool.name for tool in result.tools} == {
        "apply_patch",
        "git_diff",
        "git_status",
        "list_files",
        "read_file",
        "run_command",
        "search",
        "write_file",
    }
