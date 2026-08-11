from __future__ import annotations

import os
import re
from pathlib import Path

import httpx

from .models import Issue

GITHUB_REPO = re.compile(
    r"^(?:https://github\.com/|git@github\.com:)(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?/?$"
)


def parse_github_repo(url: str) -> tuple[str, str]:
    match = GITHUB_REPO.match(url)
    if not match:
        raise ValueError("v1 requires a GitHub repository URL")
    return match.group("owner"), match.group("repo")


async def fetch_issue(repo_url: str, number: int) -> Issue:
    owner, repo = parse_github_repo(repo_url)
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=30, headers=headers) as client:
        response = await client.get(f"https://api.github.com/repos/{owner}/{repo}/issues/{number}")
        if response.status_code == 401 and token:
            raise RuntimeError(
                "GitHub rejected GITHUB_TOKEN (401 Unauthorized). Replace the expired/invalid "
                "token, or remove GITHUB_TOKEN to access public repositories anonymously."
            )
        response.raise_for_status()
    data = response.json()
    if "pull_request" in data:
        raise ValueError(f"#{number} is a pull request, not an issue")
    return Issue(
        number=data["number"],
        title=data["title"],
        body=data.get("body") or "",
        html_url=data["html_url"],
        state=data["state"],
    )


async def clone_repository(repo_url: str, destination: Path, base_sha: str | None) -> str:
    process = await asyncio_create(
        "git", "clone", "--quiet", "--no-tags", repo_url, str(destination)
    )
    if process[0] != 0:
        raise RuntimeError(f"git clone failed: {process[2]}")
    if base_sha:
        checkout = await asyncio_create(
            "git", "-C", str(destination), "checkout", "--quiet", base_sha
        )
        if checkout[0] != 0:
            raise RuntimeError(f"git checkout failed: {checkout[2]}")
    rev = await asyncio_create("git", "-C", str(destination), "rev-parse", "HEAD")
    if rev[0] != 0:
        raise RuntimeError(f"git rev-parse failed: {rev[2]}")
    return rev[1].strip()


async def asyncio_create(*argv: str) -> tuple[int, str, str]:
    import asyncio

    process = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await process.communicate()
    return process.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")
