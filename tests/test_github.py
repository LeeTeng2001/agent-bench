import httpx
import pytest

from agentbench.github import fetch_issue, parse_github_repo


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/openai/openai-agents-python", ("openai", "openai-agents-python")),
        ("https://github.com/openai/openai-agents-python.git", ("openai", "openai-agents-python")),
        ("git@github.com:openai/openai-agents-python.git", ("openai", "openai-agents-python")),
    ],
)
def test_parse_github_repo(url: str, expected: tuple[str, str]) -> None:
    assert parse_github_repo(url) == expected


def test_reject_non_github_repo() -> None:
    with pytest.raises(ValueError):
        parse_github_repo("https://example.com/owner/repo")


async def test_rejected_github_token_has_actionable_error(monkeypatch) -> None:
    class UnauthorizedClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url: str) -> httpx.Response:
            return httpx.Response(401, request=httpx.Request("GET", url))

    monkeypatch.setenv("GITHUB_TOKEN", "invalid")
    monkeypatch.setattr(
        "agentbench.github.httpx.AsyncClient", lambda **kwargs: UnauthorizedClient()
    )

    with pytest.raises(RuntimeError, match="remove GITHUB_TOKEN"):
        await fetch_issue("https://github.com/example/repo", 1)
