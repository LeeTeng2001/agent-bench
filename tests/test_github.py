import pytest

from agentbench.github import parse_github_repo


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
