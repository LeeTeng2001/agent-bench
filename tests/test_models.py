import pytest
from pydantic import ValidationError

from agentbench.models import CommandSpec, Usage


def test_usage_add() -> None:
    total = Usage(input_tokens=2, cost_usd=0.1)
    total.add(
        Usage(
            input_tokens=3,
            output_tokens=4,
            cache_read_tokens=2,
            cache_write_tokens=1,
            turns=1,
            cost_usd=0.2,
        )
    )
    assert total.input_tokens == 5
    assert total.output_tokens == 4
    assert total.cache_read_tokens == 2
    assert total.cache_write_tokens == 1
    assert total.turns == 1
    assert total.cost_usd == pytest.approx(0.3)


def test_command_requires_argv() -> None:
    with pytest.raises(ValidationError):
        CommandSpec(argv=[])
