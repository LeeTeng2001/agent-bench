import pytest

from agentbench.adapters.scripted import ScriptedAdapter
from agentbench.models import ModelProfile, Usage


def test_cache_reads_and_writes_use_distinct_rates() -> None:
    adapter = ScriptedAdapter(
        ModelProfile(
            name="priced",
            model="model",
            input_cost_per_million=1.0,
            output_cost_per_million=10.0,
            cache_read_cost_per_million=0.1,
            cache_write_cost_per_million=1.25,
        )
    )

    usage = adapter.priced_usage(
        Usage(
            input_tokens=1_000_000,
            output_tokens=100_000,
            cache_read_tokens=600_000,
            cache_write_tokens=100_000,
        )
    )

    assert usage.cost_usd == pytest.approx(1.485)


def test_cache_rates_default_to_regular_input_rate() -> None:
    adapter = ScriptedAdapter(
        ModelProfile(name="priced", model="model", input_cost_per_million=1.0)
    )

    usage = adapter.priced_usage(
        Usage(input_tokens=1_000_000, cache_read_tokens=600_000, cache_write_tokens=100_000)
    )

    assert usage.cost_usd == pytest.approx(1.0)
