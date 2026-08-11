from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import TypeAdapter

from .models import BenchmarkSuite, ModelProfile


def _load_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_model_profile(path: Path, name: str | None = None) -> ModelProfile:
    data = _load_yaml(path)
    if name is not None:
        if not isinstance(data, dict) or name not in data:
            raise ValueError(f"model profile {name!r} not found in {path}")
        data = data[name]
    return TypeAdapter(ModelProfile).validate_python(data)


def load_suite(path: Path) -> BenchmarkSuite:
    return TypeAdapter(BenchmarkSuite).validate_python(_load_yaml(path))
