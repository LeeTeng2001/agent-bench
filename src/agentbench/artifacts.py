from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .models import Event


class ArtifactStore:
    def __init__(self, root: Path, run_id: str) -> None:
        self.directory = (root / run_id).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"

    def write_json(self, name: str, value: BaseModel | dict[str, Any] | list[Any]) -> Path:
        path = self.directory / name
        if isinstance(value, BaseModel):
            payload: Any = value.model_dump(mode="json")
        else:
            payload = value
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def write_text(self, name: str, value: str) -> Path:
        path = self.directory / name
        path.write_text(value, encoding="utf-8")
        return path

    def event(self, event: Event) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
