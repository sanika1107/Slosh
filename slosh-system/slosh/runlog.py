"""JSON-lines logs written by the engine and read by the evaluator and the dashboard."""
from __future__ import annotations

import json
import pathlib


class JsonlWriter:
    def __init__(self, path: pathlib.Path):
        self.path = path
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, obj: dict) -> None:
        self._fh.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line still being written by a live run
    return out
