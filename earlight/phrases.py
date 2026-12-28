"""The few words Earlight says itself. Everything else is the game's own text."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent / "lang"


class Phrases:
    def __init__(self, lang: str = "en"):
        path = HERE / f"{lang}.json"
        self.en = json.loads((HERE / "en.json").read_text("utf-8"))
        self.own = json.loads(path.read_text("utf-8")) if path.exists() else {}
        self.lang = lang if path.exists() else "en"

    def __call__(self, name: str, /, **values) -> str:
        return (self.own.get(name) or self.en[name]).format(**values)
