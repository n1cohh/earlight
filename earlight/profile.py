"""What was learned about one game, kept in a small file that can be passed on.

It holds how a selected item looks there, and names for the icons and numbers that have
no words beside them. No pictures and nothing the player typed.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np


def home() -> Path:
    return Path(os.environ.get("EARLIGHT_HOME") or Path.home() / ".earlight")


class Profile:
    def __init__(self, game: str, folder: Path | None = None):
        self.game = game
        name = re.sub(r"[^\w.-]+", "_", game).strip("._") or "unknown"
        self.path = (folder or home() / "games") / f"{name}.json"
        self.habit: list[float] | None = None
        self.names: list[dict] = []         # {"name": "Ammo", "box": [x0, y0, x1, y1]} in screen shares
        self.known = False
        try:
            data = json.loads(self.path.read_text("utf-8"))
            habit = data.get("habit")
            if isinstance(habit, list) and len(habit) == 6:
                self.habit = [float(v) for v in habit]
            self.names = [n for n in map(_name, data.get("names", [])) if n]
            self.known = True
        except (OSError, ValueError, TypeError, AttributeError):
            pass                            # a new game, or a damaged file: start over

    def label(self, q, shape) -> str | None:
        x, y = q.cx / shape[1], q.cy / shape[0]
        hits = [n for n in self.names if n["box"][0] <= x <= n["box"][2] and n["box"][1] <= y <= n["box"][3]]
        return min(hits, key=lambda n: _area(n["box"]))["name"] if hits else None

    def fix(self, line) -> bool:
        """True for a line that should never be mentioned."""
        return False

    def add(self, names: list[dict]) -> int:
        new = [n for n in map(_name, names) if n]
        fresh = [o for o in self.names if all(_overlap(o["box"], n["box"]) < .3 for n in new)]
        self.names = fresh + new
        return len(new)

    def save(self, habit: np.ndarray | None = None) -> None:
        if habit is not None:
            self.habit = [round(float(v), 2) for v in habit]
        if self.habit is None and not self.names:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps({"game": self.game, "habit": self.habit, "names": self.names}, indent=1,
                                   ensure_ascii=False), "utf-8")
        part.replace(self.path)

    def forget(self) -> None:
        self.habit, self.names, self.known = None, [], False
        self.path.unlink(missing_ok=True)


def _name(n) -> dict | None:
    """Files come from other people, so take nothing on trust."""
    try:
        name, box = " ".join(str(n["name"]).split())[:40], [float(v) for v in n["box"]]
    except (KeyError, TypeError, ValueError):
        return None
    ok = name and len(box) == 4 and 0 <= box[0] < box[2] <= 1.001 and 0 <= box[1] < box[3] <= 1.001
    return {"name": name, "box": [round(v, 4) for v in box]} if ok else None


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h / min(_area(a), _area(b)) if w > 0 and h > 0 else 0.0
