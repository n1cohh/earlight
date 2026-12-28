"""Reading text off a frame, and not reading the same text twice."""
from __future__ import annotations

import logging
import os
from dataclasses import replace

import cv2
import numpy as np

from .focus import groups, oddness
from .screen import Line, alike, drift, grey, grow, ink, iou, look, numbers, part, same_picture, tighten
from .words import correct, known_phrase

SIDE = 960      # the finder sees the screen at this width; the reader sees full size
BUDGET = 10     # how many new lines are read before the engine gets to say something
SHORT = set("a i am an as at be by do go he hi if in is it me mr my no of oh ok on or pm so to tv ui up us vs we "
            "de el la le un en es et du il ti da".split())
KEEP = .86      # how alike a line must look to reuse what was read before


class Reader:
    def __init__(self, threads: int | None = None, min_conf: float = .6):
        logging.disable(logging.INFO)
        from rapidocr import RapidOCR
        logging.disable(logging.NOTSET)
        params = {"Global.log_level": "error", "Det.limit_side_len": SIDE, "Det.limit_type": "max",
                  "Global.use_cls": False}
        if threads:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        try:
            import onnxruntime
            if "DmlExecutionProvider" in onnxruntime.get_available_providers() and not os.environ.get("EARLIGHT_CPU"):
                params["EngineConfig.onnxruntime.use_dml"] = True
        except ImportError:
            pass
        self.ocr = RapidOCR(params=params)
        # The models load on first use. Do that now, not in the middle of a game.
        warm = np.full((64, 320, 3), 255, np.uint8)
        cv2.putText(warm, "Earlight", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        self.ocr(warm)
        self.min_conf = min_conf
        self.read_count = self.reused_count = 0

    def read(self, frame: np.ndarray, known: list[Line] = ()) -> list[Line]:
        """Find every line and read the ones that are new, the most telling first. Past
        BUDGET lines the rest come back marked `unread` and wait for the next call."""
        g = grey(frame)
        out: list[Line] = []
        new: list[Line] = []
        before: dict[int, Line] = {}
        for q in self._again(known, g) or self._find(frame):
            box = (max(0, int(q[:, 0].min())), max(0, int(q[:, 1].min())),
                   min(frame.shape[1], int(q[:, 0].max()) + 1), min(frame.shape[0], int(q[:, 1].max()) + 1))
            if box[3] - box[1] < 7 or box[2] - box[0] < 5 or box[3] - box[1] > 2.2 * (box[2] - box[0]):
                continue
            old = max(known, key=lambda k: iou(k.found or k.box, box), default=None)
            if old is not None and not old.unread and old.conf > .85 \
                    and iou(old.found or old.box, box) > .6 and box[2] - (old.found or old.box)[2] < 1.2 * old.h \
                    and (slid := self._slid(old, frame, g)) is not None:
                dx, dy = slid
                out.append(replace(old, box=_shift(old.box, dx, dy), found=_shift(old.found or old.box, dx, dy)))
                self.reused_count += 1
            else:
                new.append(Line("", 0.0, tighten(box, g), found=box, unread=True))
                if old is not None and iou(old.found or old.box, box) > .5:
                    new[-1].restless = old.restless
                    before[id(new[-1])] = old
        _untangle(new, g)
        out += new
        part(out)
        for line in out:
            if line.mask is None:
                ink(line, frame)
        first = self._order(new, out, frame)[:BUDGET]
        crops = [frame[q.found[1]:q.found[3], q.found[0]:q.found[2]] for q in first]
        for q, (raw, conf) in zip(first, self._recognise(crops)):
            q.raw, q.conf, q.unread = raw.strip(), conf, False
            q.text = correct(_respace(q.raw, q))
            old = before.get(id(q))
            if old is not None and not old.unread and numbers(old.text) == numbers(q.text) and \
                    abs(len(old.text) - len(q.text)) <= 2 + .1 * len(q.text) and q.w < 1.1 * old.w and \
                    (known_phrase(old.text) or old.conf >= conf) and .6 < alike(old.text, q.text) < 1:
                # The same words over scenery that moved. Keep the clearer reading.
                q.text, q.conf = old.text, max(old.conf, conf)
        self.read_count += len(crops)
        out = [q for q in out if q.unread or q.text and q.conf >= self.min_conf]
        return sorted(out, key=lambda q: (q.box[1], q.box[0]))

    def _again(self, known: list[Line], g: np.ndarray) -> list[np.ndarray]:
        """While lines are still waiting to be read, there is no need to look for them a
        second time, as long as they are where they were."""
        waiting = [q for q in known if q.unread]
        if not waiting or sum(self._same(q, g) for q in waiting) < .8 * len(waiting):
            return []
        boxes = [q.found or q.box for q in known]
        return [np.array([[a, b], [c - 1, d - 1]]) for a, b, c, d in boxes]

    @staticmethod
    def _order(new: list[Line], lines: list[Line], frame: np.ndarray) -> list[Line]:
        """What the player needs first: whatever looks selected, then the headings and
        the main menu, and the small print last."""
        if len(new) <= BUDGET:
            return new
        looks = np.array([look(q, frame) for q in lines])
        odd = dict(zip(map(id, lines), oddness(looks, groups(lines))))
        tall = float(np.median([q.h for q in lines]))
        top = sorted(new, key=lambda q: -odd[id(q)])[:3]
        head = min(new, key=lambda q: q.box[1])
        top += [head] if not any(head is t for t in top) else []
        rest = [q for q in new if not any(q is t for t in top)]
        beside = [q for q in rest if any(abs(q.cy - t.cy) < .4 * t.h for t in top)]
        rest = [q for q in rest if not any(q is t for t in beside)]
        return top + beside + sorted(rest, key=lambda q: (-round(q.h / tall * 2), q.box[1]))

    def _slid(self, old: Line, frame: np.ndarray, g: np.ndarray) -> tuple[int, int] | None:
        """Where a line went, if it is still the same line: (0, 0) when it stayed."""
        if self._same(old, g):
            return 0, 0
        score, dx, dy = drift(old, frame, 6)
        if score < .75 or (dx, dy) == (0, 0):
            return None
        there = replace(old, box=_shift(old.box, dx, dy))
        return (dx, dy) if self._same(there, g) else None

    @staticmethod
    def _same(old: Line, g: np.ndarray) -> bool:
        if old.patch is None:
            return False
        x0, y0, x1, y1 = grow(old.box, old.h * .35, old.h * .15, g.shape)
        now = g[y0:y1, x0:x1]
        if now.shape != old.patch.shape:
            return False
        # The last few letters are checked on their own, or "Lives 3" passes for "Lives 2".
        # Without digits a looser match will do, because scenery moves behind the letters.
        keep = KEEP if numbers(old.text) else KEEP - .2
        n = max(2, now.shape[1] // max(8, int(old.h * .9)))
        return all(same_picture(a, b) > keep - .14 for a, b in
                   zip(np.array_split(now, n, 1), np.array_split(old.patch, n, 1))) \
            and same_picture(now, old.patch) > keep

    def _find(self, frame: np.ndarray) -> list[np.ndarray]:
        found = self.ocr.text_det(frame).boxes
        return [] if found is None else [np.asarray(q) for q in found]

    def _recognise(self, crops: list[np.ndarray]):
        if not crops:
            return []
        from rapidocr.ch_ppocr_rec.typings import TextRecInput
        r = self.ocr.text_rec(TextRecInput(img=[np.ascontiguousarray(c) for c in crops]))
        return list(zip(r.txts or [""] * len(crops), [float(s) for s in r.scores or [0] * len(crops)]))


def _respace(text: str, q: Line) -> str:
    """The reader now and then puts a space inside a word ("go ne"), and a voice then says
    two. The picture knows better: count the gaps that are really there and join words
    until they fit the widths between them."""
    words = text.split()
    if not any(len(w.strip(".,!?'")) < 3 and w.isalpha() and w.lower() not in SHORT for w in words):
        return text                         # nothing looks like a torn-off piece
    if len(words) < 2 or q.mask is None or q.mask.shape[1] < 2 * q.h:
        return text
    on = np.flatnonzero(q.mask.any(0))
    if len(on) < 4:
        return text
    steps = np.diff(on)
    cuts = np.flatnonzero(steps > max(3, .17 * q.h))
    runs = np.split(on, cuts + 1)
    size = np.array([r[-1] - r[0] + 1 for r in runs], float)
    n, k = len(words), len(runs)
    if k >= n or n - k > 4:
        return text
    chars = np.array([len(w) for w in words], float)
    unit = size.sum() / (chars.sum() + .3 * (n - k))
    best = {(0, 0): (0.0, [])}              # words used, runs used: cost and grouping
    for j in range(k):
        for i in range(j, n):
            if (i, j) not in best:
                continue
            cost, cut = best[i, j]
            for m in range(i + 1, min(n, i + 5) + 1):
                off = abs(chars[i:m].sum() * unit - size[j]) / unit
                if off < 1 + .3 * chars[i:m].sum() and cost + off < best.get((m, j + 1), (1e9,))[0]:
                    best[m, j + 1] = cost + off, cut + [m]
    if (n, k) not in best:
        return text
    out, a = [], 0
    for b in best[n, k][1]:
        out.append("".join(words[a:b]))
        a = b
    return " ".join(out)


def _untangle(lines: list[Line], g: np.ndarray) -> None:
    """Two words side by side whose boxes overlap: cut where there is the least ink, or
    the last letter of one is read as the first of the other."""
    for a in lines:
        for b in lines:
            over = a.found[2] - b.found[0]
            if a is b or over < 3 or a.found[0] >= b.found[0] or a.found[2] >= b.found[2] \
                    or abs(a.cy - b.cy) > .3 * min(a.h, b.h) or over > 1.5 * a.h:
                continue
            strip = g[max(a.found[1], b.found[1]):min(a.found[3], b.found[3]), b.found[0]:a.found[2] + 1]
            if strip.size == 0:
                continue
            level = strip.std(0)
            cut = b.found[0] + int(np.flatnonzero(level <= level.min() + 2)[-1])
            a.found, a.box = (*a.found[:2], cut, a.found[3]), (*a.box[:2], cut, a.box[3])
            b.found, b.box = (cut, *b.found[1:]), (cut, *b.box[1:])


def _shift(b, dx: int, dy: int):
    return b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy


def load_image(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path} as an image")
    return img
