"""What is on the screen: lines of text, where they are, and what they look like."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import cv2
import numpy as np

Box = tuple[int, int, int, int]


@dataclass
class Line:
    text: str
    conf: float
    box: Box
    raw: str = ""                          # what the OCR read, before any correction
    mask: np.ndarray | None = field(default=None, repr=False)   # which pixels are ink
    ring: np.ndarray | None = field(default=None, repr=False)   # which pixels are around it
    patch: np.ndarray | None = field(default=None, repr=False)  # grey pixels when it was read
    found: Box | None = None               # the box before it was tightened, to recognise it again
    restless: float = 0.0                  # how much it changes colour when nobody touches anything
    unread: bool = False                   # found, but there was no time yet to read it

    @property
    def h(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def w(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).lower()
    return "".join(c for c in text if c.isalnum())


def alike(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def grow(box: Box, dx: float, dy: float, shape) -> Box:
    return (max(0, int(box[0] - dx)), max(0, int(box[1] - dy)),
            min(shape[1], int(box[2] + dx)), min(shape[0], int(box[3] + dy)))


def grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def same_picture(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation between two grey patches. Colour-blind and polarity-blind, so a
    line that merely got highlighted still counts as the same line of text."""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    a, b = a.astype(np.float32), b.astype(np.float32)
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return abs(float((a * b).sum())) / d if d > 1 else 0.0


def ink(line: Line, frame: np.ndarray) -> None:
    """Work out which pixels of the line are letters and which are behind them."""
    x0, y0, x1, y1 = grow(line.box, line.h * .35, line.h * .15, frame.shape)
    if x1 - x0 < 2 or y1 - y0 < 2:
        line.patch, line.mask, line.ring = None, np.zeros((1, 1), bool), np.zeros((1, 1), bool)
        return
    line.patch = grey(frame[y0:y1, x0:x1])
    inner = np.zeros(line.patch.shape, bool)
    bx0, by0, bx1, by1 = line.box
    inner[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = True
    if not inner.any():
        line.mask = line.ring = inner
        return
    level, _ = cv2.threshold(line.patch[inner].reshape(1, -1), 0, 255, cv2.THRESH_OTSU)
    light = line.patch > level
    # Letters are the class that is rarer along the edge of the box.
    edge = np.concatenate([light[0], light[-1], light[:, 0], light[:, -1]])
    mask = light if edge.mean() < .5 else ~light
    mask &= inner
    fat = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line.mask, line.ring = mask, ~fat


def tighten(box: Box, g: np.ndarray) -> Box:
    """Shrink a box to the band of rows that holds the letters. The finder is generous,
    and in a tight menu a generous box also covers half of the neighbours."""
    x0, y0, x1, y1 = box
    p = g[y0:y1, x0:x1].astype(np.float32)
    if p.shape[0] < 14 or p.shape[1] < 8:
        return box
    busy = np.abs(np.diff(p, axis=1)).mean(1)
    busy = np.convolve(busy, np.ones(3) / 3, "same")
    on = busy > .35 * np.percentile(busy, 90)
    mid = len(on) // 2
    trim = int(.17 * len(on))               # about what the finder adds on each side
    usual = (x0, y0 + trim, x1, y1 - trim)
    if not on[mid]:
        return usual
    a = b = mid
    while a > 0 and on[a - 1]:
        a -= 1
    while b < len(on) - 1 and on[b + 1]:
        b += 1
    if b - a < .45 * len(on) or b - a > .9 * len(on):
        return usual
    return x0, max(y0, y0 + a - 1), x1, min(y1, y0 + b + 2)


def part(lines: list[Line]) -> None:
    """Where the boxes of two neighbours still overlap, split the difference."""
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            up, low = (a, b) if a.cy < b.cy else (b, a)
            over = up.box[3] - low.box[1]
            if over > 0 and low.cy - up.cy > .6 * max(a.h, b.h) and iou(a.box, b.box) > 0:
                cut = low.box[1] + over // 2
                up.box = (*up.box[:3], cut)
                low.box = (low.box[0], cut, *low.box[2:])
                up.mask = low.mask = None


def look(line: Line, frame: np.ndarray) -> np.ndarray:
    """Six numbers: the colour of the letters and the colour behind them, in Lab."""
    x0, y0, x1, y1 = grow(line.box, line.h * .35, line.h * .15, frame.shape)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros(6, np.float32)
    p = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    if line.mask is None or p.shape[:2] != line.mask.shape or line.mask.sum() < 8 or line.ring.sum() < 8:
        m = p.reshape(-1, 3).mean(0) if p.size else np.zeros(3)
        return np.concatenate([m, m]).astype(np.float32)
    return np.concatenate([p[line.mask].mean(0), p[line.ring].mean(0)]).astype(np.float32)


def there_now(q: Line, frame: np.ndarray, least: float = .45) -> bool:
    """Is this line still on the screen where it was?"""
    if q.patch is None:
        return True
    x0, y0, x1, y1 = grow(q.box, q.h * .35, q.h * .15, frame.shape)
    return same_picture(grey(frame[y0:y1, x0:x1]), q.patch) > least


def drift(q: Line, frame: np.ndarray, reach: int) -> tuple[float, int, int]:
    """How far a line has slid from where it was read, looking up to `reach` pixels away."""
    if q.patch is None:
        return 0.0, 0, 0
    x0, y0, x1, y1 = grow(q.box, q.h * .35, q.h * .15, frame.shape)
    a, b = max(0, y0 - reach), min(frame.shape[0], y1 + reach)
    c, d = max(0, x0 - reach), min(frame.shape[1], x1 + reach)
    area = grey(frame[a:b, c:d])
    if area.shape[0] < q.patch.shape[0] or area.shape[1] < q.patch.shape[1]:
        return 0.0, 0, 0
    score = np.abs(cv2.matchTemplate(area, q.patch, cv2.TM_CCOEFF_NORMED))
    y, x = np.unravel_index(int(score.argmax()), score.shape)
    return float(score[y, x]), int(x) + c - x0, int(y) + a - y0


def aligned(lines: list[Line], frame: np.ndarray) -> np.ndarray:
    """The frame, moved so that its lines are where they were read. Long menus scroll by
    a few pixels at every step, which would otherwise look like everything changed."""
    lines = [q for q in lines if q.patch is not None]
    if not lines or sum(there_now(q, frame) for q in lines) >= .6 * len(lines):
        return frame
    some = sorted(lines, key=lambda q: -q.w)[:14]
    found = [drift(q, frame, max(8, int(q.h * 1.3))) for q in some]
    good = [(dx, dy) for s, dx, dy in found if s > .7]
    if len(good) < max(2, .4 * len(some)):
        return frame
    dx, dy = np.median(good, 0).astype(int)
    if (dx, dy) == (0, 0) or sum(abs(a - dx) + abs(b - dy) <= 2 for a, b in good) < .6 * len(good):
        return frame
    return cv2.warpAffine(frame, np.float32([[1, 0, -dx], [0, 1, -dy]]), (frame.shape[1], frame.shape[0]),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


def rows(lines: list[Line]) -> list[list[Line]]:
    """Group lines that sit side by side at the same height, left to right."""
    out: list[list[Line]] = []
    for ln in sorted(lines, key=lambda q: (q.cy, q.box[0])):
        for r in reversed(out[-4:]):
            a = r[-1]
            if abs(a.cy - ln.cy) < .45 * min(a.h, ln.h) and max(a.h, ln.h) < 1.7 * min(a.h, ln.h):
                r.append(ln)
                break
        else:
            out.append([ln])
    for r in out:
        r.sort(key=lambda q: q.box[0])
    return out


def joined(lines: list[Line]) -> list[Line]:
    """Words of one sentence that were found as separate pieces, put back together."""
    out: list[Line] = []
    for r in rows(lines):
        for q in r:
            a = out[-1] if out and q is not r[0] else None
            if a is not None and -.5 * a.h < q.box[0] - a.box[2] < .8 * min(a.h, q.h):
                out[-1] = Line(f"{a.text} {q.text}", min(a.conf, q.conf),
                               (a.box[0], min(a.box[1], q.box[1]), q.box[2], max(a.box[3], q.box[3])))
            else:
                out.append(q)
    return out


def is_prose(line: Line) -> bool:
    return len(line.text) >= 38 or len(line.text.split()) >= 7


def readable(text: str) -> bool:
    letters = sum(c.isalnum() for c in text)
    return letters >= 2 and letters >= .6 * len(text.replace(" ", ""))


def blocks(lines: list[Line]) -> list[list[Line]]:
    """Join the lines of a paragraph. Menu items stay on their own."""
    out: list[list[Line]] = []
    for ln in sorted(lines, key=lambda q: (q.box[1], q.box[0])):
        for b in out:
            a = b[-1]
            gap = ln.box[1] - a.box[3]
            aligned = abs(a.box[0] - ln.box[0]) < 1.5 * a.h or abs(a.cx - ln.cx) < a.h
            if (is_prose(b[0]) and aligned and -.5 * a.h < gap < 1.1 * a.h
                    and max(a.h, ln.h) < 1.5 * min(a.h, ln.h)):
                b.append(ln)
                break
        else:
            out.append([ln])
    return out


_NUM = re.compile(r"[-+$€£]?\d[\d.,:/x×%]*")


def numbers(text: str) -> list[str]:
    return _NUM.findall(text)
