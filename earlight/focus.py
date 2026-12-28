"""Finding which menu item is selected, in a game nobody has described to us.

There is no list of highlight colours here and no training. Selecting something always
does one of two things to the picture: an item starts to look unlike its neighbours
while another stops doing so, or a marker (an arrow, a hand, a skull) leaves one item
and turns up beside another. Both are visible by comparing the moment before a key was
pressed with now, and neither needs the text to be read again, so this takes a few
milliseconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .screen import Line, aligned, grow, is_prose, look, readable, there_now

STEP = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass
class Guess:
    line: Line
    score: float
    how: str        # "look", "marker", "habit" or "odd one out"
    old: Line | None = None
    pointer: tuple | None = field(default=None, repr=False)
    style: np.ndarray | None = field(default=None, repr=False)


def candidates(lines: list[Line]) -> list[Line]:
    return [q for q in lines if q.unread and q.w < 14 * q.h
            or q.conf > .6 and not is_prose(q) and (readable(q.text) or len(q.text) > 1)]


def groups(lines: list[Line]) -> list[list[int]]:
    """Items that could be alternatives of one another: a similar size and a shared
    column or a shared row. Everything is transitive, like a grid."""
    n = len(lines)
    lead = list(range(n))

    def root(i):
        while lead[i] != i:
            i = lead[i]
        return i

    for i in range(n):
        for j in range(i):
            a, b = lines[i], lines[j]
            h = min(a.h, b.h)
            tall = [q.found[3] - q.found[1] if q.found else q.h for q in (a, b)]
            # A line without tall letters has a lower box, so the box it was found in counts too.
            size = max(a.h, b.h) / h
            if size > 1.6 and (size > 1.9 or max(tall) > 1.45 * min(tall)):
                continue
            column = (min(abs(a.cx - b.cx), abs(a.box[0] - b.box[0]), abs(a.box[2] - b.box[2])) < h
                      and abs(a.cy - b.cy) < 4.5 * h)
            row = abs(a.cy - b.cy) < .5 * h and max(a.box[0], b.box[0]) - min(a.box[2], b.box[2]) < 30 * h
            if column or row:
                lead[root(i)] = root(j)
    out: dict[int, list[int]] = {}
    for i in range(n):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def oddness(looks: np.ndarray, grps: list[list[int]]) -> np.ndarray:
    """How far each item looks from what is typical in its group."""
    odd = np.zeros(len(looks), np.float32)
    for g in grps:
        if len(g) > 1:
            mid = np.median(looks[g], 0)
            d = looks[g] - mid
            odd[g] = np.maximum(np.linalg.norm(d[:, :3], axis=1), np.linalg.norm(d[:, 3:], axis=1))
    return odd


class FocusFinder:
    def __init__(self):
        self.habit: np.ndarray | None = None    # how a selected item differs from the rest, learned
        self.pointer: tuple[int, np.ndarray] | None = None   # which side, and what it looks like

    def looks(self, lines: list[Line], frame: np.ndarray) -> np.ndarray:
        return np.array([look(q, frame) for q in lines]).reshape(-1, 6)

    def rest(self, lines: list[Line], before: np.ndarray, now: np.ndarray) -> None:
        """Nobody pressed anything, so whatever changes now does so by itself: a ticker,
        a counter, scenery behind see-through letters. Remember by how much."""
        if lines:
            d = np.linalg.norm(self.looks(lines, now) - self.looks(lines, before), axis=1)
            for q, v in zip(lines, d):
                q.restless = .8 * q.restless + .2 * float(v)

    def moved(self, lines: list[Line], before: np.ndarray, now: np.ndarray,
              key: str | None, current: Line | None) -> Guess | None:
        """Where the selection went between two frames, or None if it did not move."""
        items = candidates(lines)
        if len(items) < 2:
            return None
        before, now = aligned(items, before), aligned(items, now)
        there = [there_now(q, now) for q in items]
        # Highlighting can redraw a line beyond recognition, so a few that no longer match
        # are fine. When most do not, this is another screen and has to be read first.
        if sum(there) < .55 * len(there):
            return None
        grps = groups(items)
        a, b = self.looks(items, before), self.looks(items, now)
        odd0, odd1 = oddness(a, grps), oddness(b, grps)
        gain = odd1 - odd0
        # When the whole picture shifts (a fade, a moving world) every item changes. Only
        # what stands out from that counts.
        noise = float(np.median(np.abs(gain))) * 2
        # With two items in a group the middle is halfway between them, so neither is
        # odd. How much they changed still says that something happened.
        change = np.linalg.norm(b - a, axis=1)
        for grp in grps:
            if len(grp) == 2 and min(change[grp]) > 8 + 2 * max(items[i].restless for i in grp):
                i, j = grp
                pick = self._between(items, i, j, b, key, current, before, now)
                if pick is not None:
                    gain[pick], gain[i + j - pick] = change[pick], -change[i + j - pick]
        gain /= 1 + np.array([q.restless for q in items], np.float32) / 15
        lit = [i for i, q in enumerate(items) if change[i] > 9 + 2 * q.restless]
        if len(lit) > 2:                    # a help line that follows the selection is no item
            lit = [i for i in lit if there[i]]
        was = [i for i in lit if current is not None and _near(items[i], current)]
        redrawn = len(lit) == 2 and not there[lit[0]] and not there[lit[1]] and any(     # in another size
            lit[0] in g and lit[1] in g for g in grps)
        if key and len(lit) == 2 and (len(was) == 1 or redrawn or gain.max() < 9):
            # Exactly two things on the whole screen changed. They need not be in one list.
            i, j = lit
            pick = self._between(items, i, j, b, key, current, before, now)
            if redrawn and key in STEP:
                pick = j if _towards(items[i], items[j], key) else i
            if was:
                pick = i + j - was[0]
            if pick is not None:
                gain[:] = 0
                gain[pick], gain[i + j - pick] = change[pick], -change[i + j - pick]
        gain[[i for i, q in enumerate(items) if not q.unread and not any(c.isalpha() for c in q.text)]] *= .4
        if key in STEP and current is not None:
            for i, q in enumerate(items):
                if not _towards(current, q, key):
                    gain[i] *= .75      # possible, menus wrap around, but less likely
        if self.habit is not None:
            size = float(np.linalg.norm(self.habit)) + 1e-6
            for grp in grps:                # how much it looks selected now, whatever it did
                if len(grp) > 2:
                    like = (b[grp] - np.median(b[grp], 0)) @ self.habit / size
                    gain[grp] += np.where(gain[grp] > 5, .3 * like, 0)
        home = [] if was and len(lit) == 2 else self._home(items, grps, current)
        if home and key in STEP:            # the arrows rarely leave the menu they are in
            gain[[i for i in range(len(items)) if i not in home]] *= .35
        order = np.argsort(-gain)
        n = int(order[0])
        need = max(9.0 if key else 20.0, noise)
        lost = -float(gain.min())
        rival = float(gain[order[1]]) if len(order) > 1 else 0
        if gain[n] > need and gain[n] > 1.5 * rival and (lost > .3 * gain[n] or current is None or key):
            guess = Guess(items[n], float(gain[n] / need), "look", items[int(np.argmin(gain))])
            if lost > .4 * gain[n] and len(next(x for x in grps if n in x)) > 2:
                guess.style = b[n] - np.median(b[next(x for x in grps if n in x)], 0)
            return guess
        if gain.max() > 3 * need:
            return None                     # something is happening, and it is not a pointer
        return self._marker(items, before, now, key, current, [home] if home else grps)

    @staticmethod
    def _home(items, grps, current) -> list[int]:
        """The group the selection is in now."""
        if current is None:
            return []
        return next((g for g in grps if len(g) > 2 and any(_near(items[i], current) for i in g)), [])

    def standing(self, lines: list[Line], frame: np.ndarray) -> Guess | None:
        """Which item is selected on a screen that just appeared, if it is plain to see."""
        items = candidates(lines)
        if len(items) < 2:
            return None
        looks = self.looks(items, frame)
        grps = [g for g in groups(items) if len(g) > 1]
        best = None
        if self.pointer is not None:
            side, picture = self.pointer
            size = _sizes(items, grps)
            for g in grps:
                bonus = .15 if len(g) > 2 else 0    # a menu rather than a heading
                m = [(_match(picture, p, 0) + bonus, i) for i in g
                     if (p := _beside(items[i], side, frame, size[i])) is not None]
                m.sort(key=lambda x: -x[0])
                if m and m[0][0] > .6 and (len(m) < 2 or m[0][0] > m[1][0] + .15) and \
                        (best is None or m[0][0] > best.score):
                    best = Guess(items[m[0][1]], m[0][0], "habit")
            if best:
                return best
        if self.habit is not None:
            size = float(np.linalg.norm(self.habit))
            for g in grps:
                d = (looks[g] - np.median(looks[g], 0)) @ self.habit / size ** 2
                k = np.argsort(-d)
                if d[k[0]] > .55 and d[k[0]] > 1.8 * max(0, d[k[1]]):
                    if best is None or d[k[0]] > best.score:
                        best = Guess(items[g[k[0]]], float(d[k[0]]), "habit")
            if best:
                return best
        for g in grps:
            if len(g) < 3:
                continue
            odd = oddness(looks, [g])[g]
            k = np.argsort(-odd)
            if odd[k[0]] > 24 and odd[k[0]] > 2.4 * odd[k[1]] and (best is None or odd[k[0]] > best.score):
                best = Guess(items[g[k[0]]], float(odd[k[0]]), "odd one out")
        return best

    # -- inside --------------------------------------------------------------------

    def _between(self, items, i, j, looks, key, current, before, now) -> int | None:
        if self.habit is not None:
            d = (looks[i] - looks[j]) @ self.habit
            if abs(d) > .5 * float(self.habit @ self.habit):
                return i if d > 0 else j
        if current is items[i] or current is items[j]:
            return j if current is items[i] else i
        rise = [_stands_out(q, now) - _stands_out(q, before) for q in (items[i], items[j])]
        if abs(rise[0] - rise[1]) > 5:      # the one that now differs more from the page
            return i if rise[0] > rise[1] else j
        if key in STEP:
            return j if _towards(items[i], items[j], key) else i
        return None

    def _marker(self, items, before, now, key, current, grps) -> Guess | None:
        """A pointer that left one item and arrived at another: what stood beside the old
        item before the key looks like what stands beside the new one after it. Once the
        pointer has been seen it is simply looked for."""
        if key is None:
            return None
        best: Guess | None = None
        size = _sizes(items, grps)
        for side in (-1, 1):
            idx = [k for k, q in enumerate(items) if _beside(q, side, now, size[k]) is not None]
            old = {k: _beside(items[k], side, before, size[k]) for k in idx}
            new = {k: _beside(items[k], side, now, size[k]) for k in idx}
            stay = {k: _match(old[k], new[k]) for k in idx}
            for g in grps:
                g = [k for k in g if k in new]
                # Scenery that moves beside every item makes chance matches likely.
                least = .25 + .3 * sum(stay[k] < .8 for k in g) / max(1, len(g)) if len(g) > 3 else .3
                for i in g:
                    if stay[i] > .8:
                        continue
                    for j in g:
                        if i == j or stay[j] > .8:
                            continue
                        a, b = items[i], items[j]
                        if abs(a.cy - b.cy) > a.h and abs(a.box[0] - b.box[0]) > 2 * a.h:
                            continue
                        s = _match(old[i], new[j], 0) - max(stay[i], stay[j], 0)
                        if self.pointer is not None:
                            if side != self.pointer[0]:
                                continue
                            s = .4 * s + .6 * _match(self.pointer[1], new[j], 0)
                        if key in STEP and _towards(a, b, key):
                            s += .08
                        if current is not None and _near(current, a):
                            s += .15
                        if s > least and (best is None or s > best.score):
                            best = Guess(b, s, "marker", a, (side, new[j]))
        return best

    def remember(self, guess: Guess) -> None:
        """This guess was good enough to be spoken, so learn from it."""
        if guess.pointer is not None and guess.score > .5:
            self.pointer = guess.pointer
        elif guess.style is not None and guess.score > 1.5:
            self.habit = guess.style if self.habit is None else .6 * self.habit + .4 * guess.style


def _sizes(items: list[Line], grps: list[list[int]]) -> list[float]:
    """How big a pointer beside each item could be. Small letters in widely spaced rows
    leave room for a big one."""
    size = [float(q.h) for q in items]
    for g in grps:
        ys = sorted(items[i].cy for i in g)
        steps = [b - a for a, b in zip(ys, ys[1:]) if b - a > .5 * items[g[0]].h]
        if steps:
            pitch = float(np.median(steps))
            for i in g:
                size[i] = max(size[i], min(.85 * pitch, 2.4 * items[i].h))
    return size


def _beside(q: Line, side: int, frame: np.ndarray, h: float) -> np.ndarray | None:
    x0, x1 = ((q.box[0] - 2.6 * h, q.box[0] - .1 * q.h) if side < 0
              else (q.box[2] + .1 * q.h, q.box[2] + 2.6 * h))
    y0, y1 = q.cy - .85 * h, q.cy + .85 * h
    if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
        return None
    return cv2.resize(frame[int(y0):int(y1), int(x0):int(x1)], (40, 26), interpolation=cv2.INTER_AREA)


def _stands_out(q: Line, frame: np.ndarray) -> float:
    """How different the surroundings of an item are from the page a bit further out."""
    a = grow(q.box, .5 * q.h, .5 * q.h, frame.shape)
    b = grow(q.box, 1.8 * q.h, 1.8 * q.h, frame.shape)
    outer = cv2.cvtColor(frame[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = np.zeros(outer.shape[:2], bool)
    inside[a[1] - b[1]:a[3] - b[1], a[0] - b[0]:a[2] - b[0]] = True
    if inside.all():
        return 0.0
    return float(np.linalg.norm(outer[inside].mean(0) - outer[~inside].mean(0)))


def _near(a: Line, b: Line) -> bool:
    return abs(a.cy - b.cy) < .5 * a.h and abs(a.cx - b.cx) < max(a.w, b.w) / 2


def _towards(a: Line, b: Line, key: str) -> bool:
    dx, dy = STEP[key]
    return (b.cy - a.cy) * dy > .5 * a.h if dy else (b.cx - a.cx) * dx > .5 * a.h


def _match(a: np.ndarray, b: np.ndarray, blank: float = .9) -> float:
    """Correlation of two small colour pictures, allowing a slight shift. Flat
    pictures count as `blank`: empty space that stays empty has not changed, but empty
    space "moving" to empty space is not a marker."""
    if a.std() < 9 or b.std() < 9:
        return 0.0 if abs(float(a.mean()) - float(b.mean())) > 12 else blank
    return float(cv2.matchTemplate(b, a[3:-3, 4:-4], cv2.TM_CCOEFF_NORMED).max())
