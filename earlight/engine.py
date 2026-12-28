"""Deciding what to say.

The engine is fed frames and key presses and returns things worth saying. It keeps two
clocks: a fast one that only looks at pixels, so the selected item is spoken almost at
once, and a slow one that reads text in the background.
"""
from __future__ import annotations

import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .focus import FocusFinder, candidates, groups
from .phrases import Phrases
from .screen import Line, alike, aligned, blocks, iou, is_prose, joined, norm, numbers, readable, rows, there_now

FOCUS, SCREEN, TEXT, VALUE, ANSWER = "focus", "screen", "text", "value", "answer"
NAV = {"up", "down", "left", "right", "tab"}


@dataclass
class Say:
    kind: str
    text: str
    t: float = 0.0
    line: Line | None = field(default=None, repr=False)


@dataclass
class Track:
    """One piece of text followed over time."""
    line: Line
    born: float
    seen: float
    passes: int = 1
    changed: float = 0.0
    spoken: str = ""
    changes: deque = field(default_factory=lambda: deque(maxlen=8))
    pending: float | None = None
    grew: float = -9.0                      # when more letters were last added at the end


class Threaded:
    """Runs one reading job at a time in the background."""

    def __init__(self):
        self.pool, self.job = ThreadPoolExecutor(1), None

    def busy(self, now: float) -> bool:
        return self.job is not None

    def submit(self, fn, now: float) -> None:
        self.job = self.pool.submit(fn)

    def poll(self, now: float):
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            return job.result()
        return None


class Simulated:
    """The same for a recording: a job that took 0.3 s arrives 0.3 s later on the
    recording's own clock, so a slow machine cannot hide behind a pause."""

    def __init__(self, cost: float | None = None):
        self.ready, self.cost = None, cost  # `cost` pretends that every reading takes this long

    def busy(self, now: float) -> bool:
        return self.ready is not None

    def submit(self, fn, now: float) -> None:
        start = time.perf_counter()
        out = fn()
        self.ready = (now + (self.cost or time.perf_counter() - start), out)

    def poll(self, now: float):
        if self.ready and self.ready[0] <= now:
            out, self.ready = self.ready[1], None
            return out
        return None


class Engine:
    def __init__(self, reader, worker=None, lang: str = "en", positions: bool = True, profile=None):
        self.reader = reader
        self.worker = worker or Threaded()
        self.say = Phrases(lang)
        self.positions = positions
        self.profile = profile
        self.finder = FocusFinder()
        if profile is not None and profile.habit is not None:
            self.finder.habit = np.array(profile.habit, np.float32)
        self.lines: list[Line] = []         # what is on the screen now
        self.tracks: list[Track] = []
        self.focus: Line | None = None
        self.focus_row = ""
        self.ring: deque = deque(maxlen=40)
        self.key: tuple[float, str] | None = None
        self.key_ref: np.ndarray | None = None
        self.last_small = self.read_small = None
        self.read_at = -9.0
        self.read_took = .3
        self.votes: dict = {}
        self.answered = False
        self.menu_open = False
        self.known_screen: list[str] = []
        self.idle = 0
        self.quiet_until = -9.0
        self.unseen = 0
        self.count = 0
        self.title_box = None
        self.peak = 0.0
        self.recent: dict[str, float] = {}
        self.shown_focus_at = -9.0
        self.last_frame: np.ndarray | None = None

    # -- input ---------------------------------------------------------------------

    def press(self, key: str, now: float) -> None:
        """Tell the engine that the player pressed something, by its plain name."""
        self.key = (now, key.lower())
        self.key_ref = self.ring[-1][1] if self.ring else None
        self.votes, self.answered, self.peak = {}, False, 0.0

    def tick(self, frame: np.ndarray, now: float) -> list[Say]:
        out: list[Say] = []
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
        self.last_frame = frame
        done = self.worker.poll(now)
        if done is not None:
            lines, read_frame, took = done
            self.read_took, self.read_at = took, now
            out += self._integrate(lines, read_frame, frame, now)
        out += self._fast(frame, now)
        out += self._due(now)
        self.ring.append((now, frame))
        if not self.worker.busy(now) and self._should_read(small, now):
            self.read_small = small
            known = list(self.lines)

            def job(frame=frame, known=known):
                start = time.perf_counter()
                return self.reader.read(frame, known), frame, time.perf_counter() - start

            self.worker.submit(job, now)
        self.last_small = small
        for s in out:
            s.t = now
        return out

    def _should_read(self, small, now) -> bool:
        if self.read_small is None:
            return True
        if any(q.unread for q in self.lines):
            return True
        # Right after a key a menu may still be sliding in. Reading it halfway is wasted.
        if self.key is not None and .02 < now - self.key[0] < .5 and self.last_small is not None:
            step = float(np.abs(small - self.last_small).mean())
            self.peak = max(self.peak, step)
            if self.peak > 3 and step > .4 * self.peak:
                return False
        hurry = self.key is not None and now - self.key[0] < 1.5
        if now - self.read_at < (.03 if hurry else .5 * self.read_took):
            return False
        if any(t.passes < 2 for t in self.tracks) and now - self.read_at < 2:
            return True
        return bool((np.abs(small - self.read_small).max(2) > 10).sum() > 2)

    # -- the fast clock: pixels only -------------------------------------------------

    def _fast(self, frame, now) -> list[Say]:
        if len(self.lines) < 2 or len(self.ring) < 3:
            return []
        key, ref = None, None
        if self.key and self.key[1] in NAV and now - self.key[0] < .9:
            key, ref = self.key[1], self.key_ref
        if ref is None:
            ref = next((f for t, f in reversed(self.ring) if now - t > .3), None)
            if ref is None:
                return []
            if self.key is None or now - self.key[0] > 1:
                self.idle = (self.idle + 1) % 3
                if self.idle == 0:
                    self.finder.rest(self.lines, ref, frame)
        if key and self.answered:
            return []                       # one press moves the selection once
        guess = self.finder.moved(self.lines, ref, frame, key, self.focus)
        if guess is None or (self.focus is not None and self._is_focus(guess.line)):
            self.votes = {k: v * .6 for k, v in self.votes.items()}
            return []
        # Several frames have to agree. A plain change of looks needs two; something
        # fainter, or something no key press explains, has to go on for longer.
        k = guess.line.box
        worth = min(1.0, guess.score / 2) if guess.how == "look" else (1 if guess.score > .75 else .6)
        self.votes[k] = self.votes.get(k, 0) + worth
        rival = max((v for o, v in self.votes.items() if o != k), default=0)
        need = 1.4 if key else 5
        if self.votes[k] < need or self.votes[k] < 1.6 * rival:
            return []
        if guess.line.unread:
            return []                       # it is being read right now
        self.votes = {}
        self.answered = True
        self.finder.remember(guess)
        return self._focus_on(guess.line, now)

    def _is_focus(self, q: Line) -> bool:
        return iou(q.box, self.focus.box) > .4 and alike(q.text, self.focus.text) > .6

    def _focus_on(self, q: Line, now: float, position: bool = True) -> list[Say]:
        text = self.row_text(q)
        if not text.strip(" ,"):
            return []
        again = text == self.focus_row and now - self.shown_focus_at < 1.5 and \
            (self.key is None or self.key[0] < self.shown_focus_at)
        self.focus, self.focus_row = q, text
        self.shown_focus_at = now
        for t in self.tracks:               # it is being said now, so it is not news later
            if t.line.box == q.box or abs(t.line.cy - q.cy) < .5 * q.h and norm(t.line.text) in norm(text):
                t.spoken = t.line.text
        if position and self.positions:
            i, n = self.place(q)
            # The count is only worth hearing when it holds. A line that was missed for a
            # moment would turn "3 of 7" into "3 of 6".
            if n > 1 and n == self.count:
                text += ". " + self.say("place", i=i, n=n)
            self.count = n
        return [] if again else [Say(FOCUS, text, line=q)]     # not twice for one key press

    # -- the slow clock: text --------------------------------------------------------

    def _integrate(self, lines: list[Line], frame, current, now) -> list[Say]:
        if self.profile is not None:
            lines = [q for q in lines if not self.profile.fix(q)]
        old_lines, self.lines = self.lines, lines
        self._follow([q for q in lines if not q.unread], now)
        for t in self.tracks:
            # Reading took a while. A line that is still there after it is no flicker.
            if t.seen == now and t.passes == 1 and frame is not current and there_now(t.line, current, .8) \
                    and not _being_typed(t.line, frame, current):
                t.passes = 2
        steady = [t for t in self.tracks if t.passes >= 2 and t.seen == now]
        out: list[Say] = []
        if self.focus is not None:
            same = max(lines, key=lambda q: iou(q.box, self.focus.box), default=None)
            if same is not None and iou(same.box, self.focus.box) > .3 and alike(same.text, self.focus.text) > .7:
                self.focus = same
                out += self._row_changed(now)
        if self._new_screen(steady):
            return out + self._announce(steady, current, now)
        if not out:
            out += self._grown(old_lines, lines, now)
        if self.focus is not None and now - self.shown_focus_at > 1 and \
                not any(self._is_focus(q) for q in lines):
            # The list scrolled under a cursor that stayed put, or the item is gone.
            g = self.finder.standing(lines, aligned(lines, current))
            if g is not None and any(t.line is g.line for t in steady):
                out += self._focus_on(g.line, now)
        out += self._news(steady, now)
        return out

    def _follow(self, lines: list[Line], now: float) -> None:
        free = list(self.tracks)
        for q in lines:
            best, score = None, 0.0
            for t in free:
                near = iou(t.line.box, q.box)
                if near <= .05 and not (abs(t.line.cy - q.cy) < .5 * q.h and abs(t.line.box[0] - q.box[0]) < q.h):
                    continue
                s = near + alike(t.line.text, q.text)
                if s > score:
                    best, score = t, s
            if best is None or score < .5:
                self.tracks.append(Track(q, now, now))
                continue
            free.remove(best)
            t = best
            if norm(t.line.text) == norm(q.text):
                t.passes += 1
            elif numbers(t.line.text) != numbers(q.text) and _shape(t.line.text) == _shape(q.text):
                t.changes.append(now)
                t.pending = now
                t.changed = now
            elif alike(t.line.text, q.text) > .8 and abs(len(q.text) - len(t.line.text)) <= 1:
                # The OCR wavering between two readings. Keep the surer one.
                if q.conf < t.line.conf:
                    q.text = t.line.text
                t.passes += 1
            else:
                grew = len(q.text) > len(t.line.text) and norm(q.text).startswith(norm(t.line.text)[:-1])
                t.grew = now if grew else t.grew
                t.passes, t.changed = 1, now
                if not norm(q.text).startswith(norm(t.spoken)[:12] or "\0"):
                    t.spoken = ""
            t.line, t.seen = q, now
        self.tracks = [t for t in self.tracks if now - t.seen < 1.6]

    def _new_screen(self, steady: list[Track]) -> bool:
        """Did a different screen appear, or a menu on top of the old one?"""
        real = [t for t in steady if t.line.conf > .75 and readable(t.line.text)]
        if len(real) + sum(q.unread for q in self.lines) < 2 or not real:
            return False
        if not self.known_screen:
            return True
        new = [t for t in real if not t.spoken and not self._known(t.line.text)]
        self.unseen = len(new) + sum(q.unread for q in self.lines)
        here = [norm(q.text) for q in self.lines if not q.unread]
        kept = sum(any(k == h or alike(k, h) > .75 or len(_word(k)) > 2 and _word(k) == _word(h)
                       or len(k) > 8 and h.startswith(k[:-2]) for h in here)
                   for k in self.known_screen)
        gone = 1 - kept / len(self.known_screen)
        return gone > .6 or self.unseen >= 3 and self.unseen > .35 * len(self.lines) and (
            gone > .35 or self.unseen > .5 * len(self.lines))

    def _known(self, text: str) -> bool:
        n = norm(text)
        return any(n == k or alike(n, k) > .8 for k in self.known_screen)

    def _announce(self, steady: list[Track], frame, now) -> list[Say]:
        """A new screen: its title, what it says, and what is selected."""
        waiting = sum(q.unread for q in self.lines)
        tracks = [t for t in self.tracks if t.seen == now]
        # Wait for the picture to settle, or a fade-in is read as three screens.
        if sum(t.passes < 2 for t in tracks) > .4 * len(tracks):
            return []
        old = self.known_screen
        real = [t for t in steady if t.line.conf > .75 and (readable(t.line.text) or numbers(t.line.text))
                and not any(alike(t.line.text, k) > .8 for k in old if len(k) > 3)] or steady
        lines = [t.line for t in real]
        # The reading took a moment and the player may have moved on, so look at the
        # screen as it is now.
        frame = aligned(self.lines, frame)
        if sum(there_now(q, frame) for q in self.lines) < .5 * len(self.lines):
            return []
        guess = self.finder.standing(self.lines, frame)
        if waiting and (guess.line.unread if guess else len(lines) < 12):
            return []
        for t in steady:
            t.spoken = t.line.text
        self.known_screen = [norm(t.line.text) for t in steady if norm(t.line.text)]
        self.quiet_until = now + 2.5 if waiting else now    # the rest of it is not news
        parts: list[str] = []
        title = self._title(lines, guess.line if guess else None)
        self.title_box = title.box if title is not None else None
        if title is not None:
            parts.append(title.text)
        usual = float(np.median([q.h for q in self.lines]))
        for b in blocks(joined(lines)):
            if is_prose(b[0]) and b[0].h > .7 * usual:      # not the copyright notice
                parts.append(" ".join(q.text for q in b))
        self.focus, self.count = None, 0
        menu = self._main_group(lines)
        said = {norm(p) for p in parts}
        out = []
        if guess is None:
            items = [q.text for q in menu if norm(q.text) not in said and not is_prose(q)]
            if len(items) > 1:
                more = len(items) - 8
                tail = " " + self.say("more", n=more) if more > 0 else ""
                parts.append(self.say("items", n=len(items)) + ": " + ", ".join(items[:8]) + "." + tail)
            elif not parts:
                parts = [q.text for q in lines]
        text = ". ".join(p.rstrip(".") for p in parts) + "."
        if parts and now - self.recent.get(text, -99) > 3:
            out.append(Say(SCREEN, text))
            self.recent[text] = now
        if guess is not None:
            self.count = self.place(guess.line)[1]
            out += self._focus_on(guess.line, now)
        for p in parts:
            self.recent[norm(p)] = now
        return out

    def _title(self, lines, focus) -> Line | None:
        """The heading: something above the menu that is not one of its items."""
        if focus is not None:
            items = candidates(self.lines)
            menu = next(([items[i] for i in g] for g in groups(items) if any(items[i] is focus for i in g)), [])
        else:
            menu = self._main_group(lines)
        if len(menu) < 2:
            menu = []
        first = min((q.box[1] for q in menu), default=self.last_frame.shape[0] * .3)
        tops = [q for q in joined([q for q in lines if q.box[3] <= first + .3 * q.h and not any(q is m for m in menu)])
                if not is_prose(q) and readable(q.text) and q.conf > .8]
        if tops:
            return max(tops, key=lambda q: q.h)
        # A heading set in the same size as the items lines up with them, but is not selected.
        top = min(menu, key=lambda q: q.box[1], default=None)
        rest = sorted(q.box[1] for q in menu)
        if top is not None and top is not focus and len(rest) > 3:
            steps = [b - a for a, b in zip(rest, rest[1:]) if b - a > .5 * top.h]
            if len(steps) > 2 and steps[0] > 1.35 * float(np.median(steps[1:])) or top.h > 1.25 * float(
                    np.median([q.h for q in menu])):
                return top
        return None

    def _main_group(self, lines: list[Line]) -> list[Line]:
        items = candidates(lines)
        gs = groups(items)
        if not gs:
            return []
        g = max(gs, key=lambda g: sum(items[i].h for i in g))
        return [items[i] for i in g]

    def _row_changed(self, now) -> list[Say]:
        """The selected setting got a new value."""
        text = self.row_text(self.focus)
        old, new = self.focus_row.split(", "), text.split(", ")
        self.focus_row = text
        if text == ", ".join(old) or now - self.shown_focus_at < .05:
            return []
        diff = [c for c in new if not any(norm(c) == norm(o) for o in old)]
        diff = [c for c in diff if numbers(c) or max((alike(c, o) for o in old), default=0) < .8]
        if len(new) != len(old) or not diff or not self.key or now - self.key[0] > 2.5:
            return []
        for t in self.tracks:
            if t.line.text in diff:
                t.spoken, t.pending = t.line.text, None
        return [Say(FOCUS, ", ".join(diff), line=self.focus)]

    def _grown(self, old: list[Line], new: list[Line], now) -> list[Say]:
        """Some games only make the selected item bigger, or push it sideways."""
        if not self.key or self.answered or now - self.key[0] > 1.2 or now - self.shown_focus_at < .4 \
                or now - self.read_took < self.key[0]:      # that was read before the key
            return []
        pairs = []
        for q in candidates([q for q in new if not q.unread]):
            p = next((p for p in old if not p.unread and norm(p.text) == norm(q.text)
                      and abs(p.cy - q.cy) < 1.2 * q.h), None)
            if p is not None:
                pairs.append((p, q))
        if len(pairs) < 3:
            return []
        up = max(pairs, key=lambda pq: pq[1].w / pq[0].w)
        down = min(pairs, key=lambda pq: pq[1].w / pq[0].w)
        if up[1].w > 1.07 * up[0].w and down[1].w < .95 * down[0].w \
                and not (self.focus and self._is_focus(up[1])):
            self.answered = True            # one press moves the selection once
            return self._focus_on(up[1], now)
        return []

    def _news(self, steady: list[Track], now) -> list[Say]:
        """Text that turned up while playing: dialogue, hints, messages."""
        fresh = []
        if now < self.quiet_until:
            for t in steady:
                if not t.spoken and not is_prose(t.line):
                    t.spoken = t.line.text
                    self.known_screen.append(norm(t.line.text))
        for t in steady:
            q = t.line
            if now - t.grew < .25:
                continue                    # still being typed out
            if t.spoken or t.pending or q.conf < .8 or not readable(q.text) or len(norm(q.text)) < 3:
                if t.spoken and is_prose(q) and norm(q.text) != norm(t.spoken) \
                        and norm(q.text).startswith(norm(t.spoken)):
                    rest = _after(q.text, t.spoken)   # a line that kept being typed out
                    t.spoken = q.text
                    if readable(rest):
                        fresh.append(Line(rest, q.conf, q.box))
                continue
            t.spoken = q.text
            if now - self.recent.get(norm(q.text), -99) > 4:
                fresh.append(q)
            self.recent[norm(q.text)] = now
        if not fresh:
            return []
        if self.focus is not None:          # the item already spoken, read a little differently
            fresh = [q for q in fresh if iou(q.box, self.focus.box) < .3]
        self.known_screen += [norm(q.text) for q in fresh]
        self.known_screen = self.known_screen[-40:]
        texts = [" ".join(q.text for q in b) for b in blocks(joined(fresh))]
        short = [x for x in texts if len(x) < 34]
        if len(short) > 6:
            texts = [x for x in texts if len(x) >= 34] + short[:6] + [self.say("more", n=len(short) - 6)]
        return [Say(TEXT, ". ".join(x.rstrip(".") for x in texts) + ".")] if texts else []

    def _due(self, now) -> list[Say]:
        """Numbers that changed and then held still: health, ammo, money."""
        out = []
        for t in self.tracks:
            if t.pending is None or now - t.pending < .45:
                continue
            t.pending = None
            if (_CLOCK.search(t.line.text) and
                    norm(_CLOCK.sub("", t.line.text)) == norm(_CLOCK.sub("", t.spoken or t.line.text))):
                continue                    # ask for the values to hear it
            busy = len(t.changes) >= 5 and t.changes[-1] - t.changes[0] < 9
            if busy or t.line.conf < .85 or not numbers(t.line.text) or norm(t.line.text) == norm(t.spoken):
                continue                    # a clock or a score that never stops
            t.spoken = t.line.text
            out.append(Say(VALUE, self.labelled(t.line), line=t.line))
        return out

    # -- answers to questions ----------------------------------------------------------

    def labelled(self, q: Line) -> str:
        """A bare number means nothing. Use the word printed next to it."""
        if sum(c.isalpha() for c in q.text) >= 2:
            return q.text
        if self.profile is not None and (name := self.profile.label(q, self.last_frame.shape)):
            return f"{name} {q.text}"
        best, far = None, 1e9
        for p in self.lines:
            if p is q or sum(c.isalpha() for c in p.text) < 2 or is_prose(p):
                continue
            dx = max(p.box[0] - q.box[2], q.box[0] - p.box[2], 0)
            dy = max(p.box[1] - q.box[3], q.box[1] - p.box[3], 0)
            if dy < 1.2 * q.h and dx < 3 * q.h and dx + dy < far and (dx < q.h or dy < .3 * q.h):
                best, far = p, dx + dy
        return f"{best.text} {q.text}" if best is not None else q.text

    def place(self, q: Line) -> tuple[int, int]:
        """Third of seven, counting rows, or counting along when it is a single row."""
        t = self.title_box                  # the heading may have been found in several pieces
        items = [p for p in candidates(self.lines) if p is q or t is None
                 or not (t[0] <= p.cx <= t[2] and t[1] <= p.cy <= t[3])]
        for g in groups(items):
            if any(items[i] is q for i in g):
                rs = rows([items[i] for i in g])
                if len(rs) == 1:
                    rs = [[p] for p in rs[0]]
                return next(k for k, r in enumerate(rs, 1) if any(p is q for p in r)), len(rs)
        return 1, 1

    def row_text(self, q: Line) -> str:
        """The item, plus its value when the screen is laid out as name and value."""
        table = [r for r in rows([p for p in self.lines if p.conf > .6 and not is_prose(p)]) if len(r) > 1]
        mine = next((r for r in table if any(p is q for p in r)), None)
        if mine is None:
            return q.text

        def lined_up(p: Line) -> bool:
            others = [o for r in table if r is not mine for o in r]
            return sum(min(abs(o.box[0] - p.box[0]), abs(o.box[2] - p.box[2]), abs(o.cx - p.cx)) < .6 * p.h
                       for o in others) >= 2

        k = next(i for i, p in enumerate(mine) if p is q)
        cells = [q]
        if lined_up(q) and len(table) >= 3:
            for step in (-1, 1):
                i = k + step
                while 0 <= i < len(mine) and lined_up(mine[i]) and \
                        abs(mine[i].cx - mine[i - step].cx) - (mine[i].w + mine[i - step].w) / 2 < 16 * q.h:
                    cells.append(mine[i])
                    i += step
        cells = [p for p in cells if p is q or len(norm(p.text)) > 1 or numbers(p.text)]     # not a tick mark
        cells.sort(key=lambda p: p.box[0])
        return ", ".join(p.text for p in cells[:4])

    def read_all(self) -> str:
        """Everything on the screen, paragraph by paragraph."""
        out = []
        for b in blocks(joined([q for q in self.lines if q.conf > .7 and not q.unread])):
            out.append(" ".join(q.text for q in b))
        return ". ".join(x.rstrip(".") for x in out) + "." if out else self.say("nothing")

    def values(self) -> str:
        """Every number on the screen with its label."""
        out = [self.labelled(q) for q in self.lines if numbers(q.text) and not is_prose(q)]
        return ", ".join(dict.fromkeys(out)) or self.say("no_values")

    def items(self) -> list[Line]:
        """What could be clicked, in reading order, for games that only take a mouse."""
        return [q for r in rows([q for q in self.lines if not is_prose(q) and readable(q.text)]) for q in r]


def _being_typed(q: Line, before: np.ndarray, now: np.ndarray) -> bool:
    """Did more letters turn up right after the line since it was read?"""
    x0, x1 = q.box[2], min(now.shape[1], q.box[2] + 3 * q.h)
    a, b = before[q.box[1]:q.box[3], x0:x1], now[q.box[1]:q.box[3], x0:x1]
    return b.size > 0 and float(b.std()) > 1.4 * float(a.std()) + 6


def _after(text: str, start: str) -> str:
    """What `text` says after `start`, whatever the spaces in either."""
    n = len(norm(start))
    for i in range(len(text) + 1):
        if len(norm(text[:i])) >= n:
            return text[i:].strip(" .,;:!?")
    return ""


_CLOCK = re.compile(r"\d{1,2}[:.']\d\d([:.\"]\d\d)?")


def _word(n: str) -> str:
    return "".join(c for c in n if not c.isdigit())


def _shape(text: str) -> str:
    for n in numbers(text):
        text = text.replace(n, "#", 1)
    return norm(text)
