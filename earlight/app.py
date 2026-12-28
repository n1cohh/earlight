"""The program: watch the game in front, listen to the keys, speak."""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time

from . import __version__

FPS = 15


class App:
    """One loop on one thread. Keys arrive through a queue, and so do Claude's answers."""

    def __init__(self, reader, voice, screen, lang="en", only=None, positions=True, claude=None, mouse=None,
                 folder=None, modifier="right ctrl"):
        from .phrases import Phrases
        self.reader, self.voice, self.screen = reader, voice, screen
        self.lang, self.only, self.positions, self.folder = lang, only, positions, folder
        self.claude, self.mouse = claude, mouse
        self.shortcut = modifier.replace("ctrl", "control").replace("_", " ")
        self.phrase = Phrases(lang)
        self.events: queue.Queue = queue.Queue()
        self.engine = self.profile = self.frame = None
        self.game = ""
        self.origin = (0, 0)
        self.paused = self.closed = self.asking = False
        self.cursor, self.target = -1, None
        self.black = 0
        self.last = ""

    # -- what other threads may call ---------------------------------------------------

    def key(self, name: str) -> None:
        self.events.put(("key", name, time.monotonic()))

    def command(self, name: str) -> None:
        self.events.put(("command", name, time.monotonic()))

    # -- the loop ------------------------------------------------------------------------

    def run(self) -> None:
        self.voice.say(self.phrase("ready", key=self.shortcut))
        while not self.closed:
            start = time.monotonic()
            self.step(start)
            time.sleep(max(.002, 1 / FPS - (time.monotonic() - start)))
        self.leave()

    def step(self, now: float) -> None:
        window, frame = self.screen.grab()
        if self.only and self.only.lower() not in window.name.lower():
            window = None                   # another program is in front: keep quiet about it
        elif window.name != self.game:
            self.enter(window.name)
        if window is not None:
            self.frame, self.origin = frame, window.box[:2]
        while True:
            try:
                kind, what, at = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "command":
                self.do(what)
            elif kind == "answer":
                self.asking = False
                what()
            elif window is not None and self.engine:
                self.engine.press(what, at)
        if window is None or self.paused or self.engine is None or frame.shape[0] < 60:
            return
        if self.is_black(frame):
            return
        for s in self.engine.tick(frame, now):
            self.speak(s)

    def speak(self, s) -> None:
        if s.kind in ("focus", "screen"):
            self.cursor = -1
            # "Options. New Game, 1 of 5": the item follows its own screen, not cuts it.
            self.voice.say(s.text, interrupt=s.kind == "screen" or self.last != "screen")
        else:
            tag = "value " + "".join(c for c in s.text if not c.isdigit()) if s.kind == "value" else None
            self.voice.say(s.text, tag=tag)
        self.last = s.kind

    def is_black(self, frame) -> bool:
        """Games in exclusive full screen may hide their picture from other programs."""
        self.black = self.black + 1 if frame[::16, ::16].max() < 4 else 0
        if self.black == 4 * FPS:
            self.voice.say(self.phrase("black"))
        return self.black > 0

    # -- games come and go -----------------------------------------------------------------

    def enter(self, name: str) -> None:
        from .engine import Engine
        from .profile import Profile
        self.leave()
        self.game, self.cursor, self.black = name, -1, 0
        self.profile = Profile(name, self.folder)
        self.engine = Engine(self.reader, lang=self.lang, positions=self.positions, profile=self.profile)
        hello = self.phrase("watching", name=name)
        self.voice.say(hello + (" " + self.phrase("learned") if self.profile.known else ""))

    def leave(self) -> None:
        if self.profile is not None and self.engine is not None:
            try:
                self.profile.save(self.engine.finder.habit)
            except OSError as e:
                print(f"Could not save what was learned: {e}", file=sys.stderr)

    # -- shortcuts ---------------------------------------------------------------------------

    def do(self, name: str) -> None:
        if name == "hush":
            return self.voice.stop()
        if name == "quit":
            self.voice.say(self.phrase("bye"), interrupt=True)
            self.closed = True
            return None
        if name == "help":
            return self.voice.say(self.phrase("help", key=self.shortcut), interrupt=True)
        if name == "pause":
            self.paused = not self.paused
            return self.voice.say(self.phrase("paused" if self.paused else "resumed"), interrupt=True)
        if self.engine is None:
            return self.voice.say(self.phrase("nothing"), interrupt=True)
        e = self.engine
        if name == "read":
            self.voice.say(e.read_all(), interrupt=True)
        elif name == "values":
            self.voice.say(e.values(), interrupt=True)
        elif name == "repeat":
            self.voice.say(e.row_text(e.focus) if e.focus else self.phrase("no_focus"), interrupt=True)
        elif name in ("next", "previous"):
            self.move(1 if name == "next" else -1)
        elif name == "click":
            self.click()
        elif name == "forget":
            self.profile.forget()
            e.finder.habit = e.finder.pointer = None
            self.voice.say(self.phrase("forgot"), interrupt=True)
        elif name in ("describe", "study"):
            self.ask(name)
        return None

    def move(self, step: int) -> None:
        """Earlight's own cursor, for menus that only answer to a mouse."""
        items = self.engine.items()
        if not items:
            return self.voice.say(self.phrase("nothing"), interrupt=True)
        if self.cursor < 0 and step < 0:
            self.cursor = 0
        self.cursor = (self.cursor + step) % len(items)
        q = items[self.cursor]
        self.target = q
        if self.mouse:                      # many games show what an item does when the mouse is on it
            self.mouse.point(int(self.origin[0] + q.cx), int(self.origin[1] + q.cy))
        return self.voice.say(q.text + ". " + self.phrase("place", i=self.cursor + 1, n=len(items)), interrupt=True)

    def click(self) -> None:
        q = self.target if self.cursor >= 0 else self.engine.focus
        if q is None:
            return self.voice.say(self.phrase("no_focus"), interrupt=True)
        if not self.mouse:
            return self.voice.say(self.phrase("no_mouse"), interrupt=True)
        self.mouse.click(int(self.origin[0] + q.cx), int(self.origin[1] + q.cy))
        self.engine.press("enter", time.monotonic())
        return self.voice.say(self.phrase("clicked", text=q.text), interrupt=True)

    def ask(self, what: str) -> None:
        if self.asking or self.frame is None:
            return
        from .ask import Claude, Unavailable
        from .screen import is_prose, numbers
        self.claude = self.claude or Claude()
        self.asking, frame, engine, profile = True, self.frame, self.engine, self.profile
        bare = [q for q in engine.lines if numbers(q.text) and not is_prose(q)]
        text = engine.read_all()
        self.voice.say(self.phrase("thinking"), interrupt=True)

        def work():
            try:
                if what == "describe":
                    said = self.claude.describe(frame, text, self.lang)
                    done = lambda: self.voice.say(said)                             # noqa: E731
                else:
                    names = self.claude.study(frame, bare)

                    def done():
                        n = profile.add(names)
                        profile.save()
                        self.voice.say(self.phrase("studied", n=n) if n else self.phrase("studied_none"))
            except Unavailable as e:
                why = str(e)
                known = why in ("no_claude", "refused")
                done = lambda: self.voice.say(                                      # noqa: E731
                    self.phrase(why) if known else self.phrase("claude_failed", why=why))
            except Exception as e:
                why = type(e).__name__
                done = lambda: self.voice.say(self.phrase("claude_failed", why=why))    # noqa: E731
            self.events.put(("answer", done, 0))

        threading.Thread(target=work, daemon=True).start()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="earlight", description="Narrates games for blind players. Start it, then "
                                "switch to the game. Right Control and H says the shortcuts.")
    p.add_argument("--game", help="only narrate the program whose name contains this, such as supertux")
    p.add_argument("--rate", type=int, default=0, help="speed of the built-in voice, -10 to 10. A screen reader "
                   "keeps its own speed")
    p.add_argument("--voice", choices=["auto", "console"], default="auto", help="console prints instead of speaking")
    p.add_argument("--print", action="store_true", help="also print everything that is said")
    p.add_argument("--no-positions", action="store_true", help='leave out "3 of 7"')
    p.add_argument("--lang", default="en", help="language of Earlight's own words (a file in earlight/lang)")
    p.add_argument("--key", default="right ctrl", choices=["right ctrl", "right alt", "right shift", "scroll_lock",
                   "caps_lock", "insert", "pause"], help="the key to hold for Earlight's shortcuts")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)

    from .runtime import Missing, prepare
    from .speech import Voice, backend
    voice = Voice(lambda: backend(a.voice, a.rate),
                  (lambda text: print(text, flush=True)) if a.print and a.voice != "console" else None)
    try:
        prepare()
        from .ocr import Reader
        reader = Reader()
    except Missing as e:
        print(e, file=sys.stderr)
        voice.say(str(e))
        voice.close(20)
        return 1
    from . import keys
    from .capture import Screen
    screen = Screen()
    app = App(reader, voice, screen, a.lang, a.game, not a.no_positions, mouse=keys, modifier=a.key)
    try:
        keys.Keyboard(app.key, app.command, a.key)
        keys.Gamepad(app.key)
        app.run()
    except KeyboardInterrupt:
        app.leave()
    voice.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
