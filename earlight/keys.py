"""What the player presses: keyboard, gamepad, and Earlight's own shortcuts."""
from __future__ import annotations

import struct
import sys
import threading
import time
from pathlib import Path

# In a menu these do what the arrows do.
SAME = {"w": "up", "a": "left", "s": "down", "d": "right", "return": "enter", "escape": "esc"}
COMMANDS = {"r": "read", "f": "repeat", "v": "values", "d": "describe", "n": "study", "x": "forget",
            "p": "pause", "q": "quit", "h": "help", "enter": "click",
            "down": "next", "right": "next", "up": "previous", "left": "previous"}


class Keyboard:
    """Listens without taking anything away from the game, except on Windows while the
    shortcut key is held: then the game does not get to see the letters."""

    def __init__(self, on_key, on_command, modifier: str = "right ctrl"):
        from pynput import keyboard
        self.on_key, self.on_command, self.modifier = on_key, on_command, modifier
        self.down: set[str] = set()
        extra = {"win32_event_filter": self._windows} if sys.platform == "win32" else {}
        self.listener = keyboard.Listener(on_press=self._press, on_release=self._release, **extra)
        self.listener.daemon = True
        self.listener.start()

    def _windows(self, message, data) -> None:
        """Called by Windows before anybody else hears of the key."""
        code = data.vkCode
        if code == 0x11:                    # "a" Control: the flag says which side
            name = "right ctrl" if data.flags & 1 else "ctrl"
        else:
            name = _CODES.get(code) or (chr(code).lower() if 48 <= code <= 90 else "")
        if name != self.modifier and (self.modifier not in self.down or not name):
            return
        if message in (0x100, 0x104):       # going down, also with Alt
            self.pressed(name)
        elif name == self.modifier:
            self.down.clear()
        else:
            self.down.discard(name)
        self.listener.suppress_event()

    @staticmethod
    def _name(key) -> str:
        char = getattr(key, "char", None)
        if char and char.isprintable():
            return char.lower()
        code = getattr(key, "vk", None)     # with Control held, letters arrive as codes
        if code and (65 <= code <= 90 or 97 <= code <= 122):
            return chr(code).lower()
        if char and 1 <= ord(char) <= 26:
            return chr(ord(char) + 96)
        name = getattr(key, "name", None) or ""
        side = {"_r": "right ", "_l": ""}.get(name[-2:])
        if side is not None and name[:-2] in ("ctrl", "alt", "shift"):
            return side + name[:-2]
        return {"return": "enter", "escape": "esc"}.get(name, name)

    def _press(self, key) -> None:
        self.pressed(self._name(key))

    def _release(self, key) -> None:
        name = self._name(key)
        self.down.discard(name)
        if name == self.modifier:
            self.down.clear()               # letters let go later may arrive under another name

    def pressed(self, name: str) -> None:
        held = name in self.down
        if name:
            self.down.add(name)
        if not name or name == self.modifier:
            return
        if self.modifier in self.down:
            if name in COMMANDS and (not held or name in ("up", "down", "left", "right")):
                self.on_command(COMMANDS[name])
        elif name == "ctrl":
            if not held:
                self.on_command("hush")
        elif name.split()[-1] not in ("ctrl", "alt", "shift"):
            self.on_key(SAME.get(name, name))


_CODES = {0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down", 0x0D: "enter", 0xA3: "right ctrl",
          0xA2: "ctrl", 0xA5: "right alt", 0xA1: "right shift", 0x14: "caps_lock", 0x91: "scroll_lock",
          0x2D: "insert", 0x13: "pause"}


class Gamepad(threading.Thread):
    """The direction pad, the left stick and the buttons, 100 times a second."""

    def __init__(self, on_key):
        super().__init__(daemon=True)
        self.on_key = on_key
        self.start()

    def run(self) -> None:
        try:
            self._windows() if sys.platform == "win32" else self._linux()
        except OSError:
            pass                            # no gamepad, or it was unplugged

    def _windows(self) -> None:
        import ctypes
        for name in ("xinput1_4", "xinput1_3", "xinput9_1_0"):
            try:
                pad = ctypes.WinDLL(name)
                break
            except OSError:
                continue
        else:
            return
        state, before = ctypes.create_string_buffer(16), set()
        while True:
            on: set[str] = set()
            found = False
            for i in range(4):
                if pad.XInputGetState(i, state) == 0:
                    found = True
                    _, buttons, _, _, lx, ly = struct.unpack_from("<IHBBhh", state.raw)
                    on |= {n for bit, n in ((1, "up"), (2, "down"), (4, "left"), (8, "right"), (16, "start"),
                                            (32, "back"), (0x1000, "enter"), (0x2000, "esc")) if buttons & bit}
                    on |= stick(lx, -ly)
            for name in sorted(on - before):
                self.on_key(name)
            before = on
            time.sleep(.01 if found else 1)

    def _linux(self) -> None:
        path = next(iter(sorted(Path("/dev/input").glob("js*"))), None)
        if path is None:
            return
        axes, before = {}, set()
        with open(path, "rb") as f:
            while data := f.read(8):
                _, value, kind, n = struct.unpack("<IhBB", data)
                if kind == 1 and value and n in (0, 1):
                    self.on_key(("enter", "esc")[n])
                elif kind & 2:
                    axes[n] = value
                    on = stick(axes.get(0, 0), axes.get(1, 0)) | stick(axes.get(6, 0), axes.get(7, 0))
                    for name in sorted(on - before):
                        self.on_key(name)
                    before = on


def stick(x: int, y: int) -> set[str]:
    out = set()
    if abs(x) > 16000 and abs(x) > abs(y):
        out.add("right" if x > 0 else "left")
    elif abs(y) > 16000:
        out.add("down" if y > 0 else "up")
    return out


def click(x: int, y: int) -> None:
    from pynput.mouse import Button, Controller
    mouse = Controller()
    mouse.position = (x, y)
    time.sleep(.05)                         # games look at the mouse once per frame
    mouse.press(Button.left)
    time.sleep(.05)
    mouse.release(Button.left)


def point(x: int, y: int) -> None:
    from pynput.mouse import Controller
    Controller().position = (x, y)
