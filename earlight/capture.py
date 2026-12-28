"""Seeing the game: which window is in front, and its picture."""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Window:
    name: str                   # the program, such as "supertux2": one profile for each
    box: tuple[int, int, int, int]      # left, top, width, height


class Windows:
    """The window in front, asked from Windows itself."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.c, self.w = ctypes, wintypes
        self.user, self.kernel = ctypes.windll.user32, ctypes.windll.kernel32
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        try:                    # real pixels, whatever the display scaling is
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            self.user.SetProcessDPIAware()

    def front(self) -> Window | None:
        c, w = self.c, self.w
        h = self.user.GetForegroundWindow()
        if not h:
            return None
        rect, at, pid = w.RECT(), w.POINT(0, 0), w.DWORD()
        self.user.GetClientRect(h, c.byref(rect))
        self.user.ClientToScreen(h, c.byref(at))
        self.user.GetWindowThreadProcessId(h, c.byref(pid))
        if rect.right < 200 or rect.bottom < 150:
            return None
        name, size = c.create_unicode_buffer(1024), w.DWORD(1024)
        process = self.kernel.OpenProcess(0x1000, False, pid.value)     # may only ask its name
        if process:
            self.kernel.QueryFullProcessImageNameW(process, 0, name, c.byref(size))
            self.kernel.CloseHandle(process)
        return Window(Path(name.value.replace("\\", "/")).stem or "unknown", (at.x, at.y, rect.right, rect.bottom))


class X11:
    """The same through xdotool."""

    @staticmethod
    def _ask(*args) -> str:
        r = subprocess.run(["xdotool", *args], capture_output=True, text=True, timeout=2)
        return r.stdout.strip()

    def front(self) -> Window | None:
        found = self._ask("getactivewindow") or self._ask("getwindowfocus")
        if not found:
            return None
        pid = self._ask("getwindowpid", found)
        if not pid:                         # the desktop, or something that will not say what it is
            return None
        spot = dict(p.split("=") for p in self._ask("getwindowgeometry", "--shell", found).splitlines() if "=" in p)
        try:
            name = Path(f"/proc/{int(pid)}/comm").read_text().strip()
        except (OSError, ValueError):
            name = self._ask("getwindowname", found) or "unknown"
        box = tuple(int(spot.get(k, 0)) for k in ("X", "Y", "WIDTH", "HEIGHT"))
        return Window(name, box) if box[2] >= 200 and box[3] >= 150 else None


class WholeScreen:
    def front(self) -> Window | None:
        return None


def windows():
    if sys.platform == "win32":
        return Windows()
    if sys.platform.startswith("linux") and shutil.which("xdotool"):
        return X11()
    return WholeScreen()


class Screen:
    """Pictures of the window in front. Must be used from one thread only."""

    def __init__(self):
        import mss
        self.windows = windows()
        self.shots = mss.mss()
        self.window: Window | None = None
        self.asked = -9.0

    def grab(self) -> tuple[Window, np.ndarray]:
        now = time.monotonic()
        whole = self.shots.monitors[0]
        if self.window is None or now - self.asked > .5:
            self.asked = now
            first = self.shots.monitors[min(1, len(self.shots.monitors) - 1)]
            self.window = self.windows.front() or Window("screen", (
                first["left"], first["top"], first["width"], first["height"]))
        x, y, w, h = self.window.box
        x0, y0 = max(x, whole["left"]), max(y, whole["top"])
        x1 = min(x + w, whole["left"] + whole["width"])
        y1 = min(y + h, whole["top"] + whole["height"])
        if x1 - x0 < 16 or y1 - y0 < 16:
            self.window = None
            return Window("screen", (0, 0, 16, 16)), np.zeros((16, 16, 3), np.uint8)
        shot = self.shots.grab({"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0})
        frame = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)[:, :, :3]
        return Window(self.window.name, (x0, y0, x1 - x0, y1 - y0)), np.ascontiguousarray(frame)
