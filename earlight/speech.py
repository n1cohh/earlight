"""Getting words to the player: through their own screen reader when there is one."""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from collections import deque


class Console:
    """Prints. For development, and for anyone who reads along."""
    name = "console"

    def speak(self, text: str) -> None:
        print(text, flush=True)

    def stop(self) -> None:
        pass

    def busy(self) -> bool:
        return False


class ScreenReader:
    """NVDA, JAWS and others on Windows, with the built-in Windows voice when none runs."""

    def __init__(self, rate: int = 0):
        # COM objects belong to the thread that made them, so this lives on the voice thread.
        import pythoncom
        pythoncom.CoInitialize()
        from accessible_output2.outputs.auto import Auto
        self.auto = Auto()
        self.sapi = next((o for o in self.auto.outputs if o.name == "sapi5"), None)
        if self.sapi is not None and rate:
            self.sapi.set_rate(max(-10, min(10, rate)))

    @property
    def out(self):
        return self.auto.get_first_available_output()

    @property
    def name(self) -> str:
        return self.out.name if self.out else "no voice"

    def speak(self, text: str) -> None:
        if self.out:
            self.out.speak(text)

    def stop(self) -> None:
        if self.out and hasattr(self.out, "silence"):
            self.out.silence()

    def busy(self) -> bool:
        # Only the Windows voice can tell. A screen reader queues what it is given.
        o = self.out
        return bool(o is not None and o is self.sapi and o.object.Status.RunningState == 2)


class Command:
    """A program that speaks its last argument and ends when it is done."""

    def __init__(self, *args: str):
        self.args, self.name, self.job = args, args[0], None

    def speak(self, text: str) -> None:
        self.job = subprocess.Popen([*self.args, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self) -> None:
        if self.busy():
            self.job.kill()
            self.job.wait()

    def busy(self) -> bool:
        return self.job is not None and self.job.poll() is None


def backend(kind: str = "auto", rate: int = 0):
    """The best voice on this machine. `rate` goes from -10 to 10."""
    if kind == "console":
        return Console()
    if sys.platform == "win32":
        return ScreenReader(rate)
    if sys.platform == "darwin":
        return Command("say", "-r", str(200 + 15 * rate), "--")
    if shutil.which("spd-say") and kind != "espeak":
        return Command("spd-say", "--wait", "-r", str(rate * 10), "--")
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return Command(exe, "-s", str(190 + 15 * rate), "--")
    return Console()


class Voice:
    """Says things in order, unless something more urgent comes up.

    The selected item cuts off whatever is being said, like in a screen reader. Text and
    numbers wait their turn, and a number that is out of date by then is not said at all.
    """

    def __init__(self, make=backend, echo=None):
        self.queue: deque = deque()
        self.echo = echo                    # called with everything that is said
        self.wake = threading.Condition()
        self.cut = self.closed = False
        self.out = None
        self.thread = threading.Thread(target=self._run, args=(make,), daemon=True)
        self.thread.start()

    def say(self, text: str, interrupt: bool = False, tag: str | None = None) -> None:
        with self.wake:
            if interrupt:
                self.queue.clear()
                self.cut = True
            elif tag:
                self.queue = deque(q for q in self.queue if q[1] != tag)
            self.queue.append((text, tag))
            self.wake.notify()

    def stop(self) -> None:
        with self.wake:
            self.queue.clear()
            self.cut = True
            self.wake.notify()

    def close(self, wait: float = 4) -> None:
        with self.wake:
            self.closed = True
            self.wake.notify()
        self.thread.join(wait)

    def _run(self, make) -> None:
        try:
            self.out = make()
        except Exception as e:              # a broken voice must not take the program down
            print(f"No voice ({e}). Printing instead.", file=sys.stderr)
            self.out = Console()
        while True:
            with self.wake:
                while not (self.cut or self.closed or self.queue and not self.out.busy()):
                    self.wake.wait(.03 if self.queue else None)
                cut, self.cut = self.cut, False
                text = None
                if self.queue and (cut or not self.out.busy()):
                    text = self.queue.popleft()[0]
                if self.closed and text is None and not self.out.busy():
                    return
                if self.closed and text is None:
                    self.wake.wait(.05)
            if cut:
                self.out.stop()
            if text:
                if self.echo:
                    self.echo(text)
                self.out.speak(text)
