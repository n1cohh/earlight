"""Play recorded clips of real games through the engine and check what it says.

    python bench/replay.py clips/*.mkv           # a score per game
    python bench/replay.py -v clips/doom.mkv     # everything it said, with times

`expect` in bench/games/<name>.json lists the item that a sighted person sees selected
after each key. "-" means nothing may be announced as selected; null is not scored.
Text recognition is remembered between runs, along with how long it took, and that time
is charged to the engine's clock, so the delays reported are the real ones.
"""
import argparse, hashlib, json, pickle, sys, time
from pathlib import Path

import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from earlight.engine import Engine, Simulated          # noqa: E402
from earlight.ocr import Reader                        # noqa: E402
from earlight.screen import alike                      # noqa: E402

NAMES = {"Return": "enter", "Escape": "esc"}


class Remembering(Reader):
    """A Reader that keeps its answers on disk."""

    def __init__(self, path: Path, **kw):
        self.path, self.kw, self.real = path, kw, None
        self.memo = pickle.loads(path.read_bytes()) if path.exists() else {}
        self.min_conf, self.read_count, self.reused_count, self.cost = .6, 0, 0, 0.0

    def _ask(self, tag, imgs, fn):
        k = hashlib.md5(tag + b"".join(i.tobytes() + bytes(str(i.shape), "ascii") for i in imgs)).digest()
        if k not in self.memo:
            if self.real is None:
                self.real = Reader(**self.kw)
            start = time.perf_counter()
            out = fn(self.real)
            self.memo[k] = (out, time.perf_counter() - start)
        out, took = self.memo[k]
        self.cost += took
        return out

    def _find(self, frame):
        return self._ask(b"find", [frame], lambda r: r._find(frame))

    def _recognise(self, crops):
        return self._ask(b"read", crops, lambda r: r._recognise(crops)) if crops else []

    def save(self):
        self.path.write_bytes(pickle.dumps(self.memo))


class Clock(Simulated):
    def __init__(self, reader):
        super().__init__()
        self.reader = reader

    def submit(self, fn, now):
        self.reader.cost = 0.0
        frame_and_lines = fn()
        self.ready = (now + self.reader.cost + .01, frame_and_lines)


def replay(clip: Path, reader, log=None, lang="en"):
    meta = json.loads(clip.with_suffix(".json").read_text())
    keys = dict(meta["keys"])
    engine = Engine(reader, Clock(reader), lang=lang)
    cap, said, n, ticks = cv2.VideoCapture(str(clip)), [], 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            return said, meta, ticks, engine
        now = n / meta["fps"]
        if n in keys:
            engine.press(NAMES.get(keys[n], keys[n]), now)
            if log:
                log(f"{now:6.2f}  [{keys[n]}]")
        idle = engine.worker.busy(now)
        start = time.perf_counter()
        out = engine.tick(frame, now)
        if idle and engine.worker.busy(now):        # a tick that did not start a reading job
            ticks.append(time.perf_counter() - start)
        for s in out:
            said.append(s)
            if log:
                log(f"{now:6.2f}  {s.kind:7}{s.text}")
        n += 1


def score(said, meta, expect):
    """Compare what was announced as selected with what was selected."""
    times = [n / meta["fps"] for n, _ in meta["keys"]] + [1e9]
    right, total, extra, delays, notes = 0, 0, 0, [], []
    for i, want in enumerate(expect):
        heard = [s for s in said if s.kind == "focus" and times[i] <= s.t < times[i + 1]]
        if want is None:
            continue
        total += 1
        if want == "-":
            right += not heard
            extra += len(heard)
            continue
        text, _, nth = want.partition("#")

        def good(s):
            said_item, _, place = s.text.rpartition(". ") if ". " in s.text else (s.text, "", "")
            cells = [said_item, *said_item.split(", ")]
            return max(alike(c, text) for c in cells) > .72 and (not nth or place.startswith(nth + " "))

        hit = [s for s in heard if good(s)]
        extra += len(heard) - len(hit)
        if heard and good(heard[-1]):
            right += 1
            delays.append(hit[0].t - times[i])
        else:
            notes.append(f"key {i + 1} wanted {want!r}, said {heard[-1].text if heard else 'nothing'!r}")
    return right, total, extra, delays, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--memo", type=Path, default=Path("/tmp/earlight-bench"))
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    a.memo.mkdir(exist_ok=True)
    everything, table = [], {}
    R = T = E = 0
    for clip in a.clips:
        reader = Remembering(a.memo / f"{clip.stem}.pickle", threads=4)
        said, meta, ticks, _ = replay(clip, reader, print if a.v else None)
        reader.save()
        spec = json.loads((ROOT / "bench" / "games" / f"{clip.stem}.json").read_text())
        r, t, e, d, notes = score(said, meta, spec["expect"])
        R, T, E = R + r, T + t, E + e
        everything += d
        ticks.sort()
        ms = ticks[len(ticks) // 2] * 1000 if ticks else 0
        mid = sorted(d)[len(d) // 2] if d else 0
        table[clip.stem] = dict(right=r, of=t, wrong=e, median_delay=round(mid, 2), tick_ms=round(ms, 1))
        print(f"{clip.stem:16} {r}/{t} right, {e} wrong extra, median delay {mid:.2f} s, {ms:.0f} ms a frame")
        for x in notes:
            print("    ", x)
    everything.sort()
    if everything:
        print(f"TOTAL {R}/{T} right, {E} wrong extra, median delay {everything[len(everything) // 2]:.2f} s, "
              f"slowest {everything[-1]:.2f} s")
    if a.json:
        a.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
