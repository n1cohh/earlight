"""Make the demo video from recorded clips.

    python docs/make_demo.py /tmp/clips demo.mp4 --voice kokoro-folder

The games were recorded beforehand. What is said, and how long after the key, is what the
engine really does with those pictures. Only the voice is added afterwards (Kokoro).
"""
import argparse, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
from replay import Remembering, replay                 # noqa: E402

W, H, FPS, RATE = 1920, 1080, 30, 24000
INK, PAPER, AMBER, DIM = (245, 243, 238), (13, 14, 18), (255, 190, 70), (140, 142, 150)
ALL, MIDDLE = (0, 0, 1280, 720), (320, 120, 960, 600)     # where its window was
SCENES = [("supertux", "SuperTux", 1.75, 13.6, ALL), ("frozen-bubble", "Frozen Bubble", 1.75, 9.0, MIDDLE),
          ("neverball", "Neverball", 1.75, 9.4, ALL), ("armagetronad", "Armagetron Advanced", 1.75, 6.6, MIDDLE)]
ARROWS = {"Down": "↓ Down", "Up": "↑ Up", "Return": "↵ Enter", "Left": "← Left", "Right": "→ Right"}


def font(size, weight="Regular"):
    for p in (f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if weight != 'Regular' else ''}.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


BIG, MID, SMALL, KEY = font(120, "Bold"), font(56, "Medium"), font(34), font(38, "Medium")


class Track:
    """The voice. Something urgent cuts off what is being said, as in the program."""

    def __init__(self, folder):
        from kokoro_onnx import Kokoro
        self.k = Kokoro(f"{folder}/kokoro-v1.0.int8.onnx", f"{folder}/voices-v1.0.bin")
        self.audio, self.free, self.memo = np.zeros(RATE * 200, np.float32), 0.0, {}

    def say(self, t, text, cut=True, speed=1.3):
        if text not in self.memo:
            self.memo[text] = self.k.create(text, voice="af_heart", speed=speed, lang="en-us")[0]
        a = np.asarray(self.memo[text], np.float32)
        t = t if cut else max(t, self.free)
        i = int(t * RATE)
        if cut and self.free > t:
            self.audio[i:i + 400] *= np.linspace(1, 0, 400)
            self.audio[i + 400:] = 0
        self.audio[i:i + len(a)] += a
        self.free = t + len(a) / RATE
        return t, self.free

    def click(self, t):
        n, i = 700, int(t * RATE)
        self.audio[i:i + n] += .16 * np.random.default_rng(1).normal(size=n) * np.exp(-np.arange(n) / 90)


def card(lines, dim=1.0):
    img = Image.new("RGB", (W, H), PAPER)
    d, y = ImageDraw.Draw(img), 340
    for text, f, c in lines:
        d.text((160, y), text, font=f, fill=tuple(int(v * dim + p * (1 - dim)) for v, p in zip(c, PAPER)))
        y += int(f.size * 1.5)
    return np.array(img)


def screen(frame, name, key, key_age, said):
    img = Image.new("RGB", (W, H), PAPER)
    w = 837 * frame.shape[1] // frame.shape[0]
    big = cv2.resize(frame, (w, 837), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
    img.paste(Image.fromarray(big), ((W - w) // 2, 0))
    d = ImageDraw.Draw(img)
    d.text((216, 1010), f"{name}, with no mod and no setup", font=SMALL, fill=DIM)
    if key:
        label, on = ARROWS.get(key, key), key_age < .18
        w = d.textlength(label, font=KEY) + 48
        d.rounded_rectangle((216, 880, 216 + w, 952), 14, fill=AMBER if on else (34, 36, 44))
        d.text((240, 893), label, font=KEY, fill=PAPER if on else INK)
    if said:
        text = said if len(said) < 44 else said[:42].rstrip() + "…"
        d.text((520, 882), f"“{text}”", font=MID, fill=INK)
    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", type=Path)
    ap.add_argument("out")
    ap.add_argument("--voice", required=True)
    ap.add_argument("--memo", type=Path, default=Path("/tmp/earlight-bench"))
    a = ap.parse_args()
    voice, t = Track(a.voice), 0.0
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-pix_fmt", "yuv420p", a.out + ".v.mp4"], stdin=subprocess.PIPE)

    def show(lines, text, extra=.7):
        nonlocal t
        _, end = voice.say(t + .3, text, speed=1.05)
        for n in range(int((end + extra - t) * FPS)):
            enc.stdin.write(card(lines, min(1, n / 10)).tobytes())
        t += int((end + extra - t) * FPS) / FPS

    show([("Earlight", BIG, INK), ("Any game, read aloud.", MID, AMBER)],
         "Earlight reads games aloud for blind players. No mod for each game. It just watches the screen.")
    for clip, name, start, stop, (x0, y0, x1, y1) in SCENES:
        path = a.clips / f"{clip}.mkv"
        said, meta, _, _ = replay(path, Remembering(a.memo / f"{clip}.pickle"))
        said = [s for s in said if s.kind in ("focus", "screen") and start <= s.t < stop]
        keys = [(n / meta["fps"], k) for n, k in meta["keys"] if start <= n / meta["fps"] < stop]
        for when, _ in keys:
            voice.click(t + when - start)
        last = None
        for s in said:
            voice.say(t + s.t - start, s.text.replace(".", ". ") if s.kind == "screen" else s.text,
                      cut=not (last and last.kind == "screen" and s.t - last.t < .1))
            last = s
        cap = cv2.VideoCapture(str(path))
        frames = []
        while (ok := cap.read())[0]:
            frames.append(ok[1][y0:y1, x0:x1])
        for n in range(int((stop - start) * FPS)):
            now = start + n / FPS
            key = next(((w, k) for w, k in reversed(keys) if w <= now), None)
            line = next((s.text for s in reversed(said) if s.t <= now), "")
            frame = frames[min(len(frames) - 1, int(now * meta["fps"]))]
            enc.stdin.write(screen(frame, name, key and key[1], now - key[0] if key else 9, line).tobytes())
        t += int((stop - start) * FPS) / FPS
    show([("22 of 24", BIG, INK), ("menu selections read correctly on the first try,", MID, AMBER),
          ("in six games it had never seen.", MID, AMBER)],
         "In six games it had never seen, it read twenty two of twenty four selections correctly on the first try.")
    show([("Earlight", BIG, INK), ("Open source. Runs on your own computer.", MID, AMBER)],
         "Earlight. Open source, and it runs on your own computer.", 1.2)
    enc.stdin.close()
    enc.wait()
    import soundfile
    soundfile.write(a.out + ".wav", np.clip(voice.audio[:int(t * RATE)], -1, 1), RATE)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.out + ".v.mp4", "-i", a.out + ".wav", "-c:v", "copy",
                    "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "48000", "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart", a.out], check=True)
    Path(a.out + ".v.mp4").unlink()
    Path(a.out + ".wav").unlink()
    print(a.out, round(t, 1), "s")


if __name__ == "__main__":
    main()
