"""Record a real game while pressing keys, so the narrator can be tested on it offline.

    python bench/record.py supertux --out /tmp/clips

Every clip is a video at a fixed frame rate plus a .json that lists which key went
down on which frame. Linux only: each game runs in its own virtual screen (Xvfb).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import mss

HERE = Path(__file__).parent
FPS = 15
SIZE = (1280, 720)


def record(name: str, out: Path, display: int) -> None:
    spec = json.loads((HERE / "games" / f"{name}.json").read_text())
    home = out / f"home-{name}"
    home.mkdir(parents=True, exist_ok=True)
    for path, text in spec.get("files", {}).items():
        target = home / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    env = dict(os.environ, DISPLAY=f":{display}", HOME=str(home), LIBGL_ALWAYS_SOFTWARE="1",
               SDL_AUDIODRIVER="dummy", ALSOFT_DRIVERS="null", LANG="C.UTF-8")
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    procs = [subprocess.Popen(["Xvfb", f":{display}", "-screen", "0", "%dx%dx24" % SIZE], **quiet)]
    try:
        time.sleep(1.5)
        with open(out / f"{name}.log", "w") as log:
            procs.append(subprocess.Popen(spec["command"], env=env, stdout=log, stderr=log, cwd=home))
        time.sleep(spec.get("boot", 10))
        wid = subprocess.run(["xdotool", "search", "--onlyvisible", "--name", "."], env=env,
                             capture_output=True, text=True).stdout.split()
        if wid:
            subprocess.run(["xdotool", "windowfocus", wid[-1]], env=env, **quiet)
        x, y = spec.get("mouse", [SIZE[0] - 2, SIZE[1] - 2])
        subprocess.run(["xdotool", "mousemove", str(x), str(y)], env=env, **quiet)
        for key in spec.get("before", []):
            subprocess.run(["xdotool", "key", "--delay", "80", key], env=env)
            time.sleep(1.5)
        steps = [s if isinstance(s, list) else [s, spec.get("gap", 1.2)] for s in spec["keys"]]
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", "%dx%d" % SIZE,
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8",
             "-pix_fmt", "yuv444p", str(out / f"{name}.mkv")], stdin=subprocess.PIPE)
        keys, n, due = [], 0, FPS * 2
        with mss.MSS(display=f":{display}") as screen:
            start = time.time()
            while True:
                if n >= due:
                    if not steps:
                        break
                    key, gap = steps.pop(0)
                    if key:
                        subprocess.Popen(["xdotool", "keydown", key, "sleep", "0.09", "keyup", key], env=env)
                        keys.append([n, key])
                    due = n + int(gap * FPS)
                enc.stdin.write(screen.grab(screen.monitors[0]).raw)
                n += 1
                time.sleep(max(0, start + n / FPS - time.time()))
        enc.stdin.close()
        enc.wait()
        (out / f"{name}.json").write_text(json.dumps({"fps": FPS, "frames": n, "keys": keys}))
        print(name, n, "frames,", round(n / (time.time() - start), 1), "fps")
    finally:
        for p in reversed(procs):
            p.terminate()
        time.sleep(0.5)
        for p in procs:
            p.kill()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("clips"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if len(a.games) == 1:
        record(a.games[0], a.out.resolve(), 40 + os.getpid() % 50)
    else:
        kids = [subprocess.Popen([sys.executable, __file__, g, "--out", str(a.out)]) for g in a.games]
        for k in kids:
            k.wait()
