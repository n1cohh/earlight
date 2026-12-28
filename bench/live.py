"""Run the whole program next to a real game, press keys, and print what is spoken and when.

    python bench/live.py supertux

Unlike replay.py nothing is simulated here: the window is found and captured, the keys are
heard by the listener, and reading competes with the game for the same processor. Linux only.
"""
import argparse, json, os, subprocess, sys, tempfile, threading, time
from pathlib import Path

import mss
import mss.tools

HERE = Path(__file__).parent
QUIET = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start(spec: dict, home: Path, display: str, size: str):
    for path, text in spec.get("files", {}).items():
        (home / path).parent.mkdir(parents=True, exist_ok=True)
        (home / path).write_text(text)
    env = dict(os.environ, DISPLAY=display, HOME=str(home), LIBGL_ALWAYS_SOFTWARE="1",
               SDL_AUDIODRIVER="dummy", ALSOFT_DRIVERS="null", LANG="C.UTF-8")
    procs = [subprocess.Popen(["Xvfb", display, "-screen", "0", size + "x24"], **QUIET)]
    time.sleep(1.5)
    procs.append(subprocess.Popen(["fluxbox"], env=env, **QUIET))
    time.sleep(1.5)
    procs.append(subprocess.Popen(spec["command"], env=env, cwd=home, stdout=open("/tmp/game.log", "w"), stderr=subprocess.STDOUT))
    return procs, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--keys", nargs="*", help="what to press instead of the recorded keys")
    ap.add_argument("--gap", type=float, default=1.6)
    ap.add_argument("--shots", help="save a picture of the screen after each key in this folder")
    a = ap.parse_args()
    spec = json.loads((HERE / "games" / f"{a.game}.json").read_text())
    display = f":{90 + os.getpid() % 100}"
    with tempfile.TemporaryDirectory() as tmp:
        procs, env = start(spec, Path(tmp), display, "1280x720")
        try:
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "earlight", "--voice", "console"],
                                          env=dict(env, HOME=os.environ.get("HOME", tmp), EARLIGHT_HOME=tmp + "/earlight"),
                                          cwd=HERE.parent, stdout=subprocess.PIPE, text=True))
            t0 = time.time()

            def listen(out=procs[-1].stdout):
                for line in out:
                    print(f"{time.time() - t0:7.2f}  {line.rstrip()}", flush=True)

            threading.Thread(target=listen, daemon=True).start()
            time.sleep(spec.get("boot", 10) + 3)
            found = subprocess.run(["xdotool", "search", "--onlyvisible", "--pid", str(procs[2].pid)], env=env,
                                   capture_output=True, text=True).stdout.split()
            if found:
                subprocess.run(["xdotool", "windowactivate", "--sync", found[-1]], env=env, timeout=5)
            time.sleep(4)
            for n, k in enumerate(a.keys or [k if isinstance(k, str) else k[0] for k in spec["keys"]]):
                if k:
                    print(f"{time.time() - t0:7.2f}      [{k}]", flush=True)
                    subprocess.run(["xdotool", "key", "--delay", "80", k], env=env)
                time.sleep(a.gap)
                if a.shots:
                    with mss.MSS(display=display) as m:
                        mss.tools.to_png((i := m.grab(m.monitors[0])).rgb, i.size, output=f"{a.shots}/{n:02}.png")
            subprocess.run(["xdotool", "key", "Control_R+q"], env=env)
            procs[-1].wait(8)
            for f in Path(tmp, "earlight").rglob("*.json"):
                print(f.name, f.read_text().replace("\n", " "))
        finally:
            for p in reversed(procs):
                p.terminate()


if __name__ == "__main__":
    main()
