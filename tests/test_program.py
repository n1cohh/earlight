"""The program around the engine, with stand-ins for the screen, the voice and Claude."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scene import Scene

from earlight.app import App
from earlight.capture import Window
from earlight.profile import Profile
from earlight.speech import Voice


class Said:
    def __init__(self):
        self.all = []

    def say(self, text, interrupt=False, tag=None):
        self.all.append((text, interrupt))

    def stop(self):
        self.all.append(("(stop)", True))


class Mouse:
    def __init__(self):
        self.did = []

    def point(self, x, y):
        self.did.append(("point", x, y))

    def click(self, x, y):
        self.did.append(("click", x, y))


def menu():
    s = Scene(0).text(640, 90, "Ember Keep", 80, anchor="ma")
    for i, name in enumerate(["Continue", "Options", "Quit"]):
        s.text(640, 300 + 90 * i, name, anchor="ma")
    return s.text(60, 640, "57", 30).frame()


@pytest.fixture
def app(reader, tmp_path):
    screen = SimpleNamespace(grab=lambda: (Window("ember", (100, 50, 1280, 720)), menu()))
    a = App(reader, Said(), screen, folder=tmp_path, mouse=Mouse())
    for _ in range(25):
        a.step(time.monotonic())
        time.sleep(.05)
    a.voice.all.clear()
    return a


def ask(app, *names):
    for n in names:
        app.command(n)
    app.step(time.monotonic())
    return app.voice.all[-1][0]


def test_mouse_only_menu_can_be_walked_and_clicked(app):
    assert ask(app, "next").startswith("Ember Keep")
    assert ask(app, "next").startswith("Continue. 2 of")
    assert ask(app, "click") == "Clicked Continue"
    kind, x, y = app.mouse.did[-1]
    assert kind == "click" and abs(x - 740) < 20 and 350 < y < 400     # screen, not window, coordinates


def test_reading_everything(app):
    said = ask(app, "read")
    assert "Continue" in said and "Quit" in said


def test_pause_and_quit(app):
    ask(app, "pause")
    assert app.paused
    ask(app, "quit")
    assert app.closed


def test_names_from_claude_are_used_and_kept(app, tmp_path):
    app.claude = SimpleNamespace(study=lambda frame, lines: [{"name": "Health", "box": [0, .85, .2, 1]}])
    ask(app, "study")
    for _ in range(40):
        app.step(time.monotonic())
        if not app.asking:
            break
        time.sleep(.05)
    assert "Health 57" in ask(app, "values")
    assert Profile("ember", tmp_path).names[0]["name"] == "Health"


def test_description_failure_is_spoken(app):
    from earlight.ask import Unavailable

    def fail(*_):
        raise Unavailable("There is no connection.")
    app.claude = SimpleNamespace(describe=fail)
    ask(app, "describe")
    time.sleep(.2)
    app.step(time.monotonic())
    assert "no connection" in app.voice.all[-1][0]


def test_quiet_about_other_programs(reader, tmp_path):
    screen = SimpleNamespace(grab=lambda: (Window("mail", (0, 0, 1280, 720)), menu()))
    a = App(reader, Said(), screen, only="ember", folder=tmp_path)
    for _ in range(5):
        a.step(time.monotonic())
    assert a.voice.all == []


def test_black_picture_is_explained(reader, tmp_path):
    black = np.zeros((720, 1280, 3), np.uint8)
    a = App(reader, Said(), SimpleNamespace(grab=lambda: (Window("x", (0, 0, 1280, 720)), black)), folder=tmp_path)
    for n in range(90):
        a.step(float(n))
    assert sum("borderless" in t for t, _ in a.voice.all) == 1


@pytest.mark.parametrize("text", ["", "[]", '{"names": 3}', '{"habit": [1], "names": [{"name": "x"}, 4]}',
                                  '{"names": [{"name": "x", "box": [2, 0, 3, 1]}]}'])
def test_damaged_profiles_are_ignored(tmp_path, text):
    (tmp_path / "g.json").write_text(text)
    p = Profile("g", tmp_path)
    assert p.habit is None and p.names == []


def test_profile_name_stays_in_its_folder(tmp_path):
    assert Profile("../../etc/passwd", tmp_path).path.parent == tmp_path


class Slow:
    """A voice that takes a while over each thing."""
    name = "slow"

    def __init__(self):
        self.log, self.until = [], 0

    def speak(self, text):
        self.log.append(text)
        self.until = time.monotonic() + .15

    def stop(self):
        self.until = 0

    def busy(self):
        return time.monotonic() < self.until


def test_urgent_speech_cuts_in_and_stale_numbers_are_dropped():
    out = Slow()
    v = Voice(lambda: out)
    v.say("A long story")
    time.sleep(.05)
    for n in (90, 80, 70):
        v.say(f"Health {n}", tag="health")
    time.sleep(.3)
    v.say("one")
    v.say("two")
    v.say("Quit", interrupt=True)
    v.close()
    assert out.log[:2] == ["A long story", "Health 70"]
    assert out.log[-1] == "Quit" and "two" not in out.log


@pytest.fixture
def keyboard(monkeypatch):
    fake = SimpleNamespace(keyboard=SimpleNamespace(Listener=lambda **kw: SimpleNamespace(start=lambda: None)))
    monkeypatch.setitem(sys.modules, "pynput", fake)
    from earlight.keys import Keyboard
    log = []
    return Keyboard(lambda k: log.append(k), lambda c: log.append("cmd " + c)), log


def test_shortcuts_need_the_right_key(keyboard):
    k, log = keyboard

    def key(**kw):
        return SimpleNamespace(char=kw.get("char"), vk=kw.get("vk"), name=kw.get("name"))
    k._press(key(char="r"))
    k._release(key(char="r"))
    k._press(key(name="ctrl_r"))
    k._press(key(vk=82, char="\x12"))
    k._press(key(name="down"))
    k._release(key(name="ctrl_r"))
    k._press(key(char="s"))
    k._press(key(name="ctrl_l"))
    k._press(key(name="shift_r"))
    assert log == ["r", "cmd read", "cmd next", "down", "cmd hush"]


def test_what_is_sent_to_claude():
    anthropic = pytest.importorskip("anthropic")
    import httpx2
    from earlight.ask import Claude
    seen = {}

    def answer(request):
        seen.update(json.loads(request.content), headers=dict(request.headers))
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": json.dumps(
                {"names": [{"name": "Ammo", "x0": 0, "y0": 700, "x1": 140, "y1": 780}]})}]})
    client = anthropic.Anthropic(api_key="test", http_client=anthropic.DefaultHttpxClient(
        transport=httpx2.MockTransport(answer)))
    line = SimpleNamespace(text="57", box=(10, 1000, 60, 1040))
    names = Claude(client).study(np.zeros((1080, 1920, 3), np.uint8), [line])
    assert names[0]["name"] == "Ammo" and names[0]["box"][0] == 0 and abs(names[0]["box"][2] - .1) < .001
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert seen["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"
    assert threading.active_count() < 50
