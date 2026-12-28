"""Whole made-up games, read with the real text recognition."""
import pytest
from scene import Scene

ITEMS = ["Continue", "New Game", "Options", "Achievements", "Quit"]


def said(out, kind=None):
    return [s.text.rstrip('.') for s in out if kind in (None, s.kind)]


def colour(s, i, on):
    s.text(640, 300 + 60 * i, ITEMS[i], fill=(255, 210, 60) if on else (225, 225, 225), anchor="ma")


def bar(s, i, on):
    if on:
        s.panel(440, 296 + 60 * i, 840, 346 + 60 * i, (90, 40, 160))
    s.text(640, 300 + 60 * i, ITEMS[i], anchor="ma")


def arrow(s, i, on):
    s.text(500, 300 + 60 * i, ITEMS[i])
    if on:
        y = 322 + 60 * i
        s.d.polygon([(452, y - 14), (452, y + 14), (480, y)], fill=(255, 80, 80))


def bigger(s, i, on):
    s.text(640, 320 + 60 * i, ITEMS[i], size=46 if on else 34, anchor="mm")


# A reading takes about 0.2 s on a fast processor and 0.6 s on a slow one.
@pytest.mark.parametrize("cost", [.2, .6])
@pytest.mark.parametrize("style", [colour, bar, arrow, bigger])
def test_menu_in_any_style(play, style, cost):
    presses = [(3.0, "down"), (4.5, "down"), (6.0, "down"), (7.5, "up")]

    def draw(t):
        at = sum({"down": 1, "up": -1}[k] for when, k in presses if when <= t)
        s = Scene(t).text(640, 90, "Ember Keep", size=80, anchor="ma")
        for i in range(len(ITEMS)):
            style(s, i, i == at)
        return s.frame()

    out = play(draw, 9, presses, cost=cost)
    after = [[s.text.split(". ")[0] for s in out if s.kind == "focus" and a <= s.t < a + 1.5] for a, _ in presses]
    assert [x[-1] if x else None for x in after] == ["New Game", "Options", "Achievements", "Options"]


@pytest.mark.parametrize("cost", [.2, .6])
def test_dialogue_is_read_once_when_it_is_complete(play, cost):
    lines = ["The bridge is gone. We have to cross the river before the night comes.",
             "Take this lantern, and do not let anyone see it in the village."]

    def draw(t):
        n = 0 if t < 5 else 1
        shown = lines[n][:int((t - 5 * n) * 40)]
        s = Scene(t).panel(80, 540, 1200, 700).text(110, 552, "Mira", 30, (255, 200, 90))
        return s.text(110, 610, shown, 28).frame()

    out = " ".join(said(play(draw, 10, cost=cost)))
    for line in lines:
        assert out.count(line.split(".")[0].split(",")[0]) == 1, out


def test_health_is_spoken_when_it_changes_but_the_clock_is_not(play):
    def draw(t):
        s = Scene(t).text(40, 30, "Health 100" if t < 4 else "Health 65")
        return s.text(1100, 30, f"0:{int(t) + 10}").frame()

    out = said(play(draw, 11))
    assert "Health 65" in out
    assert sum("0:" in x for x in out) <= 1


def test_bare_number_gets_the_word_beside_it(play):
    play(lambda t: Scene(0).text(60, 640, "Gold").text(170, 640, "350").frame(), 2)
    assert "Gold 350" in play.engine.values()


def test_setting_value_alone_when_it_changes(play):
    rows = ["Music", "Effects", "Voices", "Brightness"]

    def draw(t):
        s = Scene(0).panel(200, 180, 1080, 520).text(640, 60, "Settings", 60, anchor="ma")
        for i, name in enumerate(rows):
            on = i == (1 if t > 3 else 0)
            c = (255, 210, 60) if on else (225, 225, 225)
            value = "40%" if i == 1 and t > 5 else "80%"
            s.text(260, 210 + 70 * i, name, fill=c).text(900, 210 + 70 * i, value, fill=c)
        return s.frame()

    out = said(play(draw, 7, [(3, "down"), (5, "right")]), "focus")
    assert any(x.startswith("Effects, 80%") for x in out)
    assert out[-1] == "40%"


def test_quiet_when_nothing_happens(play):
    def draw(t):
        s = Scene(t).text(640, 90, "Ember Keep", 80, anchor="ma")
        return s.text(640, 400, "Press Start", anchor="ma").frame()

    out = play(draw, 8)
    assert len([s for s in out if s.t > 2]) == 0
