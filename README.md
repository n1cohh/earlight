# Earlight

**Any game, read aloud.** Earlight narrates video games for blind players: which menu item is
selected, what a character just said, how much health is left. It works by watching the screen,
so a game needs no mod, no accessibility support and no settings file written for it.

[![A menu in SuperTux. Below it, the key that was pressed, Down, and what Earlight said: Options, 3 of 7.](docs/demo.jpg)](docs/demo.mp4)

[Watch the demo, 50 seconds](docs/demo.mp4). The games were recorded, and what you hear is what Earlight said
for them, with its real delays.

> **Status: early.** Nobody who is blind has tried it yet. It was developed on Linux.
> The automatic tests also pass on real Windows, but they use made-up menus: with an actual game, its Windows
> parts have been run only under Wine, where the Windows voice could not be tried. If you play without seeing
> the screen, your opinion is worth more than any number on this page: please [open an issue](../../issues).

## Why

Most games cannot be played with a screen reader, because their menus are pictures. Some have
an accessibility mod, and each of those was written by hand for one game. Reading the whole
screen aloud does not solve it either. It takes long, and it leaves out the one thing you need
in a menu: *which line am I on?*

That is what Earlight adds. When you press a key, it compares the picture from just before with
the picture now. Selecting something always changes how two items look, or moves a marker from
one to the other. Earlight finds that change without knowing what a highlight looks like in
that game, and says the item. It then remembers how that game marks things, so it can tell what
is selected on the next screen before you press anything.

## How well it works

A clip of each game was recorded with real key presses, and what Earlight said was compared with
what was selected on the screen.

| | Games | Selections said correctly | Said something wrong |
|---|---|---|---|
| Games used during development | 6 | 35 of 35 | 1 |
| **Games it had never seen, first try** | **6** | **22 of 24** | **0** |

In those six new games the item was usually spoken 0.13 to 0.3 seconds after the key, on four
processor cores and with no graphics card. One game took 0.6 seconds. The two misses had one
cause, a button far away from the rest of its menu. It has since been fixed, so those games no
longer count as unseen.

One of the six development games, Wesnoth, has a menu for the mouse only. There the right thing is
to announce no selection, and Earlight announced none after any of the six keys. They are not in the table.

These are twelve open source games on Linux, and mostly their menus. That is a small sample.
Everything needed to repeat it is in [`bench/`](bench), and [adding a game](CONTRIBUTING.md)
takes a short JSON file.

## Install

You need Python 3.11 or newer.

**Windows.** Install [Python](https://www.python.org/downloads/), download this project, and open
`run.bat`. The first start downloads what it needs. If NVDA or JAWS is running, Earlight speaks
through it. If not, it uses the voice that comes with Windows.

**Linux (X11) and macOS.**

    pip install .
    earlight

On Linux, also install `xdotool`, to find the window in front, and `espeak-ng` or
`speech-dispatcher`, for the voice. macOS has not been tried at all. There Earlight reads the whole
screen rather than one window, and asks for permission to record the screen and to hear the keys.

Start Earlight first and then switch to the game. If it says that it only gets a black picture,
change the game from full screen to borderless or windowed.

## Shortcuts

Hold **right Control** and press:

| Key | What it does |
|---|---|
| H | Say these shortcuts |
| F | Repeat the selected item |
| R | Read the whole screen |
| V | Say the numbers: health, money, ammunition |
| Arrows | Move through the text on the screen, with the mouse following |
| Enter | Click there, for menus that only answer to a mouse |
| D | Describe the picture (uses Claude) |
| N | Learn what this game's numbers mean (uses Claude) |
| X | Forget what was learned about this game |
| P | Pause |
| Q | Quit |

Left Control on its own stops the voice. If the game uses right Control, choose another key with
`earlight --key "right alt"`. `earlight --help` lists the other options, such as `--rate` and
`--game`.

Gamepads work for moving through menus. The shortcuts need a keyboard.

## What leaves your computer

Nothing, unless you press D or N. Reading and speaking happen on your machine, and no screenshot
is saved. D and N send one picture of the game to Claude, with your own account:

    pip install ".[claude]"
    ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

Each press costs money on that account, normally a cent or two. These two functions have
been tested against a simulated server, not yet with a real account.

What Earlight learns about a game is a small text file in `~/.earlight/games`. It holds colours
and names, no pictures, and you can give it to somebody else.

## What it cannot do

- **Play the game for you.** It reads. It does not say where an enemy is unless you ask for a
  description, and that takes seconds. Fast action games stay out of reach.
- **Menus made only of pictures**, with no text to read.
- **Text that keeps scrolling**, such as credits.
- **The position in a list**, such as "3 of 7", is sometimes off, when a heading looks like one more item.
- **Very ornate lettering** is sometimes misread, and small numbers close together can be read as
  one.
- **Languages that are not written in Latin letters or Chinese characters** have not been tried.
- Some online games forbid programs that watch the screen or move the mouse. Earlight never
  touches the game itself, but check the rules of the ones you play.

## Related work

Earlight is not the first try at this. [GamerAstra](https://arxiv.org/abs/2506.22937) (a research
framework for 2D games, set up for each game), [GamingVision](https://github.com/JPDoesDev/GamingVision)
(Windows, with a detector trained for each game) and
[VRSight](https://arxiv.org/abs/2508.02958) (virtual reality) all taught us something, and
RetroArch can read a paused screen on request. What we have not found elsewhere is a way to tell
the *selected* item in a game nobody prepared.

## How it is built

    capture.py   the window in front, 15 times a second
    ocr.py       finds and reads text, and does not read the same text twice
    focus.py     which item is selected, from pixels alone (a few milliseconds)
    engine.py    decides what is worth saying, and when
    speech.py    screen readers and voices, and who may interrupt whom
    profile.py   what was learned about each game
    ask.py       the only file that uses the network
    app.py       puts it together

Text recognition is [RapidOCR](https://github.com/RapidAI/RapidOCR) with the PP-OCR models.

## License

[MIT](LICENSE)
