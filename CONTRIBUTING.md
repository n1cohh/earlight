# Contributing

The most useful thing you can send is **a game where Earlight gets it wrong**.

## If you use Earlight to play

Open an issue and say which game it was, what you pressed, what you heard, and what you would
have wanted to hear. "It talks too much here" is a perfectly good report.

## Adding a game to the benchmark

1. Write `bench/games/<name>.json`: the command that starts the game, how long it takes to show
   its menu (`boot`, in seconds) and the `keys` to press.
2. `python bench/record.py <name>` plays it in a virtual screen and saves a clip. This needs
   Linux with `Xvfb`, `xdotool` and `ffmpeg`.
3. Watch the clip, and write in `expect` the item that is selected after each key. Use `"-"` when
   nothing may be announced, and `null` for a key that should not count.
4. `python bench/replay.py -v clips/<name>.mkv` prints what Earlight said and the score.

Write `expect` **before** looking at the score, and put the first score in your pull request, even
if it is bad. Those first scores are the only honest measure of games that Earlight has not seen.

`python bench/live.py <name>` runs the whole program next to the game instead of a recording.

## Changing the code

    pip install -e ".[dev,claude]"
    pytest
    ruff check .

- A fix for one game must not name that game. If it needs a rule such as "in SuperTux, look for
  white", it is not a fix.
- Run the benchmark before and after a change to `focus.py`, `ocr.py` or `engine.py`.
- Earlight's own words are in `earlight/lang/en.json`. Copy that file to translate them.
- Nothing may be sent over the network outside `ask.py`.

## Help wanted

- A real Windows machine with NVDA or JAWS, and a real gamepad.
- Capture that also works in exclusive full screen.
- Lists that wrap or scroll, and menus made of icons.
