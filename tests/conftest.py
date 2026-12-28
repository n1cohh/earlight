import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]


@pytest.fixture(scope="session")
def reader():
    from earlight.ocr import Reader
    return Reader()


@pytest.fixture
def play(reader):
    """Run a made-up game: `draw(t)` gives the frame at a moment, keys are (time, name)."""
    from earlight.engine import Engine, Simulated

    def run(draw, seconds, keys=(), fps=15, cost=.3, **kw):
        engine, said, keys = Engine(reader, Simulated(cost), **kw), [], list(keys)
        for n in range(int(seconds * fps)):
            t = n / fps
            while keys and keys[0][0] <= t:
                engine.press(keys.pop(0)[1], t)
            said += engine.tick(draw(t), t)
        run.engine = engine
        return said
    return run
