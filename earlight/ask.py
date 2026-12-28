"""Questions that need more than reading: what is in the picture, and what a number means.

This is the only file that sends anything anywhere, and it runs only when the player
presses the key for it. It uses the player's own Claude account.
"""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np

MODEL = "claude-opus-5-6"
WIDTH = 1400        # within what the model sees without shrinking it again, so boxes stay true

DESCRIBE = """You are the eyes of a blind person who is playing a video game right now. They hear your answer \
through a screen reader, over the game's own sound, so every word costs them time.

Say in at most three short sentences what matters for playing: where they are, what is near and on which side, \
what threatens or helps, and what the game seems to want next. Earlight already reads the text on the screen \
aloud, so do not repeat it. If you are not sure of something, say so. Plain sentences only: no lists, no \
markdown, no mention of an image or a screenshot. Answer in the language with this code: {lang}."""

STUDY = """This is a screenshot of a video game, {w} by {h} pixels. A program reads its text aloud to a blind \
player, but a bare number says nothing without the icon or the bar next to it.

For each number on the screen that stands for something in the game (health, ammunition, money, lives, level, \
distance and so on) and has no word printed beside it, give a short name of one or two words, and the box in \
absolute pixels around the place where that number appears, wide enough for more digits. Leave out clocks, \
versions, menu items and anything you are not sure about. Return an empty list if there is none.

The program read these numbers, with their boxes: {found}"""

SCHEMA = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "x0": {"type": "integer"}, "y0": {"type": "integer"},
                       "x1": {"type": "integer"}, "y1": {"type": "integer"}},
        "required": ["name", "x0", "y0", "x1", "y1"], "additionalProperties": False}}},
    "required": ["names"], "additionalProperties": False}


class Unavailable(RuntimeError):
    """The message is a key in lang/*.json, or an explanation in plain words."""


class Claude:
    def __init__(self, client=None):
        self.client = client

    def _send(self, frame: np.ndarray, text: str, system: str | None = None, **output):
        try:
            import anthropic
        except ImportError as e:
            raise Unavailable("no_claude") from e
        try:
            if self.client is None:
                self.client = anthropic.Anthropic(timeout=45)
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode()}}
            extra = {"system": system} if system else {}
            r = self.client.beta.messages.create(
                model=MODEL, max_tokens=8000,
                # If a safety filter declines a fight scene, another model answers instead.
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low", **output},
                messages=[{"role": "user", "content": [image, {"type": "text", "text": text}]}], **extra)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise Unavailable("no_claude") from e
        except anthropic.RateLimitError as e:
            raise Unavailable("Too many requests. Try again in a minute.") from e
        except anthropic.APIStatusError as e:
            raise Unavailable(f"The server answered {e.status_code}.") from e
        except anthropic.APIConnectionError as e:
            raise Unavailable("There is no connection.") from e
        except (anthropic.AnthropicError, TypeError) as e:      # no credentials at all
            raise Unavailable("no_claude") from e
        if r.stop_reason == "refusal":
            raise Unavailable("refused")
        out = [b.text for b in r.content if b.type == "text"]
        if r.stop_reason != "end_turn" or not out:
            raise Unavailable("The answer was incomplete.")
        return out

    def describe(self, frame: np.ndarray, said: str, lang: str = "en") -> str:
        text = "What is going on?"
        if said:
            text += f"\n\nEarlight has just read this from the screen: {said[:1500]}"
        return " ".join(" ".join(self._send(shrink(frame), text, DESCRIBE.format(lang=lang))).split())

    def study(self, frame: np.ndarray, lines) -> list[dict]:
        """Names for bare numbers, with boxes as shares of the screen."""
        img = shrink(frame)
        k, (h, w) = img.shape[1] / frame.shape[1], img.shape[:2]
        found = [{"text": q.text, "box": [round(v * k) for v in q.box]} for q in lines]
        out = self._send(img, STUDY.format(w=w, h=h, found=json.dumps(found, ensure_ascii=False)),
                         format={"type": "json_schema", "schema": SCHEMA})
        try:
            names = json.loads(out[-1])["names"]
            return [{"name": n["name"], "box": [n["x0"] / w, n["y0"] / h, n["x1"] / w, n["y1"] / h]} for n in names]
        except (ValueError, KeyError, TypeError) as e:
            raise Unavailable("The answer was incomplete.") from e


def shrink(frame: np.ndarray) -> np.ndarray:
    k = min(1.0, WIDTH / max(frame.shape[:2]))
    if k == 1:
        return frame
    return cv2.resize(frame, (round(frame.shape[1] * k), round(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
