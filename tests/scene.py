"""Tiny made-up games to test on: a menu, a visual novel, a screen with health and ammo."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1280, 720)


def font(size):
    return ImageFont.load_default(size)


def world(t):
    """Scenery that keeps moving, so nothing can rely on a still background."""
    x = np.arange(160)[None, :] + t * 9
    y = np.arange(90)[:, None]
    a = 60 + 25 * np.sin(x / 9.0) + 20 * np.cos(y / 7.0 + t)
    img = np.stack([a * .5, a * .7, a], -1).clip(0, 255).astype(np.uint8)
    return cv2.resize(img, SIZE, interpolation=cv2.INTER_CUBIC)


class Scene:
    def __init__(self, t=0.0, moving=True):
        self.img = Image.fromarray(world(t if moving else 0))
        self.d = ImageDraw.Draw(self.img)

    def text(self, x, y, s, size=34, fill=(235, 235, 235), anchor="la"):
        self.d.text((x, y), s, font=font(size), fill=fill, anchor=anchor, stroke_width=1, stroke_fill=(0, 0, 0))
        return self

    def panel(self, x0, y0, x1, y1, fill=(15, 15, 35)):
        self.d.rectangle((x0, y0, x1, y1), fill=fill)
        return self

    def frame(self):
        return np.ascontiguousarray(np.array(self.img)[:, :, ::-1])
