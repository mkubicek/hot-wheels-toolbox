"""White words with a soft shadow, and a writer for films. The square films share both. Not a script of its own."""

import functools
import pathlib
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import style
from cut_films import ENCODER

SIZE = 1080  # pixels, width and height of the films
RATE = 30  # pictures per second
EDGE = 30  # pixels around the words for the shadow


@functools.lru_cache(500)
def letters(text, size, bold=True):
    """How much every pixel is covered by the words and by their shadow, and where the words begin."""
    font = style.font(size * 2, bold)
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    page = Image.new("L", (right - left + 4 * EDGE, bottom - top + 4 * EDGE), 0)
    ImageDraw.Draw(page).text((2 * EDGE - left, 2 * EDGE - top), text, font=font, fill=255, anchor="ls")
    cover = cv2.resize(np.asarray(page).astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) / 255
    return cover, cv2.GaussianBlur(cover, (0, 0), 12), top / 2


def write(picture, text, size, x, y, anchor="l", colour=(255, 255, 255), strength=1.0, bold=True, shade=0.62):
    """Writes into the picture (BGR). x: left end (l), right end (r) or middle (m) of the words, y: their base line.

    colour: RGB. strength: 0 to 1, for a quick fade. shade: how dark the shadow is."""
    if strength <= 0:
        return
    cover, dark, top = letters(text, size, bold)
    height, width = cover.shape
    x0 = round(x - width + EDGE if anchor == "r" else x - EDGE if anchor == "l" else x - width / 2)
    y0 = round(y + top - EDGE)
    left, upper = max(0, x0), max(0, y0)
    right, lower = min(picture.shape[1], x0 + width), min(picture.shape[0], y0 + height)
    if right <= left or lower <= upper:
        return
    part = np.s_[upper - y0 : lower - y0, left - x0 : right - x0]
    spot = picture[upper:lower, left:right].astype(np.float32)
    spot *= 1 - shade * strength * dark[part][..., None]
    spot += (np.float32(colour[::-1]) - spot) * (cover[part] * strength)[..., None]
    picture[upper:lower, left:right] = spot.clip(0, 255).astype(np.uint8)


class Film:
    """Takes one picture after the other and hands them to ffmpeg: no sound, no metadata.

    with Film("film.mp4") as film:
        film.add(picture)"""

    def __init__(self, path, quality=18, size=(SIZE, SIZE)):
        self.path, self.count = pathlib.Path(path), 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}"]
        command += ["-r", str(RATE), "-i", "-", "-an", "-crf", str(quality), *ENCODER, str(path)]
        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, picture):
        self.pipe.stdin.write(np.ascontiguousarray(picture).tobytes())
        self.count += 1

    def __enter__(self):
        return self

    def __exit__(self, problem, *_):
        self.pipe.stdin.close()
        if self.pipe.wait():
            sys.exit("ffmpeg stopped with an error")
        if not problem:
            print("written:", self.path, self.count, "pictures,", round(self.count / RATE, 2), "seconds")
