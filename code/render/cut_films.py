# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1"]
# ///
"""Joins finished pictures into films with captions. The program ffmpeg must be installed.

    uv run code/render/cut_films.py opener all_launches

Films    opener           from opener.py, 16 seconds
         all_launches     from all_launches_film.py, 21 seconds, as large as its pictures
         scan_to_model    from scan_comparison.py, reconstruction.py, lines_of_sight.py and error_panels.py, 24 seconds.
                          NEEDS PRIVATE DATA (reconstruction.py, lines_of_sight.py)
Input    all pictures of these scripts in out/render/. If some are missing, one sentence says which
Output   out/render/films/*.mp4, 1280 x 720 pixels if not said otherwise, 30 pictures per second, no sound
Time     5 to 60 seconds for each film
"""

import argparse
import itertools
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import render_data as data
import style

WIDTH, HEIGHT = 1280, 720
FADE = 8  # pictures: captions fade in and out, scenes melt into each other
LOWEST_LINE = HEIGHT - 106  # captions end here. Below it X puts the time on the left and a button on the right
REPLAY_LAST = 419  # last picture of opener.py. Its second shot, the replay from behind, starts at 300
# x264 with the colours of HD television, plays in every browser; the file holds no date and no names
COLOURS = "scale=out_color_matrix=bt709:out_range=tv"
COLOURS += ",setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
ENCODER = ["-c:v", "libx264", "-threads", "3", "-preset", "medium", "-vf", COLOURS, "-pix_fmt", "yuv420p"]
ENCODER += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
ENCODER += ["-movflags", "+faststart", "-map_metadata", "-1"]


# ---------------------------------------------------------------- scenes: one picture after the other, as BGR arrays


def existing(paths, script):
    """Returns the paths, or stops with one sentence if a picture is missing."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        sys.exit(f"{len(missing)} pictures are missing, the first is {missing[0]}. Draw them with {script} first.")
    return paths


def load(path):
    return cv2.resize(cv2.imread(str(path)), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def sequence(folder, script, first, last, hold=0, name=""):
    """Pictures from first to last. hold: how many more pictures the last one stays. name: stands before the number."""
    numbers = [*range(first, last + 1), *[last] * hold]
    paths = existing([folder / f"{name}{number:04d}.png" for number in numbers], script)
    return (load(path) for path in paths)


# ---------------------------------------------------------------- captions and films


def band(begins, power, darkest):
    """Soft dark band at the lower edge, on which the letters stand: cover (0 to 1) of every row."""
    down = np.clip((np.arange(HEIGHT) - begins) / 290, 0, 1) ** power
    return (down * darkest).astype(np.float32)[:, None, None]


def letters(*lines):
    """lines: [(x, y, text, font, gray value)]. Returns colour (BGR) and cover (0 to 1)."""
    colour, cover = np.zeros((HEIGHT, WIDTH, 1), np.float32), np.zeros((HEIGHT, WIDTH, 1), np.float32)
    for x, y, text, font, gray in lines:
        layer = Image.new("L", (WIDTH, HEIGHT), 0)
        ImageDraw.Draw(layer).text((x, y), text, font=font, fill=255, anchor="ls")
        layer = np.asarray(layer).astype(np.float32)[..., None] / 255
        colour, cover = np.where(layer > 0, gray, colour), np.maximum(cover, layer)
    return colour, cover


def caption_layer(text):
    """White text at the lower left. Returns the dark band behind it, colour and cover of the letters."""
    return band(380, 1.2, 0.80), *letters((56, LOWEST_LINE, text, style.font(52, True), 255))


def heading_layer(title, line):
    """The same with a large title and a smaller line below it."""
    return band(340, 1.1, 0.88), *letters(
        (48, LOWEST_LINE - 56, title, style.font(54, True), 255), (48, LOWEST_LINE, line, style.font(39), 213)
    )


def with_captions(picture, i, layers):
    """Picture number i of a scene with its captions.

    The dark band stays while one caption follows another, and from the beginning of a scene if words come soon.
    Without this the picture would light up for a moment."""

    def strength(first, last):
        return float(np.clip(min(i - first, last - i) / FADE, 0, 1))

    dark = 0
    for k, (first, last, behind, _, _) in enumerate(layers):
        follows = layers[k + 1][0] if k + 1 < len(layers) else None
        first = -FADE if not k and first < 30 else first
        last = follows + 2 * FADE if follows is not None and follows - last < 30 else last + 12
        if strength(first, last) > 0:
            dark = np.maximum(dark, behind * strength(first, last))
    picture = picture * (1 - dark)
    for first, last, _, colour, cover in layers:
        if strength(first, last) > 0:
            cover = cover * strength(first, last)
            picture = picture * (1 - cover) + colour * cover
    return picture


def write_film(path, scenes, quality):
    """scenes: [(pictures, captions)]
    captions: [(first picture, last picture, text)] or [(first picture, last picture, title, line below it)]
    """
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}"]
    command += ["-r", "30", "-i", "-", "-crf", str(quality), *ENCODER, str(path)]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    before = None  # last picture of the scene before
    for pictures, captions in scenes:
        layers = []
        for first, last, *text in captions:
            layer = heading_layer(*text) if len(text) == 2 else caption_layer(*text)
            layers.append((first, last, *layer))
        for i, picture in enumerate(pictures):
            picture = with_captions(picture.astype(np.float32), i, layers)
            if before is not None and i < FADE:
                share = (i + 1) / (FADE + 1)
                picture = picture * share + before * (1 - share)
            ffmpeg.stdin.write(picture.clip(0, 255).astype(np.uint8).tobytes())
            count += 1
        before = picture
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        sys.exit("ffmpeg stopped with an error")
    print(f"written: {path}, {count / 30:.1f} seconds, {path.stat().st_size // 1024} KB")


# ---------------------------------------------------------------- the films


def slower(pictures, first, last, times):
    """Shows the pictures from first to last several times slower. Each melts into the next: good if little moves."""
    before = None
    for number, picture in enumerate(pictures):
        if before is not None and first < number <= last:
            for step in range(1, times):
                yield cv2.addWeighted(before, 1 - step / times, picture, step / times, 0)
        yield picture
        before = picture


def replay_from_behind(folder, first, hold):
    """The second shot of opener.py. Beside its white bar stands how far the rear wheels come down short."""
    script = "opener.py"
    pictures = sequence(folder / "opener", script, first, REPLAY_LAST, hold=hold)
    (note,) = existing([folder / "opener" / "bar.json"], script)
    bar = json.loads(note.read_text())
    scale = WIDTH / bar["width"]
    font = style.font(56, True)
    for number, picture in zip(itertools.count(first), pictures):
        x, y, strength = bar["pictures"].get(str(number), (0, 0, 0))
        if strength > 0:
            layer = Image.new("L", (WIDTH, HEIGHT), 0)
            ImageDraw.Draw(layer).text((x * scale + 16, y * scale + 22), "1 cm", font=font, fill=255, anchor="la")
            cover = np.asarray(layer).astype(np.float32)[..., None] / 255 * strength
            picture = (picture * (1 - cover) + 255 * cover).astype(np.uint8)
        yield picture


def one_car(folder):
    # The first picture stays, and the moment in which the rear wheels hang in the gap (48 to 74) runs slower.
    # So there is time to read. The last caption comes when the wheels climb over the edge.
    first = 304
    pictures = slower(replay_from_behind(folder, first, hold=30), 48, 74, 4)
    start = existing([folder / "opener" / f"{first:04d}.png"], "opener.py") * 18
    captions = [
        (-FADE, 58, "Jump 3, rebuilt in 3D."),
        (64, 170, "The rear wheels come down short."),
        (174, 999, "It bumps over the edge and stops."),
    ]
    return itertools.chain((load(path) for path in start), pictures), captions


def cut_opener(folder, path):
    # First one run alone, so that it is clear what happens. Then the same with the ghosts, from the other side.
    # That shot starts at picture 75, when the orange car is in view. One of the 14 glass cars is gone by then.
    # The film ends when the last ghost has failed. The last caption comes when most of them have.
    ghosts = [(8, 100, "Ghosts: 13 filmed runs, rebuilt in 3D."), (146, 999, "None drove on. Stuck. Again.")]
    scenes = [
        one_car(folder),
        (sequence(folder / "opener", "opener.py", 75, 299, hold=12), ghosts),
    ]
    write_film(path, scenes, quality=18)


def cut_all_launches(folder, path):
    """These pictures keep their own size, and their text is already in them. The last one stays for 6 seconds."""
    pictures, count, stay = folder / "all_launches_film", 452, 6
    existing([pictures / f"{number:04d}.png" for number in range(count)], "all_launches_film.py")
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(pictures / "%04d.png"), "-crf", "17"]
    filters = f"tpad=stop_mode=clone:stop_duration={stay},{COLOURS}"
    subprocess.run([*command, *(filters if part == COLOURS else part for part in ENCODER), str(path)], check=True)
    print(f"written: {path}, {count / 30 + stay:.1f} seconds, {path.stat().st_size // 1024} KB")


def cut_scan_to_model(folder, path):
    scans, script = folder / "scan_comparison", "scan_comparison.py"
    photos, points = folder / "reconstruction", "reconstruction.py"
    scenes = [
        (
            sequence(scans, script, 4, 85, name="lidar_"),
            [(-FADE, 76, "1  Scaniverse LiDAR: middle part only", "Few laser dots, joined by software.")],
        ),
        (
            sequence(photos, points, 0, 151, hold=20),
            [
                (2, 88, "2  Photogrammetry: structure from motion", "Finds the cameras. Each pyramid is one photo."),
                (90, 170, "2  Photogrammetry: multi-view stereo", "Overlap turns into 3D points."),
            ],
        ),
        (
            sequence(scans, script, 104, 194, name="photo_"),
            [(6, 86, "2  Object Capture: the result", "Photogrammetry by Apple. Good shape, edges too round.")],
        ),
        (
            sequence(folder / "lines_of_sight", "lines_of_sight.py", 0, 79, hold=15),
            [(4, 91, "3  Refinement: bundle adjustment", "Adjust until all lines of sight meet (exaggerated).")],
        ),
        (
            sequence(photos, points, 158, 261),
            [(6, 98, "3  Refinement: sharp edges", "Every part redrawn from the photos.")],
        ),
        (sequence(folder / "error_panels", "error_panels.py", 0, 134, hold=50), []),
    ]
    write_film(path, scenes, quality=20)


FILMS = {"opener": cut_opener, "all_launches": cut_all_launches, "scan_to_model": cut_scan_to_model}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("films", nargs="+", choices=FILMS, help="which films to cut")
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT, help="folder with the pictures of all scripts")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT / "films", help="folder for the films")
    chosen = parser.parse_args()
    chosen.out.mkdir(parents=True, exist_ok=True)
    for name in chosen.films:
        FILMS[name](chosen.folder, chosen.out / f"{name}.mp4")


if __name__ == "__main__":
    main()
