# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "pillow>=10.1"]
# ///
"""Heat map, step 2 of 2: writes title and labels into the picture from heat_map.py.

    uv run code/render/heat_map_labels.py

Input    out/render/heat_map/track.png and label_points.json
Output   out/render/heat_map/heat_map.png, 1600 x 900 pixels (figures/where_the_speed_goes.png)
Time     1 second
"""

import argparse
import json
import pathlib

from PIL import Image, ImageDraw

import render_data as data
import style

SIZE = (1600, 900)
# place on the track, corner of the text, title, more lines, text to the right (1) or left (-1) of the corner
LABELS = [
    ("upper bend", (420, 440), "Upper bend", ["−1.8 m/s,", "the biggest thief"], -1),
    ("right side of the loop", (1220, 236), "Loop", ["−0.5 m/s"], 1),
    ("landing of jump 3", (1190, 400), "Jump 3: stuck", ["at least 4 cm/s", "too slow"], 1),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "heat_map", help="from step 1")
    folder = parser.parse_args().folder
    if not (folder / "track.png").exists():
        parser.error(f"no picture in {folder}, run heat_map.py first")
    picture = Image.open(folder / "track.png").convert("RGB")
    if picture.size != SIZE:
        print("WARNING: enlarged from a small test picture, too blurred for publishing")
        picture = picture.resize(SIZE)
    points = json.loads((folder / "label_points.json").read_text())
    points["right side of the loop"] = [1126, 272]  # set by hand, there is no other mark at this place

    draw = ImageDraw.Draw(picture)
    draw.text((64, 18), "Where track A eats the car’s speed", font=style.font(58, True), fill=style.INK)
    draw.text((64, 100), "Brighter = the track brakes harder.", font=style.font(36), fill=style.MUTED)
    draw.text((64, 146), "Fitted to our films of car C2.", font=style.font(36), fill=style.MUTED)
    for place, (left, top), title, notes, direction in LABELS:
        x, y = points[place]
        draw.line([(left, top + 20), (x, y)], fill="#c9c9c6", width=2)
        draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill="#ffffff", outline="#0e1013", width=2)
        anchor = "lt" if direction > 0 else "rt"
        text_x = left + 14 * direction
        draw.text((text_x, top), title, font=style.font(44, True), fill=style.INK, anchor=anchor)
        for i, note in enumerate(notes):
            draw.text((text_x, top + 50 + 42 * i), note, font=style.font(36), fill="#c4c4c0", anchor=anchor)
    picture.save(folder / "heat_map.png")
    print("written:", folder / "heat_map.png")


if __name__ == "__main__":
    main()
