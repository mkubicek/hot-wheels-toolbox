# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1"]
# ///
"""Step 2 of the film "All 80 launches at once": 80 lights on the dark track, a chart of their speed, and the glow.

    uv run code/render/all_launches_film.py --pictures 130,300,451
    uv run code/render/all_launches_film.py --pictures 451 --first 0

Input    out/render/all_launches_layers/ from all_launches_layers.py, data/render/all_launches_motion.npz,
         data/render/typical_run_A.csv and _B.csv, data/render/speed_loss_A.csv, data/launches.csv,
         data/speed_curves.csv, data/route.csv
Output   out/render/all_launches_film/0000.png to 0451.png, 30 pictures per second, as large as the layers
Time     finished film (all pictures, 1920 px, 4 processes): 4 minutes on an Apple M3 Max

All cars start together. Up to jump 3 the film runs about 7 times slower than reality, then it speeds up.
The times come from the films. What a light does after jump 3 is partly drawn, see data/render/README.md.
Shown are the first ten launches of each combination of track, car and batteries. With --first 0 all 89 are shown.
"""

import argparse
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw

import render_data as data
import style

# pictures 0 to 14 stand still, then the run to jump 3, the rest of the lap, and the end card
STILL_END, JUMP_3, LAP_END, COUNT = 14, 244, 350, 452
JUMP_3_SECOND, LAP_END_SECOND = 1.075, 4.59  # real time of these two pictures

STEPS_PER_SECOND = 240  # time steps in all_launches_motion.npz
LIGHT_A, LIGHT_B = "#ff7a2e", "#3f97ff"  # the lights on the track
LINE_A, LINE_B = "#f08a52", "#6aa8f0"  # the lines in the chart
CHART_END = 2600.0  # mm on the route
CHART_TOP = 5.3  # m/s
JUST_PAST_JUMP_3 = 2420.0  # mm on the route; cars that fall at jump 3 do not get this far
BEND_BEGIN, BEND_END = 1697.0, 2302.0  # mm on the route: the upper bend
BEHIND_THE_TOWER = 2050.0, 2420.0  # mm on the route: here the dark tower hides the lights
SAFELY_PAST = 2700.0  # mm on the route: a car that gets here has jump 3 and the lower bend behind it


def linear(hex_colour):
    c = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
    return ((c + 0.055) / 1.055) ** 2.4


def screen_colour(hex_colour):
    return np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)], np.float32)


def tone(light):
    """Linear light -> 0 to 1 on the screen, with a soft end so that bright spots keep their colour."""
    curve = (light * (2.51 * light + 0.03)) / (light * (2.43 * light + 0.59) + 0.14)
    return np.clip(curve, 0, 1) ** (1 / 2.2)


def keep_colour(light, limit=1.1):
    """Many lights on one spot get brighter, but not white: the strongest colour is limited, the others follow."""
    peak = light.max(2, keepdims=True)
    return light * (limit * (1 - np.exp(-peak / limit)) / np.maximum(peak, 1e-6))


def real_second(picture):
    """Film picture -> seconds after the launch."""
    if picture <= STILL_END:
        return 0.0
    if picture >= LAP_END:
        return LAP_END_SECOND
    per_picture = JUMP_3_SECOND / (JUMP_3 - STILL_END)
    turn = JUMP_3 - 12  # from here on the film gets faster, smoothly
    if picture <= turn:
        return (picture - STILL_END) * per_picture
    begin = (turn - STILL_END) * per_picture
    length = LAP_END - turn
    x = (picture - turn) / length
    left = LAP_END_SECOND - begin - per_picture * length
    return begin + per_picture * length * x + left * (x**2 * (3 - 2 * x) * 0.5 + x**1.6 * 0.5)


class Film:
    """Everything that stays the same from picture to picture. Worked out once in every process."""

    def __init__(self, layer_folder, first):
        self.load_layers(layer_folder)
        self.load_launches(first)
        self.put_cars_into_lanes()
        views = [self.to_picture(places) for places in self.position]
        self.pixel = np.array([pixel for pixel, _ in views])
        self.distance = np.array([distance for _, distance in views])
        left, right, bottom, top = (v * self.scale for v in (132, 868, 800, 400))
        self.chart = dict(left=left, right=right, bottom=bottom, top=top)
        self.draw_speed_curves()
        self.heat_places, self.heat_loss = self.loss_along_the_route()

    # ------------------------------------------------------------ data

    def load_layers(self, folder):
        about = json.loads((folder / "layers.json").read_text())
        self.width, self.height = about["width"], about["height"]
        self.scale = self.width / 1920  # all sizes below are meant for 1920 pixels
        self.picture_matrix, self.camera_matrix = np.array(about["to_picture"]), np.array(about["to_camera"])
        self.track = np.maximum(np.load(folder / "track.npy").astype(np.float32), 0)
        self.depth = np.load(folder / "depth.npy").astype(np.float32).max(2)
        self.ribbons = [(r, np.load(folder / r["file"]).astype(np.float32)) for r in about["ribbons"]]

    def load_launches(self, first):
        """first: how many launches of each combination of track, car and batteries are shown. 0: all."""
        launches = data.read_rows("launches.csv")
        motion = np.load(data.DATA / "render" / "all_launches_motion.npz")
        assert motion["launch"].tolist() == [row["launch"] for row in launches]
        groups = {}
        for j, row in enumerate(launches):
            groups.setdefault((row["track"], row["car"], row["cells"]), []).append(j)
        shown = sorted(j for group in groups.values() for j in group[: first or None])
        self.count = len(shown)
        self.on_a = np.array([launches[j]["track"] == "A" for j in shown])
        self.is_lap = np.array([launches[j]["score"] == "R" for j in shown])
        self.place = motion["place_mm"][shown]  # way on the route, mm
        self.position = motion["position_mm"][shown].astype(float)
        self.light = motion["light"][shown]
        home = self.is_lap[:, None] & (self.place >= 4204)  # back at the motor: stays lit like a car that is stuck
        self.light = np.where(home, np.maximum(self.light, 0.42), self.light)
        self.steps = len(motion["time_s"])
        rank = np.where(self.on_a, np.cumsum(self.on_a), np.cumsum(~self.on_a))
        self.in_turn = np.lexsort((self.on_a ^ (rank % 2 == 0), rank))  # neither track always covers the other
        self.lead_places, self.lead = self.lead_of_track_b(motion["time_s"], [launches[j] for j in shown])
        self.share_past_jump_3 = max(float((self.place[self.on_a].max(1) >= JUST_PAST_JUMP_3).mean()), 0.05)
        self.route = data.read_numbers("route.csv")
        curves = data.read_numbers("speed_curves.csv")
        self.curve_places, self.curve_speeds = curves[:, 0], curves[:, 1:].T[shown]
        self.typical = {}
        for track in "AB":
            run = data.typical_run(track)
            moving = np.r_[True, np.diff(run.way) > 1e-3]
            self.typical[track] = run.way[moving], run.speed[moving]

    def lead_of_track_b(self, seconds, launches):
        """How many ms earlier track B gets to each place. Compared are only runs with the same car and cells."""
        places = np.arange(0, BEND_END + 1, 2.0)
        arrival = 1000 * np.array([np.interp(places, way, seconds) for way in self.place])
        pairs = np.array([row["car"] + row["cells"] for row in launches])
        leads = [
            arrival[self.on_a & (pairs == pair)].mean(0) - arrival[~self.on_a & (pairs == pair)].mean(0)
            for pair in np.unique(pairs)
        ]
        return places, np.mean(leads, 0)

    def put_cars_into_lanes(self):
        """Track A on one half of the road, track B on the other, only to tell the lights apart.

        In the upper bend track B has the outer half. The other way round it looked as if track B were ahead because its
        way is shorter.
        """
        along = np.gradient(self.route[:, 1:4], axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        side = np.cross(along, self.route[:, 4:7])
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        for on_a, first, last in ((True, 1.5, 11.5), (False, -11.5, -1.5)):
            for k, j in enumerate(np.where(self.on_a == on_a)[0]):
                lane = first + (last - first) * ((k * 0.6180339 + 0.31) % 1)  # golden ratio: neighbours lie far apart
                here = [np.interp(self.place[j], self.route[:, 0], side[:, axis]) for axis in range(3)]
                self.position[j] += lane * np.stack(here, 1)

    def to_picture(self, points):
        """Places (mm) -> pixels and distance from the camera."""
        blender = np.stack([points[:, 0], -points[:, 2], points[:, 1]], 1) / 100
        blender = np.c_[blender, np.ones(len(points))]
        flat = blender @ self.picture_matrix.T
        x = (flat[:, 0] / flat[:, 3] * 0.5 + 0.5) * self.width
        y = (0.5 - flat[:, 1] / flat[:, 3] * 0.5) * self.height
        return np.stack([x, y], 1), -(blender @ self.camera_matrix.T)[:, 2]

    def speed_curve(self, j, places):
        """Speed of one launch: the typical curve of its track times the smooth ratio measured for this launch."""
        way, speed = self.typical["A" if self.on_a[j] else "B"]
        measured = self.curve_speeds[j] / np.interp(self.curve_places, way, speed)
        ratio = np.interp(places, self.curve_places, measured)
        first = self.curve_places[4]  # the first few places are too close to the rollers to be measured well
        ratio = np.where(places < first, ratio[np.argmax(places >= first)], ratio)
        return np.interp(np.maximum(places, 82), way, speed) * ratio

    def loss_along_the_route(self):
        places = np.arange(0, CHART_END, 2.0)
        loss = np.full(len(places), np.nan)
        for part in data.speed_loss().values():
            known = np.isfinite(part.loss)
            # the loss file counts its own way, up to 83 mm more than the route: look up the places on the route
            way = self.route[:, 0]
            apart = np.linalg.norm(part.position[known][:, None] - self.route[None, :, 1:4], axis=2)
            apart[np.abs(way - part.place[known][:, None]) > 150] = np.inf
            place, value = way[apart.argmin(1)], part.loss[known]
            here = (places >= place[0]) & (places <= place[-1])
            loss[here] = np.interp(places[here], place, value)
        return places, loss

    # ------------------------------------------------------------ chart

    def chart_x(self, place):
        return self.chart["left"] + np.asarray(place) / CHART_END * (self.chart["right"] - self.chart["left"])

    def chart_y(self, speed):
        return self.chart["bottom"] - np.asarray(speed) / CHART_TOP * (self.chart["bottom"] - self.chart["top"])

    def draw_speed_curves(self):
        """Every curve once as a list of pixels, so that a picture can show them up to where the cars are."""
        line_width = max(1, round(2 * self.scale))
        places = np.arange(82, 2355, 6.0)
        columns, rows, cover, owner = [], [], [], []
        for j in range(self.count):
            canvas = np.zeros((self.height, int(self.chart["right"]) + 8), np.uint8)
            points = np.stack([self.chart_x(places), self.chart_y(self.speed_curve(j, places))], 1)
            eighths = np.round(points * 8).astype(np.int32)  # OpenCV takes parts of a pixel as whole numbers
            cv2.polylines(canvas, [eighths], False, 255, line_width, cv2.LINE_AA, 3)
            y, x = np.nonzero(canvas)
            columns.append(x)
            rows.append(y)
            cover.append(canvas[y, x].astype(np.float32) / 255)
            owner.append(np.full(len(x), j))
        self.curve_pixels = [np.concatenate(part) for part in (columns, rows, cover, owner)]
        self.dot_places = np.arange(0, 2364, 6.0)
        self.dot_speeds = np.array([self.speed_curve(j, self.dot_places) for j in range(self.count)])

    def add_curves(self, picture, step):
        columns, rows, cover, owner = self.curve_pixels
        reached = self.chart_x(np.minimum(self.place[:, step], 2354.0))
        drawn = columns <= reached[owner]
        lines_a, lines_b = np.zeros((2, self.height, self.width), np.float32)
        for layer, group in ((lines_a, self.on_a), (lines_b, ~self.on_a)):
            use = drawn & group[owner]
            np.add.at(layer, (rows[use], columns[use]), cover[use] * 0.20)
        both = lines_a + lines_b
        share = (lines_a / np.maximum(both, 1e-6))[..., None]  # where lines cross, both tracks count the same
        cover = (1 - np.exp(-both * 1.5))[..., None]
        colour = screen_colour(LINE_A) * share + screen_colour(LINE_B) * (1 - share)
        return picture * (1 - cover) + colour * cover

    def add_heat_bar(self, draw, step):
        top, bottom = self.chart["bottom"] + 10 * self.scale, self.chart["bottom"] + 34 * self.scale
        for place in np.arange(0, CHART_END, 4.0):
            loss = self.heat_loss[int(place / 2)]
            colour = np.array([34, 37, 42.0])
            glow = self.glow_at(step, place if place < 2400 else None)
            if np.isfinite(loss) and glow > 0:
                hot = np.clip(data.heat_colour(np.array([data.heat_share(loss)]))[0], 0, 1) ** (1 / 2.2) * 255
                colour = colour * (1 - glow) + hot * glow
            box = [float(self.chart_x(place)), top, float(self.chart_x(place + 4)), bottom]
            draw.rectangle(box, fill=tuple(int(v) for v in colour))

    def add_axes(self, draw, step):
        chart, k = self.chart, self.scale
        for speed in range(5):
            y = float(self.chart_y(speed))
            right = float(self.chart_x(2363)) if speed else chart["right"]
            shade = (255, 255, 255, 26 if speed else 90)
            draw.line([(chart["left"], y), (right, y)], fill=shade, width=max(1, int(1.5 * k)))
            draw.text((chart["left"] - 14 * k, y), str(speed), font=self.font(32), fill=style.MUTED, anchor="rm")
        for place, name in ((225, "ramp"), (980, "loop"), (1925, "upper bend"), (2475, "jump 3")):
            colour = style.INK if name in ("upper bend", "jump 3") else style.MUTED
            spot = (float(self.chart_x(place)), chart["bottom"] + 72 * k)
            draw.text(spot, name, font=self.font(33), fill=colour, anchor="ms")
        if self.place[:, step].mean() > BEND_BEGIN:
            self.write(draw, 594, 640, "landing of jump 2 eats 0.7", 33, style.MUTED, anchor="rs")
        for j in self.in_turn:  # a dot at the head of every curve
            place = self.place[j, step]
            if 84 < place < 2352:
                x = float(self.chart_x(place))
                y = float(self.chart_y(np.interp(place, self.dot_places, self.dot_speeds[j])))
                r = 4.5 * k
                draw.ellipse([x - r, y - r, x + r, y + r], fill=LINE_A if self.on_a[j] else LINE_B)

    # ------------------------------------------------------------ lights

    def glow_at(self, step, place):
        """0 to 1: how many of the runs on track A have passed a place. None: just past jump 3."""
        if place is None:  # few get there at all, so count only those
            share = float((self.place[self.on_a, step] >= JUST_PAST_JUMP_3).mean()) / self.share_past_jump_3
        else:
            share = float((self.place[self.on_a, step] >= place).mean())
        return float(data.smooth_step(share))

    def add_spot(self, light, x, y, colour, size, strength):
        """A soft round spot of light."""
        reach = int(np.ceil(3.2 * size))
        columns = np.arange(int(np.floor(x)) - reach, int(np.floor(x)) + reach + 2)
        rows = np.arange(int(np.floor(y)) - reach, int(np.floor(y)) + reach + 2)
        columns = columns[(columns >= 0) & (columns < self.width)]
        rows = rows[(rows >= 0) & (rows < self.height)]
        if not len(columns) or not len(rows):
            return
        shape = np.exp(-0.5 * ((rows - y) / size) ** 2)[:, None] * np.exp(-0.5 * ((columns - x) / size) ** 2)[None]
        light[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1] += (strength * shape)[..., None] * colour

    def seen_share(self, x, y, distance, place):
        """How much of a light is seen: all of it on the open road, most of it close behind a part of the toy, almost
        nothing far behind one. Only the dark tower at the end of the upper bend hides none, however far away it is: the
        front of the field passes behind it, and when these lights were darker, it looked as if orange caught up.
        10 mm of play, so that the road hides none."""
        x, y = int(x), int(y)
        if not (0 <= x < self.width and 0 <= y < self.height and self.depth[y, x] > 0):
            return 1.0
        behind = distance - self.depth[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2].min()  # 1 is 100 mm
        first, last = BEHIND_THE_TOWER
        far = 2.70 if first < place < last else 0.60
        return 1.0 if behind < 0.10 else 0.85 if behind < far else 0.02

    def add_lights(self, light, start, end):
        """All cars on their way from start to end (seconds), as short streaks of 14 spots."""
        spots = np.linspace(0, 1, 15)[1:] if end > start else [1.0]
        for j in range(self.count):
            colour = linear(LIGHT_A if self.on_a[j] else LIGHT_B)
            for share in spots:
                step = (start + (end - start) * share) * STEPS_PER_SECOND
                step = min(max(step, 0), self.steps - 1.001)
                a, f = int(step), step - int(step)
                brightness = self.light[j][a] * (1 - f) + self.light[j][a + 1] * f
                if brightness < 0.01:
                    continue
                x, y = self.pixel[j][a] * (1 - f) + self.pixel[j][a + 1] * f
                distance = self.distance[j][a] * (1 - f) + self.distance[j][a + 1] * f
                strength = brightness * self.seen_share(x, y, distance, self.place[j][a]) / len(spots)
                self.add_spot(light, x, y, colour, 7.5 * self.scale, 0.16 * strength)
                self.add_spot(light, x, y, colour * 0.8 + 0.2, 2.1 * self.scale, 2.2 * strength)

    def soften(self, light):
        """For the glow of the landing at jump 3. It loses five times more speed per centimetre than the bend.

        In its full strength it would hide the lights of the cars that end on it. So it is only a dim glow here. The bar
        below the chart and heat_map.py show the full strength.
        """
        peak = light.max()
        if peak <= 0:
            return light
        dimmed = light * np.array([1.0, 0.42, 0.78], np.float32) * min(1.0, 0.05 / peak)
        return cv2.GaussianBlur(dimmed, (0, 0), 6 * self.scale)

    # ------------------------------------------------------------ text

    def font(self, size, bold=False):
        return style.font(round(size * self.scale), bold)

    def write(self, draw, x, y, text, size, colour, bold=False, anchor="ls"):
        draw.text((x * self.scale, y * self.scale), text, font=self.font(size, bold), fill=colour, anchor=anchor)

    def add_title(self, draw, step, second):
        self.write(draw, 70, 104, "Who steals the speed?", 66, style.INK, bold=True)
        line = f"{self.count} launches at once, 7× slow motion. One light = one run."
        self.write(draw, 70, 158, line, 38, style.MUTED)
        self.write(draw, 70, 204, "Speeds fitted. After jump 3: real time, calculated.", 38, style.MUTED)
        finished = self.is_lap & (self.place[:, step] >= 4204)  # the whole route is 4.2 m long
        for y, colour, group, name in (
            (268, LINE_A, self.on_a, "track A"),
            (320, LINE_B, ~self.on_a, "track B"),
        ):
            text = f"{name}, {group.sum()} runs"
            laps = (finished & group).sum()
            draw.ellipse([v * self.scale for v in (72, y - 25, 96, y - 1)], fill=colour)
            if finished.any():  # not before the first car is back, a zero would look like a result
                text += ":"
                x = 112 + draw.textlength(text, font=self.font(38)) / self.scale + 12
                self.write(draw, x, y, f"{laps} full lap" + ("" if laps == 1 else "s"), 38, style.INK, bold=True)
            self.write(draw, 112, y, text, 38, style.INK)
        if not finished.any():
            self.write(draw, 560, 268, "Each color has its own lane,", 36, style.MUTED)
            self.write(draw, 560, 320, "only to tell them apart.", 36, style.MUTED)
        self.write(draw, 132, 382, "speed in m/s", 33, style.MUTED)
        note = "Brighter = more speed lost per cm (track A, car C2)"
        self.write(draw, 132, 901, note, 33, style.MUTED, anchor="lt")

    def add_lead(self, draw, step):
        """What happens where the middle of the field is: the lead of track B, then who gets past jump 3.

        The two lower corners of the picture stay free: there X puts the time and the button for the sound.
        """
        left = 965
        past = self.place[:, step] >= SAFELY_PAST
        if past.any():
            self.write(draw, left, 972, "Jump 3: end of the road for orange", 46, style.INK, bold=True)
            note = "Got past it:"
            numbers = [
                (f"{(past & self.on_a).sum()} orange", LINE_A),
                (f"{(past & ~self.on_a).sum()} blue", LINE_B),
            ]
        else:
            place = float(self.place[:, step].mean())
            words, note, sign = "Blue a whisker ahead", "Average lead:", ""
            lead, before = np.interp([min(place, BEND_END), BEND_BEGIN], self.lead_places, self.lead)
            if place >= BEND_BEGIN and lead - before >= 0.5:  # the gain begins a little later than the bend
                words, note = "Upper bend: blue gains time", "Average gain:"
                sign, lead = "+", lead - before
            if place > BEND_END:
                words = "And now jump 3 …"
            self.write(draw, left, 972, words, 50, style.INK, bold=True)
            numbers = [(f"{sign}{lead:.0f} ms", LINE_B)]
        self.write(draw, left, 1034, note, 38, style.MUTED)
        x = left + draw.textlength(note, font=self.font(38)) / self.scale + 14
        for number, colour in numbers:
            self.write(draw, x, 1034, number, 50, colour, bold=True)
            x += draw.textlength(number, font=self.font(50, True)) / self.scale + 28

    def add_end_card(self, draw):
        """Three places on the track get a name, and the speeds before and behind the upper bend stand in the chart."""
        k = self.scale
        speeds = [np.mean([np.interp(BEND_BEGIN, self.curve_places, curve) for curve in self.curve_speeds])]
        for group in (self.on_a, ~self.on_a):
            speeds.append(
                np.mean([np.interp(BEND_END, self.curve_places, curve) for curve in self.curve_speeds[group]])
            )
        gain = f"eats {speeds[0] - speeds[1]:.1f} m/s"
        past = self.place.max(1) >= SAFELY_PAST
        got_past = [f"{(past & group).sum()} of {group.sum()}" for group in (self.on_a, ~self.on_a)]
        for place, spot, start, name, *notes in (
            (1965, (770, 318), (1000, 380), "Upper bend", gain),
            (1290, (1602, 206), (1602, 206), "Loop", "eats 0.5 m/s"),
            (
                2418,
                (1235, 944),
                (1235, 944),
                "Jump 3",
                f"track A: {got_past[0]} get past",
                f"track B: {got_past[1]} get past",
            ),
        ):
            row = self.route[int(np.argmin(np.abs(self.route[:, 0] - place)))]
            x, y = self.to_picture((row[1:4] + 3 * row[4:7])[None])[0][0]  # 3 mm above the road
            line = [(start[0] * k, start[1] * k), (x, y)]
            draw.line(line, fill=(230, 230, 228), width=max(1, int(2.2 * k)))
            draw.ellipse([x - 6 * k, y - 6 * k, x + 6 * k, y + 6 * k], fill=(255, 255, 255))
            self.write(draw, spot[0] + 20, spot[1] + 4, name, 42, (242, 242, 240), bold=True)
            for i, note in enumerate(notes):
                self.write(draw, spot[0] + 20, spot[1] + 47 + 42 * i, note, 35, (190, 190, 186))
        # all finishers stand on one spot at the motor and look like a single light
        self.write(draw, 1700, 786, f"{self.is_lap.sum()} home", 35, LINE_B, bold=True)
        left, right, top = float(self.chart_x(BEND_BEGIN)), float(self.chart_x(2316)), self.chart["top"]
        # the steep step just left of the box is the hard landing after jump 2, it does not belong to the bend
        box = [left + 2 * k, top - 6 * k, right + 16 * k, self.chart["bottom"]]
        draw.rounded_rectangle(box, 8 * k, fill=(255, 255, 255, 16))
        rows = (
            ("in", f"{speeds[0]:.1f}", style.INK),
            ("out", f"{speeds[1]:.1f}", LINE_A),
            ("out", f"{speeds[2]:.1f}", LINE_B),
        )
        for i, (word, text, colour) in enumerate(rows):
            y = top + (44 + 50 * i) * k
            draw.text((left + 18 * k, y), word, font=self.font(36), fill=style.MUTED, anchor="ls")
            draw.text((left + 84 * k, y), text, font=self.font(40, True), fill=colour, anchor="ls")

    # ------------------------------------------------------------ one picture

    def draw(self, picture, light):
        """One finished picture. light: the lights of the cars with their afterglow."""
        second = real_second(picture)
        step = min(int(second * STEPS_PER_SECOND), self.steps - 1)
        sum_of_light = self.track.copy()
        strength = 0.62 if picture < LAP_END else 0.62 + 0.2 * float(data.smooth_step((picture - LAP_END) / 20))
        for about, layer in self.ribbons:
            past_jump_3 = about["part"] == "landing of jump 3"
            glow = self.glow_at(step, None if past_jump_3 else (about["from_mm"] + about["to_mm"]) / 2)
            if glow > 0:
                shine = layer * glow * strength
                sum_of_light += self.soften(shine) if past_jump_3 else shine
        canvas = (tone(sum_of_light + keep_colour(light)) * 255).astype(np.uint8).astype(np.float32)
        canvas = self.add_curves(canvas, step)
        image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image, "RGBA")
        self.add_heat_bar(draw, step)
        self.add_axes(draw, step)
        self.add_title(draw, step, second)
        gone = float(data.smooth_step((picture - LAP_END - 4) / 7))  # first the caption goes, then the labels come
        share = float(data.smooth_step((picture - LAP_END - 11) / 7))
        # The first caption comes in the loop. On the ramp before it both lanes lie on top of each other in the picture.
        shown = float(data.smooth_step((self.place[:, step].mean() - 620) / 150))
        if 0 < shown and gone < 1:
            without_lead = image.copy()
            self.add_lead(draw, step)
            image = Image.blend(without_lead, image, shown * (1 - gone))
            draw = ImageDraw.Draw(image, "RGBA")
        if share > 0:
            without_card = image.copy()
            self.add_end_card(draw)
            image = Image.blend(without_card, image, share)
        return np.asarray(image)


# ---------------------------------------------------------------- work in several processes

film = None  # one Film per process


def prepare(layer_folder, first):
    global film
    cv2.setNumThreads(1)
    film = Film(layer_folder, first)


def draw_batch(job):
    """Pictures that follow each other. The afterglow needs the lights of the ten pictures before the first one."""
    first, last, folder = job
    light = np.zeros((film.height, film.width, 3), np.float32)
    for picture in range(max(first - 10, 0), last + 1):
        light *= 0.55
        film.add_lights(light, real_second(picture - 1) if picture else 0, real_second(picture))
        if picture >= first:
            cv2.imwrite(str(folder / f"{picture:04d}.png"), film.draw(picture, light)[:, :, ::-1])
    return first, last


def batches(pictures, size=16):
    """Splits the picture numbers into stretches without holes, at most 16 long."""
    result = []
    for picture in sorted(set(pictures)):
        if result and picture == result[-1][1] + 1 and picture - result[-1][0] < size:
            result[-1][1] = picture
        else:
            result.append([picture, picture])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--layers", type=pathlib.Path, default=data.OUT / "all_launches_layers", help="from step 1")
    parser.add_argument(
        "--out", type=pathlib.Path, default=data.OUT / "all_launches_film", help="folder for the pictures"
    )
    parser.add_argument("--pictures", default="all", help="which pictures: all, 0-451 or 130,300,451")
    parser.add_argument(
        "--first", type=int, default=10, metavar="N", help="launches of each combination, 0: all of them"
    )
    parser.add_argument("--processes", type=int, default=4, help="each one needs about 1 GB of memory at 1920 px")
    chosen = parser.parse_args()
    if not (chosen.layers / "layers.json").exists():
        parser.error(f"no layers in {chosen.layers}, run all_launches_layers.py first")
    chosen.out.mkdir(parents=True, exist_ok=True)
    jobs = [(first, last, chosen.out) for first, last in batches(data.picture_numbers(chosen.pictures, COUNT))]
    # this kind of pool stops with an error if a process cannot start, the older one would try again for ever
    with ProcessPoolExecutor(min(chosen.processes, len(jobs)), None, prepare, (chosen.layers, chosen.first)) as pool:
        for first, last in pool.map(draw_batch, jobs):
            print(f"pictures {first} to {last}", flush=True)


if __name__ == "__main__":
    main()
