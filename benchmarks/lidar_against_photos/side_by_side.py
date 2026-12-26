# /// script
# requires-python = ">=3.11"
# dependencies = ["libigl>=2.6", "numpy>=2", "pillow>=11"]
# ///
"""Picture: LiDAR close-up, photo mesh and clean model of track A next to each other, in the same view.

    uv run benchmarks/lidar_against_photos/side_by_side.py [--turn 105] [--height 14] [--quick]

Input    lidar_closeup_A.glb, photo_mesh_A.glb and jfd12_track_and_car.glb from models/, scan_boxes.json
Output   out/benchmarks/lidar_against_photos/side_by_side.png, 1600 x 900 pixels
Time     10 to 60 seconds, with --quick 2 to 10 seconds

All three models are cut to the box that the LiDAR close-up covers, so they show the same part of the toy. They are
drawn as if made of grey clay: no colours, no photo textures. The light is the same for all three. The picture is
calculated by following rays with libigl, without a graphics chip.
"""

import argparse

import numpy as np

import charts
import meshes

WIDTH, HEIGHT = 1600, 900
PANEL = 510, 560  # pixels
PANELS = [  # file, title, line below the title
    ("lidar_closeup_A", "LiDAR close-up", "one short scan with a phone"),
    ("photo_mesh_A", "Photo mesh", "from 193 phone photos"),
    ("jfd12_track_and_car", "Clean model", "measured in the photos, with sharp edges"),
]
CENTRE = np.array([-100.0, 235.0, -89.0])  # this place is in the middle of each panel
SCALE = 0.98  # mm per pixel

CLAY = np.array([0.62, 0.60, 0.57])
SKY_LIGHT, SUN_LIGHT = np.array([0.30, 0.33, 0.40]), np.array([1.05, 0.98, 0.88])
EDGE_LIGHT = np.array([0.10, 0.13, 0.20])
SHADE_REACH = 70.0  # mm: corners and holes get darker if something is nearer than this


class RayCaster:
    """Finds the first triangle that a ray meets, and the direction in which the surface faces there."""

    def __init__(self, mesh):
        import igl

        self.points, self.triangles = np.asfortranarray(mesh.points), np.asfortranarray(mesh.triangles)
        self.tree = igl.AABB()
        self.tree.init(self.points, self.triangles)
        corners = mesh.points[mesh.triangles]
        flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
        # round shapes look round, but edges of more than 40 degrees stay sharp
        places, number = np.unique(np.round(mesh.points, 3), axis=0, return_inverse=True)
        joined = np.asfortranarray(number.reshape(-1)[mesh.triangles].astype(np.int64))
        self.smooth = igl.per_corner_normals(np.asfortranarray(places), joined, 40.0).reshape(-1, 3, 3)

    def first_hit(self, start, direction):
        """Number of the triangle (-1: none), distance, and place on the triangle."""
        start, direction = np.asfortranarray(start), np.asfortranarray(direction)
        triangle, distance, place = self.tree.intersect_ray_first(self.points, self.triangles, start, direction)
        return triangle, distance, place

    def is_blocked(self, start, direction, reach=np.inf):
        """0 if nothing is in the way, else up to 1; things far away count less."""
        triangle, distance, _ = self.first_hit(start, direction)
        near = (triangle >= 0) & (distance < reach)
        return np.where(near, 1 - 0.5 * distance / reach, 0.0)


def box_limits(start, direction):
    """Where rays enter and leave the box of the LiDAR close-up; the entry is infinite if they miss it."""
    low, high = meshes.scan_limits("A")
    turned_start = meshes.scan_axes("A")(start)
    turned = meshes.scan_axes("A")(start + direction) - turned_start
    turned = np.where(np.abs(turned) < 1e-9, 1e-9, turned)
    walls = np.stack([(low - turned_start) / turned, (high - turned_start) / turned])
    entry, leaving = walls.min(0).max(1), walls.max(0).min(1)
    return np.where(entry < leaving, entry, np.inf), leaving


def view(turn, height):
    """Unit vectors to the right, up and to the viewer, from two angles in degrees."""
    turn, height = np.radians([turn, height])
    to_viewer = np.array([np.cos(height) * np.sin(turn), np.sin(height), np.cos(height) * np.cos(turn)])
    right = np.array([np.cos(turn), 0, -np.sin(turn)])
    return right, np.cross(to_viewer, right), to_viewer


def draw(caster, turn, height, samples, panel=PANEL, centre=CENTRE, scale=SCALE, seed=0):
    """One panel as numbers from 0 to 1. Each pixel is the mean of samples x samples rays.

    caster: RayCaster of the model; panel, centre, scale: like the constants above
    """
    dice = np.random.default_rng(seed)
    right, up, to_viewer = view(turn, height)
    columns = (np.arange(panel[0] * samples) + 0.5) / samples - panel[0] / 2
    rows = panel[1] / 2 - (np.arange(panel[1] * samples) + 0.5) / samples
    across, upward = (grid.ravel()[:, None] * scale for grid in np.meshgrid(columns, rows))
    start = centre + across * right + upward * up + 1500 * to_viewer
    direction = np.broadcast_to(-to_viewer, start.shape)

    entry, leaving = box_limits(start, direction)
    number = np.flatnonzero(np.isfinite(entry))
    start = start[number] + direction[number] * entry[number][:, None]
    triangle, distance, place = caster.first_hit(start, direction[number])
    hit = (triangle >= 0) & (distance < (leaving - entry)[number])
    number, triangle, place = number[hit], triangle[hit], place[hit]
    where = start[hit] - to_viewer * distance[hit][:, None]

    # both normals look to the viewer; the smooth one gives the light, the flat one the start of the next rays
    share = np.column_stack([1 - place.sum(1), place])
    smooth = (caster.smooth[triangle] * share[:, :, None]).sum(1)
    smooth /= np.linalg.norm(smooth, axis=1, keepdims=True) + 1e-9
    flat = caster.flat[triangle]
    flat = np.where((flat @ to_viewer < 0)[:, None], -flat, flat)
    smooth = np.where(((smooth * flat).sum(1) < 0)[:, None], -smooth, smooth)
    where = where + 0.4 * flat

    def random_directions():
        ball = dice.normal(size=where.shape)
        return ball / np.linalg.norm(ball, axis=1, keepdims=True)

    sky = np.ones(len(where))
    sun = np.zeros(len(where))
    to_sun = 0.35 * to_viewer + 0.75 * up - 0.55 * right
    to_sun /= np.linalg.norm(to_sun)
    tries = 6
    for _ in range(tries):
        sky -= caster.is_blocked(where, flat + 0.999 * random_directions(), SHADE_REACH) / tries
        ray = to_sun + 0.07 * dice.normal(size=where.shape)
        sun += (caster.first_hit(where, ray)[0] < 0) / tries
    from_behind = np.clip(smooth @ (0.8 * right + 0.3 * up - 0.2 * to_viewer), 0, 1)
    light = sky[:, None] * SKY_LIGHT + (np.clip(smooth @ to_sun, 0, 1) * sun)[:, None] * SUN_LIGHT
    light += (from_behind * sky)[:, None] * EDGE_LIGHT

    background = np.array([int(charts.BACKGROUND[i : i + 2], 16) / 255 for i in (1, 3, 5)]) ** 2.2
    colour = np.tile(background, (len(across), 1))
    colour[number] = CLAY * light
    colour = colour.reshape(panel[1], samples, panel[0], samples, 3).mean((1, 3))
    return np.clip(colour, 0, 1) ** (1 / 2.2)


def font(size, bold=False):
    """Helvetica Neue, which comes with macOS, or a similar font on other systems."""
    from PIL import ImageFont

    files = [("/System/Library/Fonts/HelveticaNeue.ttc", int(bold))]
    files += [(name, 0) for name in (("LiberationSans-Bold.ttf", "arialbd.ttf") if bold else ("arial.ttf",))]
    for file, face in files:
        try:
            return ImageFont.truetype(file, size, index=face)
        except OSError:
            continue
    return ImageFont.load_default(size)


def main():
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--turn", type=float, default=105, help="from which side to look, degrees")
    parser.add_argument("--height", type=float, default=14, help="how far from above to look, degrees")
    parser.add_argument("--quick", action="store_true", help="rough picture for a first look")
    options = parser.parse_args()

    page = Image.new("RGB", (WIDTH, HEIGHT), charts.BACKGROUND)
    pen = ImageDraw.Draw(page)
    pen.text((48, 38), "The same part of the same toy", charts.INK, font(44, bold=True))
    pen.text((48, 98), "Track A, cut to the box that the LiDAR close-up covers.", charts.MUTED, font(26))
    for index, (file, title, line) in enumerate(PANELS):
        left = 48 + index * 518
        caster = RayCaster(meshes.load(file))
        panel = draw(caster, options.turn, options.height, samples=1 if options.quick else 3)
        page.paste(Image.fromarray((panel * 255).round().astype(np.uint8)), (left - 8, 170))
        pen.text((left, 772), title, charts.INK, font(30, bold=True))
        pen.text((left, 814), line, charts.MUTED, font(23))
        print("drawn:", title)
    end = WIDTH - 48
    pen.line([end - 100 / SCALE, 116, end, 116], charts.MUTED, 3)
    pen.text((end, 104), "100 mm", charts.MUTED, font(23), anchor="rs")
    meshes.OUT.mkdir(parents=True, exist_ok=True)
    page.save(meshes.OUT / "side_by_side.png")
    print("written:", (meshes.OUT / "side_by_side.png").relative_to(meshes.REPO))


if __name__ == "__main__":
    main()
