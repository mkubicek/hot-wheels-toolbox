"""Film: how 200 photos become one 3D model. First the photos as small pyramids, then their points, then the model.

    JFD12_PRIVATE=<folder> blender -b --factory-startup -P code/render/reconstruction.py -- --pictures 120 --width 640

NEEDS PRIVATE DATA from the photo reconstruction of track A, two files:
    point_cloud_A.npz        X: points in mm (n x 3), col: their colours from 0 to 255 (n x 3)
    camera_positions_A.npz   C: where the camera stood for each photo in mm (n x 3), R: its directions (n x 3 x 3)
They are not in this repository, because the point cloud shows parts of a room.

Input    the two files, models/jfd12_track_and_car.glb, data/render/typical_run_A.csv
Output   out/render/reconstruction/0000.png to 0269.png, 30 pictures per second
Time     finished film (1280 px, 24 samples): about 2 s per picture on an Apple M3 Max

Points and places of the cameras are measured. How the points fly from the photos to their place is only a drawing.

With --hold it draws 80 other pictures instead, step 1 of 2 for the scene in lines_of_sight.py. All points and all
pyramids stand still, the model is hidden, and Blender's camera goes the same way as in pictures 128 to 158 of the film,
only slower. The pictures 0000.png to 0079.png go to out/render/reconstruction_hold/, together with views.json, which
says where this camera stands and where it looks. Finished pictures (1280 px, 28 samples): about 1 s each.
"""

import json
import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

COUNT = 270  # pictures of the whole film
PHOTOS_GO = 150  # from this picture on the pyramids vanish
MODEL_COMES = 158  # from this picture on the model grows from the table to the top, 62 pictures long
SHOWN_POINTS = 150000
LENS = 42  # mm, on a sensor 36 mm wide

HOLD_COUNT = 80  # pictures with --hold
HOLD_FROM, HOLD_TO = 128, 158  # pictures of the film; with --hold the camera only goes the way between them


# ---------------------------------------------------------------- the finished model, visible up to a height


def can_grow(material):
    """Makes a material invisible above a height, with a thin bright line just below it. Returns the height's node."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    place = nodes.new("ShaderNodeNewGeometry")
    axes = nodes.new("ShaderNodeSeparateXYZ")
    links.new(place.outputs["Position"], axes.inputs[0])
    height = nodes.new("ShaderNodeValue")
    below = nodes.new("ShaderNodeMath")
    below.operation = "SUBTRACT"
    links.new(height.outputs[0], below.inputs[0])
    links.new(axes.outputs["Z"], below.inputs[1])
    is_visible = nodes.new("ShaderNodeMath")
    is_visible.operation = "GREATER_THAN"
    is_visible.inputs[1].default_value = 0
    links.new(below.outputs[0], is_visible.inputs[0])
    is_line = nodes.new("ShaderNodeMath")
    is_line.operation = "LESS_THAN"
    is_line.inputs[1].default_value = 0.035  # 3.5 mm
    links.new(below.outputs[0], is_line.inputs[0])

    bright = nodes.new("ShaderNodeEmission")
    bright.inputs["Color"].default_value = (1, 0.93, 0.8, 1)
    bright.inputs["Strength"].default_value = 6
    invisible = nodes.new("ShaderNodeBsdfTransparent")
    plastic_or_line = nodes.new("ShaderNodeMixShader")
    links.new(is_line.outputs[0], plastic_or_line.inputs[0])
    links.new(stage.principled(material).outputs[0], plastic_or_line.inputs[1])
    links.new(bright.outputs[0], plastic_or_line.inputs[2])
    all_or_nothing = nodes.new("ShaderNodeMixShader")
    links.new(is_visible.outputs[0], all_or_nothing.inputs[0])
    links.new(invisible.outputs[0], all_or_nothing.inputs[1])
    links.new(plastic_or_line.outputs[0], all_or_nothing.inputs[2])
    links.new(all_or_nothing.outputs[0], nodes["Material Output"].inputs["Surface"])
    return height


# ---------------------------------------------------------------- the points


class Points:
    """Points that fly from a photo to their place on the toy. Drawn as small shining balls."""

    def __init__(self, cloud, camera_places, chance):
        chosen = chance.choice(len(cloud["X"]), SHOWN_POINTS, False)
        self.goal = cloud["X"].astype(float)[chosen]
        colours = cloud["col"][chosen] / 255.0
        linear = np.where(colours <= 0.04045, colours / 12.92, ((colours + 0.055) / 1.055) ** 2.4)
        photos = len(camera_places)
        photo = chance.integers(0, photos, SHOWN_POINTS)  # which photo a point comes from is not real
        self.origin = camera_places[photo]
        self.start = 14 + 86 * (photo / photos) + chance.random(SHOWN_POINTS) * 34
        self.duration = 26 + chance.random(SHOWN_POINTS) * 16
        self.detour = chance.normal(0, 45, (SHOWN_POINTS, 3))
        self.mesh = bpy.data.meshes.new("points")
        self.mesh.vertices.add(SHOWN_POINTS)
        shades = self.mesh.attributes.new("colour", "FLOAT_COLOR", "POINT")
        shades.data.foreach_set("color", np.c_[linear, np.ones(SHOWN_POINTS)].astype(np.float32).ravel())
        self.radius = self.mesh.attributes.new("radius", "FLOAT", "POINT")
        self.thing = stage.add_object("points", self.mesh)
        balls = self.thing.modifiers.new("balls", "NODES")
        balls.node_group = self.points_to_balls()

    @staticmethod
    def shining_material():
        material = stage.new_material("points")
        nodes, links = material.node_tree.nodes, material.node_tree.links
        colour = nodes.new("ShaderNodeAttribute")
        colour.attribute_name = "colour"
        shine = nodes.new("ShaderNodeEmission")
        shine.inputs["Strength"].default_value = 2.2
        links.new(colour.outputs["Color"], shine.inputs["Color"])
        links.new(shine.outputs[0], nodes["Material Output"].inputs["Surface"])
        return material

    def points_to_balls(self):
        group = bpy.data.node_groups.new("balls", "GeometryNodeTree")
        group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        first, last = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
        to_points = group.nodes.new("GeometryNodeMeshToPoints")
        radius = group.nodes.new("GeometryNodeInputNamedAttribute")
        radius.data_type = "FLOAT"
        radius.inputs["Name"].default_value = "radius"
        paint = group.nodes.new("GeometryNodeSetMaterial")
        paint.inputs["Material"].default_value = self.shining_material()
        group.links.new(first.outputs[0], to_points.inputs["Mesh"])
        number = [socket for socket in radius.outputs if socket.enabled][0]
        group.links.new(number, to_points.inputs["Radius"])
        group.links.new(to_points.outputs[0], paint.inputs[0])
        group.links.new(paint.outputs[0], last.inputs[0])
        return group

    def move(self, picture, model_height):
        """model_height: the finished model stands up to this height (mm), so the points below it go away."""
        way = data.smooth_step((picture - self.start) / self.duration)[:, None]
        places = self.origin * (1 - way) + self.goal * way + self.detour * (4 * way * (1 - way))
        radius = np.where(picture > self.start, 1.15 + 0.5 * way[:, 0], 0) * (places[:, 1] > model_height)
        self.mesh.vertices.foreach_set("co", stage.to_blender(places).astype(np.float32).ravel())
        self.radius.data.foreach_set("value", (radius / 100).astype(np.float32))
        self.mesh.update()
        self.thing.hide_render = bool(radius.max() <= 0)


# ---------------------------------------------------------------- the photos


class Photos:
    """One small pyramid of thin beams for every photo: tip = camera, base = the picture it took."""

    def __init__(self, places, directions):
        self.places = places
        self.count = len(places)
        half_width, half_height, depth = 0.49 * 62, 0.65 * 62, 62.0  # mm; upright phone pictures
        corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        corners = np.array([[0, 0, 0]] + [[a * half_width, b * half_height, depth] for a, b in corners])
        edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
        points, triangles, photo = [], [], []
        for j in range(self.count):
            for a, b in edges:
                first = len(points)
                points += [directions[j] @ point for point in self.beam(corners[a], corners[b])]
                photo += [j] * 6
                for k in range(3):
                    n = (k + 1) % 3
                    triangles += [(first + k, first + n, first + 3 + n), (first + k, first + 3 + n, first + 3 + k)]
        self.points, self.photo = np.array(points), np.array(photo)
        material = stage.new_material("photos")
        values = stage.principled(material).inputs
        values["Base Color"].default_value = (0, 0, 0, 1)
        values["Emission Color"].default_value = (1, 0.86, 0.66, 1)
        values["Emission Strength"].default_value = 1.5
        self.thing = stage.add_mesh("photos", stage.to_blender(self.points), triangles, material)

    @staticmethod
    def beam(start, end):
        """Six corner points of a thin beam with three sides."""
        along = (end - start) / np.linalg.norm(end - start)
        across = np.cross(along, [0.3, 0.8, 0.52])  # any direction that no edge follows
        across /= np.linalg.norm(across)
        third = np.cross(along, across)
        angles = 2 * np.pi / 3 * np.arange(3)
        return [p + 1.15 * (across * np.cos(a) + third * np.sin(a)) for p in (start, end) for a in angles]

    def show(self, picture):
        """The pyramids pop up one after the other and vanish in the same order."""
        order = np.arange(self.count) / self.count
        size = data.smooth_step((picture - 4 - 100 * order) / 7)
        size *= 1 - data.smooth_step((picture - PHOTOS_GO - 30 * order) / 14)
        points = self.points * size[self.photo][:, None] + self.places[self.photo]
        self.thing.data.vertices.foreach_set("co", stage.to_blender(points).astype(np.float32).ravel())
        self.thing.data.update()
        self.thing.hide_render = bool(size.max() <= 0)


def in_order(places):
    """Row by row (160 mm high), and in every row once round the toy."""
    angle = np.arctan2(places[:, 2] - 20, places[:, 0] + 40)
    return np.lexsort((angle, np.round(places[:, 1] / 160)))


# ---------------------------------------------------------------- light, camera, film


def light_the_stage():
    target = (-40, 250, 20)
    stage.add_floor("#1f2227", 0.95, 0.2, 400)
    stage.set_background((0.35, 0.45, 0.7), 0.03)
    stage.add_light((500, 1300, -700), target, 6, 1500, (1, 0.94, 0.86))
    stage.add_light((-1200, 700, 500), target, 7, 1100, (0.55, 0.72, 1))
    stage.add_light((900, 500, 900), target, 5, 500, (1, 0.7, 0.5))


def view(picture):
    """Where the camera stands and where it looks, in mm of the model."""
    x = float(data.smooth_step(picture / (COUNT - 1)))
    target = np.array([-30, 285 + 15 * x, 30])
    distance = 2950 - 1250 * float(data.smooth_step(picture / 235))
    return stage.from_angles(target, distance, 330 - 50 * x, 24 - 9 * x), target


def aim(camera, picture):
    stage.aim_camera(camera, *view(picture), lens=LENS)


def draw_hold(chosen, model, photos, points, camera):
    """The pictures of --hold: only the camera moves. Its places are written first, for all 80 pictures."""
    for thing in model:
        thing.hide_render = True
    photos.show(PHOTOS_GO)  # the last picture of the film with all pyramids in full size
    points.move(COUNT, model_height=-10)  # at the end of the film every point has arrived
    film_pictures = np.linspace(HOLD_FROM, HOLD_TO, HOLD_COUNT)
    views = {}
    for number, film_picture in enumerate(film_pictures):
        eye, target = view(film_picture)
        views[f"{number:04d}"] = dict(eye_mm=eye.tolist(), target_mm=target.tolist())
    about = dict(lens_mm=LENS, sensor_mm=camera.data.sensor_width, views=views)
    (chosen.out / "views.json").write_text(json.dumps(about, indent=1))
    for number in data.picture_numbers(chosen.pictures, HOLD_COUNT):
        aim(camera, film_pictures[number])
        stage.render(chosen.out / f"{number:04d}.png")


def main():
    parser = stage.options(__doc__.split("\n")[0], "reconstruction", width=1280, samples=24)
    text = "draw the 80 pictures for lines_of_sight.py instead: 28 samples, folder reconstruction_hold"
    parser.add_argument("--hold", action="store_true", help=text)
    hold = "--hold" in sys.argv
    if hold:
        parser.set_defaults(out=data.OUT / "reconstruction_hold", samples=28)
    chosen = stage.read_options(parser)
    if chosen.hold != hold:  # else --hol or a forgotten "--" would draw the wrong pictures
        parser.error("write --hold in full and behind the two dashes")
    if hold and max(data.picture_numbers(chosen.pictures, HOLD_COUNT)) >= HOLD_COUNT:
        parser.error(f"with --hold there are only the pictures 0 to {HOLD_COUNT - 1}")
    cloud = np.load(data.private_file("point_cloud_A", "points from the photos"))
    cameras = np.load(data.private_file("camera_positions_A", "places of the camera"))

    scene = stage.start(chosen.width, chosen.samples, noise=0.02, bounces=5)
    scene.cycles.transparent_max_bounces = 64
    pieces = data.clean_model()
    stage.add_track(pieces)
    car, _ = stage.add_car(pieces)
    start = data.moment(data.typical_run("A"), 0)
    stage.place_car(car, start.position, start.forward, start.up)
    model = [thing for thing in bpy.data.objects if thing.type == "MESH"]
    heights = [can_grow(material) for material in {thing.data.materials[0] for thing in model}]

    light_the_stage()
    order = in_order(cameras["C"])
    places, directions = cameras["C"][order], cameras["R"][order]
    points = Points(cloud, places, np.random.default_rng(3))
    photos = Photos(places, directions)
    camera = stage.add_camera()
    if hold:
        draw_hold(chosen, model, photos, points, camera)
        return

    for picture in data.picture_numbers(chosen.pictures, COUNT):
        model_height = -10.0  # mm, below the table: nothing to be seen
        if picture >= MODEL_COMES:
            model_height = 15 + 660 * float(data.smooth_step((picture - MODEL_COMES) / 62))
        for thing in model:
            thing.hide_render = picture < MODEL_COMES
        for height in heights:
            height.outputs[0].default_value = model_height / 100
        photos.show(picture)
        points.move(picture, model_height)
        aim(camera, picture)
        stage.render(chosen.out / f"{picture:04d}.png")


if __name__ == "__main__":
    main()
