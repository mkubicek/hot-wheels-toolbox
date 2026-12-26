"""Shared Blender helpers: model, colours, light and camera. Not a script of its own, the Blender scripts import it.

Two frames are in use:
    model     millimetres, y points up (the data files)
    Blender   1 unit = 100 mm, z points up; the model's (x, y, z) becomes (x, -z, y) / 100
"""

import argparse
import json
import math
import pathlib
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

import render_data as data

# ---------------------------------------------------------------- start


def options(description, folder, width, samples, film=True):
    """The options that all Blender scripts here share. film: more than one picture, so the user may choose some."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    if film:
        parser.add_argument("--pictures", default="all", help="which pictures: all, 0-239 or 0,60,120")
    parser.add_argument("--width", type=int, default=width, help="width in pixels, the height follows from it")
    parser.add_argument(
        "--samples", type=int, default=samples, help="light samples per pixel, more is cleaner and slower"
    )
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT / folder, help="folder for the pictures")
    return parser


def read_options(parser):
    """Reads the options and makes the output folder. Blender hands over everything that stands behind "--"."""
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    chosen = parser.parse_args(own)
    chosen.out = chosen.out.resolve()
    chosen.out.mkdir(parents=True, exist_ok=True)
    return chosen


def start(width, samples, noise=0.02, bounces=6):
    """An empty scene with the settings all pictures share. Returns the scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = width * 9 // 16
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    cycles = scene.cycles
    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = noise
    cycles.max_bounces = bounces
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.denoising_use_gpu = True
    cycles.device = "GPU" if use_graphics_chip() else "CPU"
    return scene


def use_graphics_chip():
    """Switches on the graphics chip for Cycles. False if Blender knows none. Tested with Metal only."""
    settings = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            settings.compute_device_type = kind
        except TypeError:  # this kind is not known on this computer
            continue
        settings.get_devices()
        if any(device.type == kind for device in settings.devices):
            for device in settings.devices:
                device.use = device.type == kind
            return True
    return False


def render(path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("picture", pathlib.Path(path).name, flush=True)


# ---------------------------------------------------------------- frames


def to_blender(points):
    """places: model (mm, y up) -> Blender (1 unit = 100 mm, z up)"""
    p = np.asarray(points, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) / 100


def turn_to_blender(directions):
    """directions: only the axes change, not the length"""
    return to_blender(directions) * 100


# ---------------------------------------------------------------- colours


def principled(material):
    """The node that holds the look of a plain material."""
    return material.node_tree.nodes["Principled BSDF"]


def new_material(name):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    return material


# Clear plastic of the car: tint of what is seen through one surface, how much of the solid colour is seen straight on
# and at the outline, how brightly it glows
CLEAR_PLASTIC = {
    "car_clear": ((1.0, 0.72, 0.24), 0.05, 0.95, 0.9),
    "car_wheel": ((0.90, 0.78, 0.28), 0.45, 0.95, 0.05),
}


def clear_plastic(name, colour, tint, straight, outline, glow):
    """Clear plastic that stays bright on a dark background.

    Straight on you look through it and see what is inside, tinted. Close to the outline it becomes solid and glows, as
    the edges of real clear plastic do. A thin mirror layer on top gives the sharp highlights. Light goes straight
    through, it is not bent: that needs no extra bounces and gives no noise. Every wall has two surfaces, so a ray
    passes at least two of them."""
    material = new_material(name)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    solid = principled(material)
    solid.inputs["Base Color"].default_value = (*colour, 1)
    solid.inputs["Roughness"].default_value = 0.3
    solid.inputs["Emission Color"].default_value = (*colour, 1)
    solid.inputs["Emission Strength"].default_value = glow
    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.inputs["Color"].default_value = (*tint, 1)
    facing = nodes.new("ShaderNodeLayerWeight")
    facing.inputs["Blend"].default_value = 0.25
    steep = nodes.new("ShaderNodeMath")
    steep.operation = "POWER"
    steep.inputs[1].default_value = 2.3
    cover = nodes.new("ShaderNodeMapRange")
    cover.inputs["To Min"].default_value = straight
    cover.inputs["To Max"].default_value = outline
    body = nodes.new("ShaderNodeMixShader")
    links.new(facing.outputs["Facing"], steep.inputs[0])
    links.new(steep.outputs["Value"], cover.inputs["Value"])
    links.new(cover.outputs["Result"], body.inputs["Fac"])
    links.new(clear.outputs["BSDF"], body.inputs[1])
    links.new(solid.outputs["BSDF"], body.inputs[2])
    mirror = nodes.new("ShaderNodeBsdfGlossy")
    mirror.inputs["Roughness"].default_value = 0.05
    share = nodes.new("ShaderNodeMapRange")
    share.inputs["To Min"].default_value = 0.04
    share.inputs["To Max"].default_value = 0.45
    whole = nodes.new("ShaderNodeMixShader")
    links.new(steep.outputs["Value"], share.inputs["Value"])
    links.new(share.outputs["Result"], whole.inputs["Fac"])
    links.new(body.outputs["Shader"], whole.inputs[1])
    links.new(mirror.outputs["BSDF"], whole.inputs[2])
    links.new(whole.outputs["Shader"], nodes["Material Output"].inputs["Surface"])
    return material


def plastic(name, look):
    """Material for one colour of the model. look: linear colour, metal, roughness."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    colour, metal, roughness = look
    if name in CLEAR_PLASTIC:
        return clear_plastic(name, colour, *CLEAR_PLASTIC[name])
    # clear layer on top: none on metal and print, strong on shiny plastic, a little on all other plastic
    printed = name.startswith("car_print") or name == "car_wheel_line"
    coat = 0.0 if metal or printed else 0.5 if roughness <= 0.2 else 0.25
    material = new_material(name)
    values = principled(material).inputs
    values["Base Color"].default_value = (*colour, 1)
    values["Roughness"].default_value = roughness
    values["Metallic"].default_value = metal
    values["Coat Weight"].default_value = coat
    values["Coat Roughness"].default_value = 0.12
    if printed:  # thin matt ink: black stays black under a bright lamp
        values["Specular IOR Level"].default_value = 0.15
    return material


def linear(hex_colour):
    """'#rrggbb' as seen on the screen -> linear light, which Blender calculates with"""
    c = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return [float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)]


def paint_dark(colour, roughness):
    """The whole toy in one dark grey, so that only the ribbon and the lights catch the eye."""
    for material in bpy.data.materials:
        values = principled(material).inputs
        values["Base Color"].default_value = (*colour, 1)
        values["Roughness"].default_value = roughness


# ---------------------------------------------------------------- shapes


def add_object(name, content=None, parent=None):
    """New object in the scene. Without content it is an empty: a frame that other objects hang on."""
    thing = bpy.data.objects.new(name, content)
    bpy.context.scene.collection.objects.link(thing)
    thing.parent = parent
    return thing


def add_mesh(name, points, triangles, material=None, normals=None, parent=None):
    """New mesh object. Points and normals are given in Blender's frame."""
    mesh = bpy.data.meshes.new(name)
    corners = np.asarray(triangles, np.int32)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    mesh.loops.add(corners.size)
    mesh.loops.foreach_set("vertex_index", corners.ravel())
    mesh.polygons.add(len(corners))
    mesh.polygons.foreach_set("loop_start", np.arange(0, corners.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(corners), 3, np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    if normals is not None:
        mesh.shade_smooth()
        mesh.normals_split_custom_set_from_vertices(np.asarray(normals, float))
    if material:
        mesh.materials.append(material)
    return add_object(name, mesh, parent)


def add_track(pieces):
    """The track with its motor wheels, everything that does not belong to the car."""
    for piece in pieces:
        if piece.part.startswith("car"):
            continue
        points = to_blender(piece.points + piece.pivot)
        normals = turn_to_blender(piece.normals)
        add_mesh(f"{piece.part}_{piece.colour}", points, piece.triangles, plastic(piece.colour, piece.look), normals)


def add_car(pieces, change=lambda material: material):
    """The car. Returns (car, wheels): empties; move the car with place_car, turn a wheel about its own y axis.

    The car's origin lies on the road in the middle between the axles.
    change: function that may alter every material of the car.
    """
    car = add_object("car")
    wheels = {}
    materials = {}
    for number, piece in enumerate(piece for piece in pieces if piece.part.startswith("car")):
        if piece.colour not in materials:
            materials[piece.colour] = change(plastic(piece.colour, piece.look))
        parent = car
        if "wheel" in piece.part:
            if piece.part not in wheels:
                wheels[piece.part] = add_object(piece.part, parent=car)
                wheels[piece.part].location = to_blender(piece.pivot)
            parent = wheels[piece.part]
        points = to_blender(piece.points)
        normals = turn_to_blender(piece.normals)
        add_mesh(f"car_piece_{number}", points, piece.triangles, materials[piece.colour], normals, parent)
    return car, list(wheels.values())


def place_car(car, position, forward, up):
    """Puts a car on a place of the model, with its nose along forward and its roof along up."""
    forward = np.array(forward, float)
    forward /= np.linalg.norm(forward)
    up = np.array(up, float)
    up -= forward * (up @ forward)  # exactly square to forward
    up /= np.linalg.norm(up)
    x = turn_to_blender(forward)
    y = -turn_to_blender(np.cross(forward, up))
    z = turn_to_blender(up)
    p = to_blender(position)
    car.matrix_world = Matrix(
        ((x[0], y[0], z[0], p[0]), (x[1], y[1], z[1], p[1]), (x[2], y[2], z[2], p[2]), (0, 0, 0, 1))
    )


def add_floor(hex_colour, roughness, height, size=80):
    """A square floor; height in Blender units (the table top of the model is at 0.205)."""
    mesh = bpy.data.meshes.new("floor")
    corners = [(-size, -size, height), (size, -size, height), (size, size, height), (-size, size, height)]
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    material = plastic("floor", (linear(hex_colour), 0, roughness))
    principled(material).inputs["Coat Weight"].default_value = 0
    mesh.materials.append(material)
    return add_object("floor", mesh)


# ---------------------------------------------------------------- the ribbon that glows where speed is lost


def ribbon_material():
    """Shines in the colour and with the strength that are stored at the corner points of the ribbon."""
    material = new_material("ribbon")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shine = nodes.new("ShaderNodeEmission")
    colour = nodes.new("ShaderNodeAttribute")
    colour.attribute_name = "colour"
    strength = nodes.new("ShaderNodeAttribute")
    strength.attribute_name = "strength"
    links.new(colour.outputs["Color"], shine.inputs["Color"])
    links.new(strength.outputs["Fac"], shine.inputs["Strength"])
    links.new(shine.outputs[0], nodes["Material Output"].inputs["Surface"])
    return material


def add_ribbon(name, position, side, up, loss, material):
    """A ribbon 25 mm wide and 1.6 mm above the road, coloured by the loss of speed at each place."""
    across = np.linspace(-12.5, 12.5, 5)
    points = position[:, None] + side[:, None] * across[None, :, None] + up[:, None] * 1.6
    triangles = []
    for row in range(len(position) - 1):
        for column in range(4):
            corner = row * 5 + column
            triangles += [[corner, corner + 1, corner + 6], [corner, corner + 6, corner + 5]]
    ribbon = add_mesh(name, to_blender(points.reshape(-1, 3)), triangles, material)
    share = data.heat_share(loss)
    colours = np.repeat(np.c_[data.heat_colour(share), np.ones(len(share))], 5, 0)
    strengths = np.repeat(0.5 + 5.5 * share**2, 5)
    attributes = ribbon.data.color_attributes.new("colour", "FLOAT_COLOR", "POINT")
    attributes.data.foreach_set("color", colours.astype(np.float32).ravel())
    attributes = ribbon.data.attributes.new("strength", "FLOAT", "POINT")
    attributes.data.foreach_set("value", strengths.astype(np.float32))
    return ribbon


def ribbon_parts():
    """The parts of the route where the loss is known: {name: places, directions and loss}."""
    parts = data.speed_loss()
    for part in parts.values():
        known = np.isfinite(part.loss)
        for key in vars(part):
            setattr(part, key, getattr(part, key)[known])
    return parts


# ---------------------------------------------------------------- light and camera


def add_light(place, target, size, power, colour):
    """A square lamp; places in mm of the model, size in Blender units, power in watts."""
    lamp = bpy.data.lights.new("lamp", "AREA")
    lamp.size = size
    lamp.energy = power
    lamp.color = colour
    light = add_object("lamp", lamp)
    here, there = Vector(to_blender(place)), Vector(to_blender(target))
    light.location = here
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = (there - here).to_track_quat("-Z", "Y")
    return light


def set_background(colour, strength):
    """Even light from all sides."""
    world = bpy.data.worlds.new("background")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (*colour, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = strength
    return world


def add_camera():
    lens = bpy.data.cameras.new("camera")
    lens.clip_start = 0.01
    lens.clip_end = 500
    camera = add_object("camera", lens)
    camera.rotation_mode = "QUATERNION"
    bpy.context.scene.camera = camera
    return camera


def aim_camera(camera, eye, target, lens, focus=None, f_stop=None):
    """Camera at eye looking at target (mm of the model). With an f-stop, things far from focus get blurred."""
    here, there = Vector(to_blender(eye)), Vector(to_blender(target))
    camera.location = here
    camera.rotation_quaternion = (there - here).to_track_quat("-Z", "Y")
    camera.data.lens = lens
    if f_stop:
        camera.data.dof.use_dof = True
        camera.data.dof.aperture_fstop = f_stop
        camera.data.dof.focus_distance = (Vector(to_blender(focus)) - here).length


def from_angles(target, distance, turn, height):
    """Place on a ball around target; turn and height are angles in degrees. mm of the model."""
    a, e = math.radians(turn), math.radians(height)
    direction = np.array([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)])
    return np.asarray(target, float) + distance * direction


def in_picture(place):
    """Where a place of the model lies in the picture, in pixels from the upper left corner."""
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    view = world_to_camera_view(scene, scene.camera, Vector(to_blender(place)))
    return view.x * scene.render.resolution_x, (1 - view.y) * scene.render.resolution_y


# ---------------------------------------------------------------- for check_wheels.py


def wheel_rings(car, wheels, places=None):
    """Where three rings on the outer face of every wheel lie in the picture, in pixels.

    places: where the wheels sit on the car, if they do not hang on it.

    check_wheels.py follows the brightness along these rings from picture to picture.
    """
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    camera = scene.camera
    eye = camera.matrix_world.translation
    axes = car.matrix_world.to_3x3()
    forward, side, up = ((axes @ Vector(axis)).normalized() for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    rings = []
    for wheel, place in zip(wheels, places or [wheel.location for wheel in wheels]):
        centre = car.matrix_world @ place
        near_side = 1 if (eye - centre).dot(side) > 0 else -1
        points = []
        for radius in (0.030, 0.038, 0.046):  # Blender units: 3.0, 3.8 and 4.6 mm, the wheel itself has 6.3 mm
            for step in range(180):
                angle = 2 * np.pi * step / 180
                spoke = (forward * float(np.cos(angle)) + up * float(np.sin(angle))) * radius
                view = world_to_camera_view(scene, camera, centre + spoke + side * near_side * 0.018)
                points.append((view.x * scene.render.resolution_x, (1 - view.y) * scene.render.resolution_y))
        rings.append(dict(wheel=wheel.name, distance=(eye - centre).length, points=points))
    return rings


def write_wheel_points(folder, pictures):
    """pictures: [{picture: number, wheels: what wheel_rings returns}]"""
    result = dict(width=bpy.context.scene.render.resolution_x, pictures=pictures)
    (folder / "wheel_points.json").write_text(json.dumps(result))
    print("wheel_points.json:", len(pictures), "pictures")
