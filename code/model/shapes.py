"""Building blocks for all six parts: boxes, plates with holes, tubes, skins over cross-sections, cuts, round edges.

Not a script of its own. The part files import it, and it works only inside Blender.

Units. All places handed to these functions are millimetres in the frame of track A: x and z lie in the table plane,
y points up, the table top is at y = 20.5. Inside Blender one unit is 100 mm and z points up. So the point (x, y, z)
of the toy becomes (x, -z, y) / 100 in Blender. to_blender() and from_blender() do that.

Words used in all part files:
    outline   closed line of points, the first point is not repeated at the end
    ring      an outline in space, one cross-section of a part
    skin      the surface over a row of rings that all have the same number of points
    right/up  sideways and upwards as seen by the driver of the toy car, in mm from the middle of the road
"""

import json
import math
import pathlib

import bmesh
import bpy
import numpy as np

SCALE = 0.01  # Blender units per millimetre
DATA = pathlib.Path(__file__).resolve().parent / "data"

# Colours as they look on the screen, read off the photos by eye.
COLOURS = {
    "orange": "#fb4a14",
    "orange_shade": "#bd340b",  # bottom of the closed pockets in the orange road
    "blue": "#45a9e8",
    "green": "#8fdc1c",
    "navy": "#1e3f96",
    "black": "#1b1c1f",
    "dark": "#2b2e35",
    "copper": "#c98046",
    "silver": "#c9ccd1",
    "car_clear": "#ff6612",  # the shell with its windows, one piece of clear plastic
    "car_inside": "#cdb04c",  # seats, dashboard and posts, seen through the shell
    "car_print_white": "#fbeee6",
    "car_print_black": "#17181a",
    "car_print_yellow": "#f5a81c",
    "car_chrome": "#eceef0",
    "car_yellow": "#a39437",  # metal base
    "car_shade": "#2c2714",  # its openings
    "car_wheel": "#9a870f",
    "car_wheel_deep": "#8a780e",  # bottom of the windows in the wheels
    "car_wheel_line": "#0b0b0d",
}
# how much of a metal it is, and how rough; everything else is plastic
METALS = {"copper": (0.9, 0.3), "silver": (0.9, 0.3), "car_chrome": (1.0, 0.06), "car_yellow": (0.7, 0.35)}


def read_data(name):
    """One of the files with measured numbers in the folder data/."""
    return json.loads((DATA / name).read_text(encoding="utf8"))


# ---------------------------------------------------------------- frames and vectors


def to_blender(points):
    """places on the toy (mm, y up) -> Blender (1 unit = 100 mm, z up)"""
    points = np.asarray(points, float).reshape(-1, 3)
    return np.c_[points[:, 0], -points[:, 2], points[:, 1]] * SCALE


def from_blender(vectors):
    """Blender -> places on the toy, the way back of to_blender()"""
    points = np.array([vector[:] for vector in vectors]) / SCALE
    return np.c_[points[:, 0], points[:, 2], -points[:, 1]]


def unit(vectors):
    """same direction, length 1; works for one vector and for a list of them"""
    vectors = np.asarray(vectors, float)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def road_axes(points, up):
    """for every point of a line: direction ahead, up (made square to it), and the right-hand side of the driver"""
    points, up = np.asarray(points, float), np.asarray(up, float)
    ahead = unit(np.gradient(points, axis=0))
    up = unit(up - ahead * (up * ahead).sum(1)[:, None])
    return ahead, up, np.cross(ahead, up)


# ---------------------------------------------------------------- colours


def linear(hex_colour):
    """#rrggbb as seen on the screen -> linear light, which is what Blender and glTF want"""
    colour = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def shader(material):
    """the node that holds the look of a plain material"""
    return next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")


def material(colour):
    """The shared material of one colour: metal for the names in METALS, plastic for all others."""
    if colour in bpy.data.materials:
        return bpy.data.materials[colour]
    new = bpy.data.materials.new(colour)
    new.use_nodes = True
    metal, roughness = METALS.get(colour, (0, 0.38))
    look = shader(new).inputs
    look["Base Color"].default_value = (*linear(COLOURS[colour]), 1)
    look["Metallic"].default_value = metal
    look["Roughness"].default_value = roughness
    if not metal:
        look["Coat Weight"].default_value = 0.25
        look["Coat Roughness"].default_value = 0.2
    new.diffuse_color = (*linear(COLOURS[colour]), 1)
    return new


# ---------------------------------------------------------------- new objects


def mesh_object(name, points, faces, colour):
    """Object from points (mm) and faces (lists of point numbers). Double points are melted, all faces look outwards."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(to_blender(points).tolist(), [], [list(map(int, face)) for face in faces])
    mesh.validate()
    new = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(new)
    mesh.materials.append(material(colour))
    edit = bmesh.new()
    edit.from_mesh(mesh)
    bmesh.ops.remove_doubles(edit, verts=edit.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(edit, faces=edit.faces)
    edit.to_mesh(mesh)
    edit.free()
    return new


def side_faces(rings, corners, closed_row=False, closed_ring=True):
    """Four-sided faces between neighbouring rings. Point j of ring i has the number i * corners + j.

    closed_row: the last ring joins the first one again. closed_ring=False: the rings are open lines."""
    faces = []
    for i in range(rings if closed_row else rings - 1):
        this, following = i * corners, (i + 1) % rings * corners
        for j in range(corners if closed_ring else corners - 1):
            k = (j + 1) % corners
            faces.append([this + j, this + k, following + k, following + j])
    return faces


def end_faces(rings, corners):
    """the first and the last ring as one flat face each"""
    return [list(range(corners))[::-1], [(rings - 1) * corners + j for j in range(corners)]]


def skin(name, rings, colour, closed_row=False, closed_ring=True, ends=True):
    """Surface over a row of rings [ring][corner] (mm). ends: close the first and the last ring with a flat face."""
    rings = np.asarray(rings, float)
    count, corners = rings.shape[:2]
    faces = side_faces(count, corners, closed_row, closed_ring)
    if ends and not closed_row:
        faces += end_faces(count, corners)
    return mesh_object(name, rings.reshape(-1, 3), faces, colour)


def sweep(name, points, up, outline, colour):
    """An outline [(right, up), ...] in mm, pulled along a line of points."""
    points = np.asarray(points, float)
    _, up, right = road_axes(points, up)
    outline = np.array(outline)
    rings = [points[i] + np.outer(outline[:, 0], right[i]) + np.outer(outline[:, 1], up[i]) for i in range(len(points))]
    return skin(name, rings, colour)


def box(name, centre, size, colour, axes=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
    """Box from its centre and its full size along three axes."""
    centre, axes = np.array(centre, float), unit(np.array(axes, float))
    signs = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    points = [centre + sum(axes[k] * size[k] / 2 * sign[k] for k in range(3)) for sign in signs]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return mesh_object(name, points, faces, colour)


def beam(name, start, end, width, height, colour, up=(0, 1, 0)):
    """Straight bar from start to end."""
    start, end = np.array(start, float), np.array(end, float)
    along = unit(end - start)
    side = unit(np.cross(along, up))
    size = (np.linalg.norm(end - start), width, height)
    return box(name, (start + end) / 2, size, colour, (along, side, np.cross(side, along)))


def cylinder(name, start, end, radius, colour, corners=40, end_radius=None):
    """Cylinder from start to end, or a cone if end_radius differs."""
    start, end = np.array(start, float), np.array(end, float)
    along = unit(end - start)
    across = unit(np.cross(along, (0, 1, 0) if abs(along[1]) < 0.9 else (1, 0, 0)))
    third = np.cross(along, across)
    turn = np.linspace(0, 2 * np.pi, corners, endpoint=False)
    circle = np.outer(np.cos(turn), across) + np.outer(np.sin(turn), third)
    return skin(name, [start + radius * circle, end + (radius if end_radius is None else end_radius) * circle], colour)


def tube(name, points, radius, colour, corners=10):
    """Round rod along a line of points."""
    points = np.array(points, float)
    ahead = unit(np.gradient(points, axis=0))
    up = np.cross(ahead, (0, 1, 0.01))
    turn = np.linspace(0, 2 * np.pi, corners, endpoint=False)
    return sweep(name, points, unit(up), [(radius * math.cos(a), radius * math.sin(a)) for a in turn], colour)


def plate(name, outlines, origin, x_axis, y_axis, thickness, colour, bevel=0.4):
    """Flat plate with holes. outlines: the outer one first, then the holes, as 2D points (mm) in the plane
    origin + a * x_axis + b * y_axis. The plane is the middle of the plate. bevel: rounding of all edges.

    Blender's filled 2D curve does the work, it copes with any number of holes."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "2D"
    curve.fill_mode = "BOTH"
    curve.extrude = max(thickness / 2 - bevel, 0.05) * SCALE
    curve.bevel_depth = bevel * SCALE
    curve.bevel_resolution = 1
    curve.offset = -bevel * SCALE
    for outline in outlines:
        spline = curve.splines.new("POLY")
        spline.points.add(len(outline) - 1)
        spline.use_cyclic_u = True
        for i, (a, b) in enumerate(outline):
            spline.points[i].co = (a * SCALE, b * SCALE, 0, 1)
    flat = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(flat)
    mesh = bpy.data.meshes.new_from_object(flat.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(flat)

    x_axis, y_axis = unit(x_axis), unit(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    local = np.array([vertex.co[:] for vertex in mesh.vertices]) / SCALE
    points = np.array(origin, float) + local[:, :1] * x_axis + local[:, 1:2] * y_axis + local[:, 2:3] * z_axis
    faces = [list(face.vertices) for face in mesh.polygons]
    bpy.data.meshes.remove(mesh)
    return finish(mesh_object(name, points, faces, colour), 0)


# ---------------------------------------------------------------- changes to objects


def apply_modifiers(obj):
    """Makes the effect of all modifiers permanent."""
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
    old = obj.data
    obj.modifiers.clear()
    obj.data = mesh
    bpy.data.meshes.remove(old)
    return obj


def combine(obj, others, operation, paint=False):
    """Boolean operation (DIFFERENCE, UNION, INTERSECT) with other objects, which are used up.

    paint: the new faces take the colour of the other object."""
    for other in others:
        modifier = obj.modifiers.new("combine", "BOOLEAN")
        modifier.operation = operation
        modifier.object = other
        modifier.solver = "EXACT"
        modifier.material_mode = "TRANSFER" if paint else "INDEX"
    apply_modifiers(obj)
    for other in others:
        bpy.data.objects.remove(other)
    return obj


def cut(obj, *cutters):
    """Takes the space of the cutters away from obj."""
    return combine(obj, cutters, "DIFFERENCE")


def join(obj, *others):
    """Melts other objects of the same colour into obj."""
    return combine(obj, others, "UNION")


def finish(obj, bevel=0.5, segments=2, angle=38):
    """Rounds the sharp edges by bevel (mm) and shades all faces smoothly. Edges above angle (degrees) stay sharp."""
    if bevel:
        modifier = obj.modifiers.new("bevel", "BEVEL")
        modifier.width = bevel * SCALE
        modifier.segments = segments
        modifier.limit_method = "ANGLE"
        modifier.angle_limit = math.radians(angle)
        modifier.use_clamp_overlap = True
        modifier.harden_normals = False
        apply_modifiers(obj)
    smooth_shading(obj, angle)
    return obj


def tidy(obj, distance, flatten=0.0, triangles=False):
    """Cleans a solid after cuts: melts points closer than distance (mm) and removes slivers. Otherwise they limit the
    rounding of all edges and disturb later cuts.

    flatten: also melts neighbouring faces whose directions differ by less than this angle (degrees).
    triangles: splits all faces into triangles. Cuts through a slightly curved face leave no holes then."""
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=distance * SCALE)
    bmesh.ops.dissolve_degenerate(mesh, edges=mesh.edges, dist=distance * SCALE)
    if flatten:
        limit = math.radians(flatten)
        bmesh.ops.dissolve_limit(
            mesh, angle_limit=limit, use_dissolve_boundaries=False, verts=mesh.verts, edges=mesh.edges
        )
    if triangles:
        bmesh.ops.triangulate(mesh, faces=mesh.faces)
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
    mesh.to_mesh(obj.data)
    mesh.free()
    return obj


def smooth_shading(obj, angle=38):
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.set_sharp_from_angle(angle=math.radians(angle))


def even_light(obj, weight):
    """Large flat faces keep their own direction next to rounded edges, so they stay evenly lit. weight: 50 to 100."""
    modifier = obj.modifiers.new("even light", "WEIGHTED_NORMAL")
    modifier.keep_sharp = True
    modifier.weight = weight
    return apply_modifiers(obj)
