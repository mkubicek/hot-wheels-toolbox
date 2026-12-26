# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: all numbers of the car with errors, and its side view. Input of the second analysis of jump 3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/car_numbers.py

Input   work/car/massmc.npz (mass_model.py), wheel_angles.json (wheel_angles.py)
Output  work/car/result.json: 69.8 mm long, wheelbase 44.0, 30.8 mm wide over the wheels, 30 +- 4 g (guessed)
Time    some seconds

The lengths in plate units at the top were typed from the outputs of tail_and_nose.py, car_heights.py and
wheel_angles_by_frame.py. Their errors go through a Monte Carlo calculation.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import car.wire_model as Mo

g = np.random.default_rng(3)
n = 20000
N = lambda m, s: m + s * g.standard_normal(n)
S = N(0.949, 0.012)
WB = N(46.35, 0.12)
xN = N(59.1, 0.3)
xT = N(-14.4, 0.15)
RF = N(6.5, 0.2)
RR = N(6.58, 0.15)
YF = N(3.37, 0.12)
YR = N(2.26, 0.12)
cF = RF - YF
cR = RR - YR
road = lambda x: -cR + (cR - cF) / WB * x
bx, by = N(56.2, 0.5), N(0.93, 0.25)
lx, ly = N(58.6, 0.25), N(1.2, 0.4)
rx, ry = N(-12.2, 0.2), N(-0.5, 0.5)
ty = N(8.1, 0.6)
qx, qy = N(-0.1, 0.75), N(-3.11, 0.24)
top = N(19.4, 0.4)
R = {}


def add_measured(k, v, unit, kind, src):
    R[k] = dict(
        value=round(float(np.mean(v)), 2 if np.mean(np.abs(v)) < 100 else 0),
        sd=round(float(np.std(v)), 2 if np.mean(np.abs(v)) < 100 else 0),
        unit=unit,
        kind=kind,
        source=src,
    )


C = "shape from close-ups and 78 calibrated pictures from below, scale from three side views in the clips"
add_measured("length", (xN - xT) * S, "mm", "measured", C)
add_measured("wheelbase", WB * S, "mm", "measured", C)
add_measured("front_axle_to_nose", (xN - WB) * S, "mm", "measured", C)
add_measured(
    "rear_axle_to_tail", -xT * S, "mm", "measured", "height of the tail rim from the parallax between underside frames"
)
add_measured("width_over_front_wheels", N(31.74, 0.4) * S, "mm", "measured", C)
add_measured("width_over_rear_wheels", N(32.5, 0.4) * S, "mm", "measured", C)
add_measured("body_width", N(31.0, 0.6) * S, "mm", "measured", C)
add_measured(
    "height_above_road",
    (top - road(19.0)) * S,
    "mm",
    "measured",
    "roof line from side close-ups; upper limit by sight lines",
)
add_measured("wheel_radius_front", RF * S, "mm", "measured", "close-ups 6.3, underside 5.9")
add_measured("wheel_radius_rear", RR * S, "mm", "measured", C)
add_measured("wheel_width", N(5.6, 0.4) * S, "mm", "measured", C)
add_measured("track_front_centre_to_centre", N(26.2, 0.45) * S, "mm", "measured", C)
add_measured("track_rear_centre_to_centre", N(26.8, 0.45) * S, "mm", "measured", C)
add_measured(
    "belly_clearance_front_axle", cF * S, "mm", "derived", "wheel radius minus axle height above the flat base plate"
)
add_measured(
    "belly_clearance_rear_axle", cR * S, "mm", "derived", "wheel radius minus axle height above the flat base plate"
)
add_measured("belly_slope_nose_down", np.degrees(np.arctan((cR - cF) / WB)), "deg", "derived", "the two clearances")
add_measured(
    "rail_clearance",
    (qy - road(qx)) * S,
    "mm",
    "measured",
    "front and rear close-ups; rails of the base beside the rear wheels, lowest point under the rear axle",
)
add_measured(
    "bumper_lower_edge_height", (by - road(bx)) * S, "mm", "measured", "front close-ups: lowest point of the front end"
)
add_measured("bumper_lower_edge_ahead_of_front_axle", (bx - WB) * S, "mm", "measured", "front close-ups")
add_measured("bumper_lip_height", (ly - road(lx)) * S, "mm", "measured", "parallax of the underside frames")
add_measured("bumper_lip_ahead_of_front_axle", (lx - WB) * S, "mm", "measured", "parallax of the underside frames")
add_measured(
    "foremost_point_height_low",
    (3.0 - road(xN)) * S,
    "mm",
    "measured",
    "side close-ups: the nose is foremost between this height ...",
)
add_measured("foremost_point_height_high", (6.0 - road(xN)) * S, "mm", "measured", "... and this height")
add_measured("metal_base_rear_edge_height", (ry - road(rx)) * S, "mm", "measured", "parallax of the underside frames")
add_measured("metal_base_rear_edge_behind_rear_axle", -rx * S, "mm", "measured", "parallax of the underside frames")
add_measured("tail_rim_height", (ty - road(xT)) * S, "mm", "measured", "parallax of the underside frames")


# Smallest pitch at which a point of the body reaches the road before the wheel does. pts = (distance beyond the axle,
# height above the road).
def angle_of_first_touch(pts, R_):
    a = []
    for d, h in pts:
        v = h - R_
        A = np.hypot(d, v)
        a.append(np.degrees(np.arcsin(np.clip(R_ / A, -1, 1)) + np.arctan2(v, d)))
    return np.min(a, 0)


add_measured(
    "nose_down_pitch_where_bumper_touches_before_front_wheels",
    angle_of_first_touch([(bx - WB, by - road(bx)), (lx - WB, ly - road(lx)), (xN - WB, 3 - road(xN))], RF),
    "deg",
    "derived",
    "bumper points and front wheel radius, flat road",
)
add_measured(
    "nose_up_pitch_where_tail_touches_before_rear_wheels",
    angle_of_first_touch([(-rx, ry - road(rx)), (-xT, ty - road(xT))], RR),
    "deg",
    "derived",
    "base rear edge, tail rim and rear wheel radius, flat road",
)
add_measured(
    "pitch_when_belly_rests_on_edge_right_behind_front_wheels",
    np.degrees(np.arctan(cF / WB)),
    "deg",
    "derived",
    "front wheels just past the ramp edge, rear wheels on the ramp",
)
Z = np.load("car/massmc.npz")
K = list(Z["K"])
A = Z["A"]
med = {k: float(np.mean(A[:, i])) for i, k in enumerate(K)}
mc = {k: float(np.std(A[:, i])) for i, k in enumerate(K)}


def add_guess(k, v, sd, unit, src, kind="guess"):
    R[k] = dict(value=v, sd=sd, unit=unit, kind=kind, source=src)


M = (
    "thin-wall volume model of the measured shape (metal base about 21 g, plastic shell 3.8, interior 2.2, wheels "
    "1.7, axles 0.4 g); wall thicknesses and densities ASSUMED, not weighed"
)
add_guess("mass", 30.0, 4.0, "g", M + "; usual weights of such cars 27-36 g")
add_guess("com_ahead_of_rear_axle", 21.7, 1.6, "mm", M)
add_guess("com_fraction_of_wheelbase_from_rear", 0.493, 0.035, "1", M)
add_guess("com_height_above_road", 7.0, 0.8, "mm", M)
add_guess("pitch_radius_of_gyration", 21.7, 1.2, "mm", M)
add_guess("pitch_inertia", 14100.0, 2500.0, "g mm^2", M)
add_guess("yaw_inertia", 15600.0, 2800.0, "g mm^2", M)
add_guess("roll_inertia", 2700.0, 500.0, "g mm^2", M)
add_guess("wheel_mass_each", 0.42, 0.10, "g", M)
add_guess("wheel_spin_inertia_each", 9.0, 3.0, "g mm^2", "wheel mass at 0.75 of the radius, assumed")
add_guess("extra_rolling_mass_of_the_four_wheels", 0.95, 0.3, "g", "4 I / r^2, about 3 % of the car")
print("Monte Carlo of the mass model:", {k: (round(med[k], 2), round(mc[k], 2)) for k in med})
W = json.load(open("car/wheel_angles.json"))
s = 0.949
r0 = lambda x: -4.32 + (4.32 - 3.13) / 46.35 * x
mm = lambda P: [[round(float(x * s), 1), round(float((y - r0(x)) * s), 1)] for x, y in P]
low = [
    (-14.4, 8.1),
    (-13.6, 5.0),
    (-12.2, -0.5),
    (-3, 0),
    (52, 0),
    (54, 0),
    (56.2, 0.93),
    (58.0, 1.0),
    (58.6, 1.3),
    (59.1, 3),
    (59.1, 6),
]
up = [
    (59, 6.5),
    (58, 9.2),
    (55, 10.8),
    (53.6, 11.5),
    (52, 12.2),
    (50, 13.1),
    (47, 13.7),
    (37, 15.8),
    (34, 17),
    (30, 18.2),
    (26, 19),
    (19, 19.4),
    (8, 19.3),
    (2, 18),
    (-6, 15),
    (-11, 12.5),
    (-14.4, 8.5),
]
rail = [(9, 0), (6.5, -1.5), (4.5, -2.33), (2, -2.95), (0, -3.11), (-2, -2.95), (-4.5, -2.33), (-8, -0.6)]

prof = dict(
    frame="car frame: x mm forward from the rear axle, y mm above the road with all wheels on it, z mm to the car "
    "right; positions at the centre values",
    side_profile_centre_line_without_wheels=mm(low + up),
    rails=dict(z=[-8.3, 8.3], width=1.3, lower_edge=mm(rail)),
    nose_in_plan_z_x=[[round(a * s, 1), round(b * s, 1)] for a, b in zip(Mo.NOSE_Z, Mo.NOSE)],
    lower_lip_in_plan_z_x=[[round(a * s, 1), round(b * s, 1)] for a, b in zip(Mo.NOSE_Z, Mo.LIP)],
    tail_rim_in_plan_z_x_y=[
        [round(a * s, 1), round(b * s, 1), round(float((c - r0(b)) * s), 1)]
        for a, b, c in zip(Mo.TAIL_Z, Mo.TAIL, Mo.TAIL_Y)
    ],
    wheels={
        k: dict(x=x, y=y, r=y, z_outer=zo, z_inner=zi)
        for k, x, y, zo, zi in (
            ("FL", 44.0, 6.2, -15.1, -9.8),
            ("FR", 44.0, 6.2, 15.1, 9.8),
            ("RL", 0.0, 6.2, -15.4, -10.0),
            ("RR", 0.0, 6.2, 15.4, 10.0),
        )
    },
    measured_parts="lower edge, nose, tail rim, roof from x=8 to 47 mm; the rear upper outline (x<8) is partly guessed",
)
diff = dict(
    size="same casting, both base plates coincide within 0.5 %; wheelbase C1/C2 differs by 0.8 +- 0.4 %, inside the "
    "play of the axles",
    wheel_angles_deg=W,
    angles_explained="F wheels: + = toe-out; R wheels: + = front end points to the car left; median, 5th and 95th "
    "percentile over the frames of the hand-held underside clips, systematic error 0.5 deg",
    front_right_wheel="C1: swings between -2.1 and +5.4 deg as it turns (loose or wobbling on its axle); C2: 0.1 to "
    "3.1 deg",
    rear_axle="wheel faces within about 1 deg of straight on both cars; an earlier reading of a rear axle of C2 "
    "tilted by 3.2 deg is not confirmed",
    mass="not measurable from the pictures; use the same values for both",
)
tk = dict(
    meaning="how clips/takeoff.json sees the car at jump 3: the camera looks 55 deg off the sideways direction, from "
    "the front left, so the width of the car adds to its apparent length",
    measured_pass_times_speed_mm=dict(
        value=101,
        sd=2,
        source="pass x mean of the nose and tail speed at the edge, C2 in all four clips 100.7-101.5, C1 in A-E-2 "
        "and B-E-4 101-102, B-D-3 96, A-D-1 108",
    ),
    model_apparent_length_mm=[85, 98],
    nose_seen_ahead_of_true_nose_mm=dict(value=14.4, sd=2),
    tail_seen_behind_true_tail_mm=dict(value=11, sd=4),
    rule="speed on the edge in m/s = 0.101 x 120 / pass = 12.1 / pass",
)
sc = dict(
    mm_per_plate_unit=0.949,
    sd=0.012,
    estimates=[
        dict(what="car lying on its roof on the table, B-D-3 123-125 s", value=0.933, sd=0.017),
        dict(what="length on the exit road, mean side views", value=0.958, sd=0.017),
        dict(
            what="mean of 27-30 frames from about 20 returns in front of the rollers, four places",
            value=0.947,
            sd=0.013,
        ),
    ],
    note="only wheels, without nose and tail: 0.997 +- 0.031",
)
json.dump(
    dict(
        about="size and mass of the two toy cars; both are the same casting (Forward Force, base GHB79), one set of "
        "numbers for C1 and C2",
        scale=sc,
        numbers=R,
        profile=prof,
        C1_C2=diff,
        takeoff_strips=tk,
        not_measured=["mass", "centre of mass", "inertia", "wall thickness", "rear upper outline", "friction"],
    ),
    open("car/result.json", "w"),
    indent=1,
)
for k, v in R.items():
    print("%-58s %8.2f +- %-7.2f %-7s %s" % (k, v["value"], v["sd"], v["unit"], v["kind"]))
print(prof["side_profile_centre_line_without_wheels"])
print(prof["rails"])
