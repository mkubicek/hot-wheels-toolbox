# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Writes the shape of jump 3 for the other scripts and for the simulations: profiles, edges, slots, walls, errors.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/geometry_file.py

Input   zone_surface.py and shape_model.py with their files
Output  work/jump3_photos/geometry.json. key_numbers.py adds the total errors.
Time    about 2 seconds

The side views for the simulation are taken along the path of the car. Errors, thicknesses and notes at the end of this
file were typed from the comparison of the runs and from close-up photos.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.shape_model as MO
from jump3_photos.smooth_surfaces import FOLDER
from jump3_photos.zone_surface import ramp_h, road_h, sections, slope

rounded = lambda x, k=2: np.round(np.asarray(x, float), k).tolist()
GAP_ERROR = {"A": [0.10, 0.10, 0.10], "B": [0.35, 0.15, 0.10]}
DROP_ERROR = {"A": [0.15, 0.15, 0.15], "B": [0.30, 0.15, 0.25]}


def surface_formula(f, kind):
    d = np.linspace(-85, -3, 25) if kind == "ramp" else np.linspace(58, 172, 30)
    D, N = [a.ravel() for a in np.meshgrid(d, np.linspace(-18, 18, 13))]
    y = f(D, N)
    B = (
        (lambda d, n: np.c_[np.ones_like(d), d / 40, (d / 40) ** 2, n / 10, (n / 10) * (d / 40), (n / 10) ** 2])
        if kind == "ramp"
        else (
            lambda d, n: np.c_[
                np.ones_like(d),
                (d - 115) / 58,
                ((d - 115) / 58) ** 2,
                ((d - 115) / 58) ** 3,
                n / 10,
                (n / 10) * ((d - 115) / 58),
                (n / 10) * ((d - 115) / 58) ** 2,
            ]
        )
    )
    b = np.linalg.lstsq(B(D, N), y, rcond=None)[0]
    return rounded(b, 4), float(abs(B(D, N) @ b - y).max())


def slot_places(t, p):  # corners as d range at the two ends
    e = MO.EDGES[t]
    a, b = e[p + "_near"], e[p + "_far"]
    l, r = e[p + "_l"], e[p + "_r"]
    nl, nr = float(l[:, 2].mean()), float(r[:, 2].mean())
    at = lambda q, n: (
        float(np.interp(n, *(q[np.argsort(q[:, 2])][:, [2, 0]].T)))
        if min(q[:, 2]) <= n <= max(q[:, 2])
        else float(np.polyval(np.polyfit(q[:, 2], q[:, 0], 1), n))
    )
    return dict(
        n_left=round(nl, 2),
        n_right=round(nr, 2),
        d_near_at_left=round(at(a, nl), 2),
        d_near_at_right=round(at(a, nr), 2),
        d_far_at_left=round(at(b, nl), 2),
        d_far_at_right=round(at(b, nr), 2),
    )


def shape_of_track(t):
    g, r, b = sections(t)
    L = MO.LIP[t]
    o = {}
    o["lips"] = dict(
        n=rounded(L[:, 0], 0),
        green_d=rounded(L[:, 1]),
        green_h=rounded(L[:, 2]),
        blue_d=rounded(L[:, 3]),
        blue_h=rounded(L[:, 4]),
    )
    gd = {}
    for i in range(5):
        gd[f"{int(L[i, 0]):+d}"] = dict(gap=round(L[i, 3] - L[i, 1], 2), drop=round(L[i, 2] - L[i, 4], 2))
    for n, k in (("-12", 0), ("+0", 1), ("+12", 2)):
        gd[n].update(gap_sd=GAP_ERROR[t][k], drop_sd=DROP_ERROR[t][k])
    o["gap_drop"] = gd
    # profiles along straight lines n = const, first point/last point = the lips
    f = LinearNDInterpolator(b[:, 1:12].reshape(-1, 3)[:, [0, 2]], b[:, 1:12].reshape(-1, 3)[:, 1])
    o["ramp_profile"] = {}
    o["road_profile"] = {}
    o["road_profile_behind_joint"] = {}
    o["ramp_slope_deg"] = {}
    o["road_slope_deg"] = {}
    for n, i in ((-12, 0), (0, 2), (12, 4)):
        dl = L[i, 1]
        ds = [d for d in range(-85, -3, 5) if d < dl - 1]
        o["ramp_profile"][f"{n:+d}"] = [[d, round(ramp_h(t, d, n), 2)] for d in ds] + [
            [round(dl, 2), round(ramp_h(t, dl, n), 2)]
        ]
        db = L[i, 3]
        dj = float(np.interp(n, [-23, -12, 0, 17], [176.6, 175.3, 172.6, 169.9])) - (0.2 if t == "B" else 0)
        o["road_profile"][f"{n:+d}"] = (
            [[round(db, 2), round(road_h(t, db, n), 2)]]
            + [[d, round(road_h(t, d, n), 2)] for d in range(60, 175, 5) if d < dj - 0.5]
            + [[round(dj, 2), round(road_h(t, dj, n), 2)]]
        )
        q = [[d, float(f(d, n))] for d in np.arange(np.ceil(dj / 5) * 5, 256, 5)]
        o["road_profile_behind_joint"][f"{n:+d}"] = [[float(d), round(h, 2)] for d, h in q if np.isfinite(h)]
        o["ramp_slope_deg"][f"{n:+d}"] = {
            k: round(slope(MO.RAMP[t], d, n), 2)
            for k, d in (("at_-80", -80), ("at_-45", -45), ("at_-20", -20), ("at_lip", -4))
        }
        o["road_slope_deg"][f"{n:+d}"] = {
            k: round(slope(MO.ROAD[t], d, n), 2)
            for k, d in (
                ("at_60", 60),
                ("at_80", 80),
                ("at_100", 100),
                ("at_120", 120),
                ("at_140", 140),
                ("at_165", 165),
            )
        }
    c = lambda fn, d: round(float(np.degrees(np.arctan((fn([d], [10.0])[0] - fn([d], [-10.0])[0]) / 20))), 2)
    o["ramp_cross_slope_deg_right_side_up"] = {str(d): c(MO.RAMP[t], d) for d in (-85, -60, -40, -20, -4)}
    o["road_cross_slope_deg_right_side_up"] = {str(d): c(MO.ROAD[t], d) for d in (58, 75, 95, 117, 140, 160, 172)}
    # path in the middle of the floor
    m = np.vstack([g[:, 6], r[:, 6], b[:, 6]])
    part = ["ramp"] * len(g) + ["road"] * len(r) + ["behind_joint"] * len(b)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m[:, [0, 2]], axis=0), axis=1))]
    i0 = len(g)
    s -= s[i0]
    o["middle_line"] = dict(
        columns=["path length from the front edge of the lower road", "d", "h", "n", "floor width", "part"],
        rows=[
            [round(a, 1), *rounded(p), round(float(np.linalg.norm((q[11] - q[1])[[0, 2]])), 1), k]
            for a, p, q, k in zip(s, m, np.vstack([g, r, b]), part)
        ],
    )
    k = np.polyfit(g[5:, 6][:, 0], g[5:, 6][:, 2], 1)
    o["ramp_axis"] = dict(
        n_at_lip=round(float(g[-1, 6, 2]), 2),
        direction_deg_to_the_right=round(float(np.degrees(np.arctan(k[0]))), 2),
        n_if_straight_on={str(d): round(float(g[-1, 6, 2] + k[0] * (d + 3)), 1) for d in (60, 80, 100, 120)},
        middle_of_road_n={str(d): round(float(np.interp(d, r[:, 6, 0], r[:, 6, 2])), 1) for d in (60, 80, 100, 120)},
    )
    nl = float(g[-1, 6, 2])
    dl = float(MO.lip_place(t, nl, "g"))
    th_ = np.arctan(k[0])
    at = lambda x: (dl + x * np.cos(th_), nl + x * np.sin(th_))
    hl = ramp_h(t, *at(0.0))
    xb = [x for x in np.arange(50, 70, 0.01) if at(x)[0] >= MO.lip_place(t, at(x)[1], "b")][0]
    xj = [
        x
        for x in np.arange(150, 200, 0.05)
        if at(x)[0]
        >= float(np.interp(at(x)[1], [-23, -12, 0, 17], [176.6, 175.3, 172.6, 169.9])) - (0.2 if t == "B" else 0)
    ][0]
    X1 = list(np.arange(-80, 0, 5.0)) + [0.0]
    X2 = [float(xb)] + [float(x) for x in np.arange(np.ceil(xb / 5) * 5, xj, 5.0) if x > xb + 0.5] + [float(xj)]
    o["side_view_along_the_car_path"] = dict(
        note="x = way along the straight line on the ramp axis, 0 at the green edge; y = height; n = sideways place "
        "there. Round both upper edges with radius 0.5. Front face of the lower road vertical, 1.2 thick, free "
        "below",
        gap=round(float(xb), 2),
        drop=round(hl - road_h(t, *at(xb)), 2),
        ramp=[[round(x, 1), round(ramp_h(t, *at(x)), 2), round(at(x)[1], 2)] for x in X1],
        road=[[round(x, 2), round(road_h(t, *at(x)), 2), round(at(x)[1], 2)] for x in X2],
        joint_at_x=round(float(xj), 1),
        room_to_the_left_wall_from_the_path={
            str(int(x)): round(float(at(x)[1] - np.interp(at(x)[0], r[:, 1, 0], r[:, 1, 2])), 1)
            for x in (60, 80, 100, 120, 140)
        },
        room_to_the_right_wall={
            str(int(x)): round(float(np.interp(at(x)[0], r[:, 11, 0], r[:, 11, 2]) - at(x)[1]), 1)
            for x in (60, 80, 100, 120, 140)
        },
    )
    ln = lambda q, j: rounded(q[:, j])
    o["lines"] = dict(
        note="points (d,h,n)",
        ramp_corner_left=ln(g, 1),
        ramp_corner_right=ln(g, 11),
        ramp_wall_top_left=ln(g, 0),
        ramp_wall_top_right=ln(g, 12),
        road_corner_left=ln(r, 1),
        road_corner_right=ln(r, 11),
        road_wall_top_left_inner=ln(r, 0),
        road_wall_top_right_inner=ln(r, 12),
        behind_corner_left=ln(b, 1),
        behind_corner_right=ln(b, 11),
        behind_wall_top_left_inner=ln(b, 0),
        behind_wall_top_right_inner=ln(b, 12),
    )
    o["wall_height"] = dict(
        ramp_left=rounded([g[0, 0, 1] - g[0, 1, 1], g[-1, 0, 1] - g[-1, 1, 1]], 1),
        ramp_right=rounded([g[0, 12, 1] - g[0, 11, 1], g[-1, 12, 1] - g[-1, 11, 1]], 1),
        road_left=rounded([r[0, 0, 1] - r[0, 1, 1], r[-1, 0, 1] - r[-1, 1, 1]], 1),
        road_right=rounded([r[0, 12, 1] - r[0, 11, 1], r[-1, 12, 1] - r[-1, 11, 1]], 1),
        note="start and end of each piece",
    )
    o["slots"] = dict(
        road_1=slot_places(t, "s1"),
        road_2=slot_places(t, "s2"),
        road_3=slot_places(t, "s3"),
        ramp_1=slot_places(t, "g1"),
        ramp_2=slot_places(t, "g2"),
    )
    pr_, e1 = surface_formula(MO.RAMP[t], "ramp")
    po, e2 = surface_formula(MO.ROAD[t], "road")
    o["surface"] = dict(
        ramp=dict(coef=pr_, terms="1, x, x^2, y, x*y, y^2 with x=d/40, y=n/10; valid d -86..lip"),
        road=dict(
            coef=po,
            terms="1, u, u^2, u^3, y, y*u, y*u^2 with u=(d-115)/58, y=n/10; valid from the front edge to the joint",
        ),
    )
    o["joint"] = dict(
        d_at_n={
            "+17": 169.9 if t == "A" else 169.4,
            "0": 172.7 if t == "A" else 172.5,
            "-12": 175.3 if t == "A" else 175.1,
            "-23": 176.6,
        },
        open_gap_mm=0.65 if t == "A" else 0.55,
        step_down_mm={"+6": 0.05, "+13": 0.05, "+17": 0.05} if t == "A" else {"+6": 0.0, "+13": 0.24, "+17": 0.34},
        step_sd=0.15,
        left_half="step only known to 0.5 mm",
    )
    return o, max(e1, e2)


if __name__ == "__main__":
    T = {}
    for t in "AB":
        T[t], e = shape_of_track(t)
        print(t, "formula against model, max", round(e, 4), T[t]["gap_drop"])
    J = dict(
        units="mm and degrees",
        frame="track A's frame: d = distance along the take-off direction (-0.869,0,0.495) from (x,z) = "
        "(-107,-71.7); h = height y; n = sideways (-0.495,0,-0.869) = to the RIGHT looking along d. Table at "
        "about 20.5. The tall wall is on the left (n<0). B was moved into this frame with photos/T_B_to_A.npy.",
        tracks=T,
        edges=dict(
            rounding_radius=dict(value=0.5, sd=0.4, note="upper edge of both lips, both tracks"),
            front_face_lower_road=dict(value=1.2, sd=0.2),
            ramp_plate=dict(value=1.75, sd=0.3),
            wall_thickness_top=1.8,
            corner_radius_floor_wall="right corners sharp (below 1); left corner sharp at the front edge and at the "
            "joint, in between hidden in shade, taken as 2",
        ),
        errors=dict(
            common="scale 0.7 % (0.4 mm on the gap, 0.2 on the drop); vertical direction 0.3 deg (0.3 mm on the drop)",
            profile_height_sd={"A": 0.1, "B": 0.25},
            ramp_slope_at_lip_sd={"A": 0.35, "B": 0.8},
            ramp_mean_slope_sd={"A": 0.2, "B": 0.4},
            road_slope_sd={"A": 0.15, "B": 0.3},
            corner_right_sd={"A": 0.1, "B": 0.3},
            corner_left_sd={"A": 0.7, "B": 1.0},
            wall_top_sd={"A": 0.3, "B": 0.4},
            behind_joint="right corner 0.3; left corner 1 to 1.5; floor in between 0.5 to 1 (parabola between the "
            "corners, not measured); left wall top measured up to 50 mm behind the joint, held after "
            "that; B = A moved by h -2.25, n +0.6",
        ),
        jump2=dict(
            note="car of jump 2 crosses above the gap almost exactly sideways (+n). Points (d,h of the wheels,n) at "
            "3.3 m/s",
            line=[[22, 295.8, -27], [22.5, 295, 3], [23, 294.5, 23], [24, 293, 53], [25, 290, 83]],
            car_covers_d=[7, 40],
            sd_h=1.5,
            room_between_roof_of_a_car_on_jump3_and_wheels_of_jump2=[5, 8],
        ),
        addon=dict(
            first_slot_starts_at_d={"A": 116.9, "B": 116.4},
            flat_length_before_first_slot={"A": 59.5, "B": 59.3},
            free_height_below_a_strip_in_the_gap=35,
            free_plain_underside_behind_the_front_edge=45,
            support_below_road_d=[105, 145],
            free_above="nothing up to the jump-2 car line (about 60 above the lower road); next part at h 384",
            ramp_end="plain straight edge, floor 33 wide between the walls, both walls end flush with it; a green "
            "box beam crosses a few mm below the edge",
        ),
    )
    json.dump(J, open(FOLDER + "geometry.json", "w"), indent=1)
    print("bytes", os.path.getsize(FOLDER + "geometry.json"))
