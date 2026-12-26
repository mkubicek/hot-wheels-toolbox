# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Real line of the car through the banked upper bend.

Needs no private data, JFD12_PRIVATE may be an empty folder.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/car_line.py

The numbers in this file were read by hand from both photo models: top edge of the outer wall, inner rim, and the road
at five joints. Both tracks agree within about 1.5 mm, so one line is used for both.

Output  work/route/geo.npz: angle seen from the middle of the bend, radius and height of the car's middle, bank angle
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


c = np.array([-100.0, -250.0])
# angle (degrees), radius, height (mm)
WALL_TOP = np.array(
    [
        (124, 160, 306),
        (136, 147, 307.3),
        (148, 140, 308.5),
        (156, 136.5, 309.5),
        (164, 134.5, 311),
        (171, 134, 312.8),
        (180, 130.5, 314.5),
        (192, 125, 316.5),
        (204, 119.5, 318.5),
        (216, 115.5, 320),
        (232, 112, 321.7),
        (248, 109.5, 322.3),
        (264, 107.3, 322),
        (280, 109, 322),
        (292, 111.5, 322),
        (304, 115, 321.5),
        (316, 119, 320.3),
        (328, 123.3, 319),
        (340, 128, 316.5),
        (352, 133, 313),
        (364, 137.5, 310.2),
        (376, 143.5, 307),
        (388, 147, 303.6),
        (400, 151, 300.3),
        (412, 156, 297.3),
        (425, 164.5, 295),
    ]
)
# angle (degrees), radius, height (mm)
INNER_RIM = np.array(
    [
        (124, 99, 292),
        (148, 92, 291.5),
        (160, 90.5, 291.2),
        (171, 89, 290),
        (184, 88, 291),
        (196, 86, 291),
        (208, 83, 291),
        (220, 80.5, 291),
        (232, 79.5, 290.5),
        (244, 78.5, 290.7),
        (260, 78.5, 290.5),
        (268, 79, 291),
        (284, 80.5, 291),
        (300, 82, 290.5),
        (312, 83, 289.5),
        (324, 86, 289),
        (340, 91, 288),
        (356, 97, 287),
        (364, 99.7, 286.2),
        (372, 101.2, 285),
        (380, 105.5, 283.5),
        (388, 108.5, 283),
        (396, 112, 281),
        (404, 114.5, 280),
        (412, 116.3, 278.5),
        (425, 122, 277),
    ]
)
JOINTS = np.array(
    [
        (125.5, 139.8, 277.1, 0.8),
        (171.1, 110.5, 280.7, 8.0),
        (309.2, 101.6, 286.9, 27.1),
        (371.6, 120.2, 278.05, 15.3),
        (423.1, 151.6, 270.0, 5.4),
    ]
)  # joints: angle, radius, height, bank (mean of A and B)


def build_line(IN=20.0):
    angles = np.arange(124, 425, 1.0)
    s = lambda K, k: gaussian_filter1d(PchipInterpolator(K[:, 0], K[:, k])(angles), 3, mode="nearest")
    rT, hT, rR, hR = s(WALL_TOP, 1), s(WALL_TOP, 2), s(INNER_RIM, 1), s(INNER_RIM, 2)
    ang = np.degrees(np.arctan2(hT - hR, rT - rR))
    at = lambda y, a: np.interp(a, angles, y)
    off = [at(ang, a) - b for a, _, _, b in JOINTS]
    bank = np.maximum(ang - np.interp(angles, JOINTS[:, 0], off), 0)
    hw = []
    for a, ro, ho, b in JOINTS:
        sb, cb = np.sin(np.radians(b)), np.cos(np.radians(b))
        hw.append(-(at(rT, a) - ro) * sb + (at(hT, a) - ho) * cb)
    hw = np.interp(angles, JOINTS[:, 0], hw)
    b = np.radians(bank)
    In = IN * np.ones(len(angles))
    In = np.interp(angles, [124, 150, 165, 385, 405, 425], [17.0, 17.5, IN, IN, 17.5, 16.5])
    r = rT + hw * np.sin(b) - In * np.cos(b)
    h = hT - hw * np.cos(b) - In * np.sin(b)
    return dict(th=angles, rT=rT, hT=hT, rR=rR, hR=hR, bank=bank, Hw=hw, r=r, h=h)


if __name__ == "__main__":
    g = build_line()
    np.savez("route/geo.npz", **g)
    x = c[0] + g["r"] * np.cos(np.radians(g["th"]))
    z = c[1] + g["r"] * np.sin(np.radians(g["th"]))
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
    psi = np.degrees(np.unwrap(np.arctan2(np.gradient(z), np.gradient(x))))
    R = 1 / np.gradient(gaussian_filter1d(np.radians(psi), 4), s)
    print("angle  bank  wall height | car line r h | arc  heading  radius of curvature")
    for a in range(0, 301, 12):
        print(
            "%.0f  %.1f  %.1f | %.1f %.1f | %.0f %.0f %.0f"
            % (g["th"][a], g["bank"][a], g["Hw"][a], g["r"][a], g["h"][a], s[a], psi[a], R[a])
        )
