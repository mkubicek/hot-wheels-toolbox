# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""RESULT: heights of axles, wheels and body of the car from ten close-up pictures and the known shape of its base.

Needs no private data, JFD12_PRIVATE may be an empty folder.

    JFD12_PRIVATE=<folder> uv run code/measure/car/car_heights.py

Input   hand_picks.py. The pictures themselves are not needed any more, JFD12_PRIVATE may be an empty folder.
Output  work/car/ba3.npz and a list of all points with errors, in plate units: axles 3.4 and 2.3 above the base
Time    about 30 seconds

Camera, points and wheels are fitted together. The points on the base are held at the places from the underside clips.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import car.hand_picks as P

LENS = 0.0657
CENTRE = np.array([960.0, 540.0])
AXLE_ROW, MIDDLE_COLUMN = 1227.0, 397.0  # rectified picture px of the rear axle and the mid plane (z=0 mm plane: u, v)


def on_plate(u, v, y=0.0):
    return [(AXLE_ROW - v) / 20, y, (MIDDLE_COLUMN - u) / 20]


WHEELBASE = (1227 - 300.5) / 20
# plate points: (x,y,z) and sigma in the plane / in height
PLATE_POINTS = dict(
    panL=(on_plate(473, 965), 0.12, 0.12),
    panR=(on_plate(318, 965), 0.12, 0.12),
    plL=(on_plate(543, 1217), 0.12, 0.15),
    plR=(on_plate(241, 1217), 0.12, 0.15),
    bdL=(on_plate(543, 1290), 0.12, 0.2),
    bdR=(on_plate(241, 1290), 0.12, 0.2),
    txL=(on_plate(525, 998), 0.12, 0.12),
    txR=(on_plate(262, 998), 0.12, 0.12),
    t1186r=(on_plate(520, 928), 0.2, 0.15),
    t1186f=(on_plate(522, 602), 0.2, 0.15),
    tGHBr=(on_plate(420, 940), 0.2, 0.15),
    tGHBf=(on_plate(420, 737), 0.2, 0.15),
    t2019r=(on_plate(262, 952), 0.2, 0.15),
    t2019f=(on_plate(265, 583), 0.2, 0.15),
)
OTHER_POINTS = dict(
    sillF=([33.8, 1.5, -14], 3),
    sillR=([8.0, 1.5, -14], 3),
    rivF=([51.5, 0.5, 0], 0.6),
    railL=([-2, -2, -8.6], 4),
    railR=([-2, -2, 8.6], 4),
    chipA=([57, 5, -12], 9),
    chipB=([55.3, 4, -13.1], 9),
    chrT=([56, 7, -12.5], 9),
    wing=([52.7, 7.5, -14.8], 9),
    notch=([57, 6, 12], 9),
    doorF=([35, 3.5, -14], 9),
    tabB=([34, -0.5, -15], 9),
    W1=([20, 5, -14], 9),
    dl=([21, 5, -14], 9),
    W2=([16, 10, -13], 9),
    tail=([-9, 10, -12], 9),
    arrT=([52, 10, -4], 9),
    arrS=([47, 11, -3], 9),
    tick=([45, 11, -9], 9),
    flame=([56, 10, 5], 9),
    wl=([56, 9.5, 4], 9),
    dash=([55, 11, 8], 9),
    hubFL=([46.3, 2.3, -14.5], 3),
    hubRL=([0, 2.3, -14.5], 3),
)
F = {k: (v[1], dict(v[2])) for k, v in P.F.items() if k != "G"}
F["D"][1].update(bdR=(1019, 534.5), railR=(1009.5, 550), railL=(1133, 541), t1186r=(1077, 488.5), tGHBr=(1044, 494))
F["D"][1].pop("tGHBf", None)
F["D"][1].pop("panR", None)
F["H"] = ("C2", dict(railR=(803, 295), railL=(940, 297)))
F["I"] = (
    "C2",
    dict(
        bdL=(886, 369.5),
        bdR=(760, 362.5),
        rivF=(842, 222),
        railR=(752, 385),
        railL=(891, 389),
        t1186r=(884, 333),
        t1186f=(895, 297),
        tGHBr=(842, 333),
        tGHBf=(846, 311),
        t2019r=(775, 330),
        t2019f=(776, 286),
    ),
)
EXT = {k: list(v) for k, v in P.EXT.items() if k != "G"}
EXT["H"] = [
    ("FR", "x-", 714.5, 1.5),
    ("FR", "y+", 265.5, 1.2),
    ("FR", "x+", 783, 2),
    ("FL", "x+", 1050, 1.5),
    ("FL", "x-", 983, 2.5),
    ("FL", "y+", 270.5, 1.2),
    ("RR", "y+", 304.5, 1.5),
    ("RL", "y+", 311, 1.5),
    ("RR", "x-", 737, 2.5),
    ("RL", "x+", 1006, 2.5),
]
EXT["I"] = [
    ("FR", "x-", 668, 1.5),
    ("FR", "y+", 280.5, 1.5),
    ("FL", "x+", 1003.5, 1.5),
    ("FL", "y+", 292, 1.5),
    ("RR", "y+", 393, 2),
    ("RL", "y+", 404, 2),
    ("RR", "x-", 687, 2.5),
    ("RL", "x+", 959, 2.5),
]
SG = dict(P.SG)
SG.update(
    rivF=3.0,
    railL=2.0,
    railR=2.0,
    bdL=2.0,
    bdR=2.0,
    txL=2.0,
    txR=2.0,
    t2019r=2.5,
    t2019f=2.5,
    tabB=5.0,
    hubFL=2.5,
    t1186r=2.5,
    t1186f=2.5,
    tGHBr=2.5,
    tGHBf=2.5,
)
_angle = np.linspace(0, 2 * np.pi, 73)[:-1]
CIRCLE = np.c_[np.cos(_angle), np.sin(_angle), np.zeros(72)]


def to_pixels(p, X, f):
    Y = X @ Ro.from_rotvec(p[:3]).as_matrix().T + p[3:6]
    a = Y[..., :2] / Y[..., 2:]
    return a * (1 + LENS * (a**2).sum(-1, keepdims=True)) * f + CENTRE


def undistort(uv, f):
    a = (np.asarray(uv, float) - CENTRE) / f
    b = a.copy()
    for _ in range(8):
        b = a / (1 + LENS * (b**2).sum(-1, keepdims=True))
    return b


# wheel parameters q: yf, yr (axle heights above the plate), Rf, Rr, zfo, zfi, zro, zri, shoulder radius
def wheel_points(w, q):
    fr = w[0] == "F"
    R = q[2] if fr else q[3]
    y = q[0] if fr else q[1]
    zo, zi = (q[4], q[5]) if fr else (q[6], q[7])
    s = -1 if w[1] == "L" else 1
    x = WHEELBASE if fr else 0.0
    b = q[8]
    return np.r_[
        CIRCLE * (R - b) + [x, y, s * zo],
        CIRCLE * R + [x, y, s * (zo - b)],
        CIRCLE * (R - b * 0.3) + [x, y, s * (zo - b * 0.3)],
        CIRCLE * R + [x, y, s * zi],
    ]


def solve(f=1800.0, verbose=True, use=None, seed=None, jack=None, ftol=1e-8):
    fr = [k for k in F if use is None or k in use]
    nm = sorted({n for k in fr for n in F[k][1]})
    idx = {n: i for i, n in enumerate(nm)}
    X0 = np.array([PLATE_POINTS[n][0] if n in PLATE_POINTS else OTHER_POINTS[n][0] for n in nm], float)
    S3 = np.array(
        [
            [PLATE_POINTS[n][1], PLATE_POINTS[n][2], PLATE_POINTS[n][1]]
            if n in PLATE_POINTS
            else [OTHER_POINTS[n][1]] * 3
            for n in nm
        ]
    )
    n6 = 6 * len(fr)
    obs = [(i, idx[n], uv, SG.get(f"{n}_{k}", SG.get(n, 1.2))) for i, k in enumerate(fr) for n, uv in F[k][1].items()]
    ex = [(i, w, d, v, s) for i, k in enumerate(fr) for w, d, v, s in EXT.get(k, [])]
    if seed is not None:
        g = np.random.default_rng(seed)
        obs = [(i, j, np.array(uv) + g.normal(size=2) * s, s) for i, j, uv, s in obs]
        ex = [(i, w, d, v + g.normal() * s, s) for i, w, d, v, s in ex]
    fi = np.array([o[0] for o in obs])
    pi = np.array([o[1] for o in obs])
    uv = np.array([o[2] for o in obs], float)
    sg = np.array([o[3] for o in obs])
    es = np.array([e[4] for e in ex])
    q0 = np.array([2.2, 2.2, 6.5, 6.5, 16.2, 11, 16.4, 11, 1.2])
    qs = np.array([1.0, 1.0, 0.12, 0.12, 0.4, 0.8, 0.4, 0.8, 0.5])
    P0 = []
    for i, k in enumerate(fr):
        n = list(F[k][1])
        o = X0[[idx[a] for a in n]]
        u = undistort([F[k][1][a] for a in n], f)
        if k == "H":  # only two points: start like I
            P0.append(P0[-1] * 1.0 if "I" not in fr else None)
            continue
        best = None
        for fl in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
            ok, r, t = cv2.solvePnP(o, u, np.eye(3), None, flags=fl)
            if ok:
                r, t = cv2.solvePnPRefineLM(o, u, np.eye(3), None, r, t)
                p = np.r_[r.ravel(), t.ravel()]
                e = np.linalg.norm(to_pixels(p, o, f) - np.array([F[k][1][a] for a in n]), axis=1).mean()
                best = (e, p) if t[2] > 0 and (best is None or e < best[0]) else best
        P0.append(best[1])
    if "H" in fr and "I" in fr:  # H: same clip a second earlier, car pitched less; fit wheel edges with a few starts
        ih, ii = fr.index("H"), fr.index("I")
        eh = [e for e in ex if e[0] == ih]
        best = None
        for dp in np.radians(range(-30, 31, 5)):
            p0 = P0[ii].copy()
            p0[:3] = (Ro.from_rotvec([dp, 0, 0]) * Ro.from_rotvec(p0[:3])).as_rotvec()

            def rr(p):
                return np.r_[
                    [
                        (
                            (lambda u: u.max() if d[1] == "+" else u.min())(
                                to_pixels(p, wheel_points(w, q0), f)[:, 0 if d[0] == "x" else 1]
                            )
                            - v
                        )
                        / s
                        for _, w, d, v, s in eh
                    ],
                    (
                        to_pixels(p, X0[[idx["railR"], idx["railL"]]], f)
                        - np.array([F["H"][1]["railR"], F["H"][1]["railL"]])
                    ).ravel()
                    / 6,
                ]

            s = least_squares(rr, p0, loss="soft_l1", x_scale=[0.1, 0.1, 0.1, 10, 10, 30], max_nfev=200)
            if best is None or s.cost < best[0]:
                best = (s.cost, s.x)
        P0[ih] = best[1]
    sc = np.r_[1, 1, 1, 100, 100, 100]

    def unp(v):
        return (
            v[:n6].reshape(-1, 6) * sc,
            v[n6 : n6 + 3 * len(nm)].reshape(-1, 3) * 10,
            v[n6 + 3 * len(nm) : n6 + 3 * len(nm) + 9] * 10,
            v[-1] * 1000,
        )

    def parts(v):
        p, X, q, ff = unp(v)
        R = Ro.from_rotvec(p[:, :3]).as_matrix()
        Y = np.einsum("nij,nj->ni", R[fi], X[pi]) + p[fi, 3:]
        a = Y[:, :2] / Y[:, 2:]
        o = a * (1 + LENS * (a**2).sum(1, keepdims=True)) * ff + CENTRE - uv
        e = np.array(
            [
                (lambda u: u.max() if d[1] == "+" else u.min())(
                    to_pixels(p[i], wheel_points(w, q), ff)[:, 0 if d[0] == "x" else 1]
                )
                - val
                for i, w, d, val, s in ex
            ]
        )
        return o, e

    def res(v):
        p, X, q, ff = unp(v)
        o, e = parts(v)
        r = [(o / sg[:, None]).ravel(), e / es, ((X - X0) / S3).ravel(), (q - q0) / qs, [(ff - f) / 40]]
        if "hubFL" in idx:
            h = X[idx["hubFL"]]
            r.append([(h[0] - WHEELBASE) / 0.15, (h[1] - q[0]) / 0.15, (h[2] + q[4] - 1.0) / 1.0])
        if "hubRL" in idx:
            h = X[idx["hubRL"]]
            r.append([h[0] / 0.15, (h[1] - q[1]) / 0.15, (h[2] + q[6] - 1.0) / 1.0])
        if "railL" in idx:
            r.append((X[idx["railL"]] * [1, 1, -1] - X[idx["railR"]]) / 0.3)
        r.append([(q[4] - q[6]) / 0.6])
        return np.concatenate([np.ravel(a) for a in r])

    v0 = np.r_[(np.array(P0) / sc).ravel(), X0.ravel() / 10, q0 / 10, f / 1000]
    s = least_squares(res, v0, loss="soft_l1", f_scale=2.0, max_nfev=500, x_scale="jac", ftol=ftol)
    p, X, q, ff = unp(s.x)
    o, e = parts(s.x)
    cov = np.linalg.pinv(s.jac.T @ s.jac)
    sd = np.sqrt(np.diag(cov))
    sX = sd[n6 : n6 + 3 * len(nm)].reshape(-1, 3) * 10
    sq = sd[n6 + 3 * len(nm) : -1] * 10
    if verbose:
        print(
            "cost %.1f, f %.0f, rms points %.2f px, wheel edges %.2f px"
            % (s.cost, ff, np.sqrt((o**2).mean()), np.sqrt((e**2).mean()))
        )
        for i, k in enumerate(fr):
            R = Ro.from_rotvec(p[i, :3]).as_matrix()
            cam = -R.T @ p[i, 3:]
            print(
                " ",
                k,
                "camera at",
                cam.round(0),
                "|",
                " ".join("%s(%.1f,%.1f)" % (nm[pi[j]], *o[j]) for j in np.flatnonzero(fi == i)),
                "|",
                " ".join("%s%s %.1f" % (w, d, e[j]) for j, (ii, w, d, _, _) in enumerate(ex) if ii == i),
            )
        for n in nm:
            print("  %-6s %7.2f %7.2f %7.2f   sd %.2f %.2f %.2f" % (n, *X[idx[n]], *sX[idx[n]]))
        print(
            "  axle height above plate: front %.2f+-%.2f rear %.2f+-%.2f; R front %.2f+-%.2f rear %.2f+-%.2f; front "
            "z %.2f..%.2f rear z %.2f..%.2f shoulder %.2f"
            % (q[0], sq[0], q[1], sq[1], q[2], sq[2], q[3], sq[3], q[5], q[4], q[7], q[6], q[8])
        )
    return dict(fr=fr, nm=nm, idx=idx, p=p, X=X, q=q, f=ff, o=o, e=e, sX=sX, sq=sq, cost=s.cost)


if __name__ == "__main__":
    r = solve()
    np.savez(
        "car/ba3.npz",
        **{k: np.array(v) for k, v in r.items() if k != "idx"},
        WBu=WHEELBASE,
    )
