# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""GUESS: mass, centre of mass and inertia of the car from a model with thin walls. The car was never weighed.

Needs no private data, JFD12_PRIVATE may be an empty folder.

    JFD12_PRIVATE=<folder> uv run code/measure/car/mass_model.py

Input   none, JFD12_PRIVATE may be an empty folder. The outline is measured, wall thickness and density are assumed.
Output  work/car/massmc.npz: 1500 trials with different thicknesses and densities; mean 30 g, scatter 4 g
Time    about 5 seconds
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


SCALE, SCALE_ERROR = 0.949, 0.012


def line(x, X, Y):
    return np.interp(x, X, Y)


def sheet(P, a):
    return np.asarray(P, float), np.asarray(a, float)


d = 0.5
# --- metal base (surface elements in pu, area in pu^2)
_x = np.arange(-12.25, 58.6, d)
half_width = lambda x: line(
    x,
    [-12.3, -10, -8, 8, 8.01, 20, 33, 34, 38.9, 39, 54.5, 54.6, 56, 57.5, 58.6],
    [6, 9, 9.4, 9.4, 13, 13, 13.5, 12.4, 12.2, 8.8, 8.8, 14, 12.5, 8, 1],
)
base_height = lambda x: line(x, [-12.3, 0, 54, 56.2, 58.6], [0, 0, 0, 0.93, 1.3])
pl = np.array(
    [
        (x, base_height(x), z)
        for x in _x
        for z in np.arange(-15.25, 15.5, d)
        if abs(z) < half_width(x) and np.hypot(x - 52.2, z) > 3.2 and np.hypot(x + 7.2, z) > 3.2
    ]
)
nose = lambda z: line(
    abs(z), [0, 2, 4, 6, 8, 10, 12, 13.7, 15.6], [59.1, 59.05, 58.9, 58.7, 58.4, 58.0, 57.5, 56.9, 53.6]
)
tail = lambda z: line(
    abs(z), [0, 2, 4, 6, 7, 8, 10, 12, 14, 15.5], [-14.4, -14.4, -14.25, -14, -13.7, -13.3, -12.5, -10.8, -8.8, -7.5]
)
Z = np.arange(-15.25, 15.5, d)
dl = np.hypot(d, np.gradient(nose(Z)))
bump = []
ba = []
for z, l in zip(Z, dl):
    for y in np.arange(1.25, (4.3 if abs(z) < 9 else 7.5), d):
        bump.append((nose(z) - 0.5 - (1.3 if y < 2 else 0), y, z))
        ba.append(l * d)
sill = [
    (x, y, s * (13 + 0.45 * min(y, 5))) for x in np.arange(8, 34, d) for y in np.arange(0.25, 6.5, d) for s in (-1, 1)
]
well = [(x, y, s * 8.75) for x in np.arange(39, 54.5, d) for y in np.arange(0.25, 4, d) for s in (-1, 1)] + [
    (x, y, s * 8.75)
    for x in np.arange(-8, 9, d)
    for y in np.arange(-3.0, 3.5, d)
    if y > -3.1 * (1 - (x / 9) ** 2)
    for s in (-1, 1)
]
dt = np.hypot(d, np.gradient(tail(Z)))
val = [(tail(z) + 1.8 * (1 - y / 8), y, z) for z in Z if abs(z) < 13.5 for y in np.arange(0.25, 8, d)]
va = [l * d for z, l in zip(Z, dt) if abs(z) < 13.5 for y in np.arange(0.25, 8, d)]
base = [
    sheet(pl, np.full(len(pl), d * d)),
    sheet(bump, ba),
    sheet(sill, np.full(len(sill), d * d)),
    sheet(well, np.full(len(well), d * d)),
    sheet(val, va),
]
# --- clear body shell
top = lambda x: line(
    x,
    [-14.4, -11, -6, 2, 8, 19, 26, 30, 34, 37, 47, 50, 52, 53.6, 55, 58, 59],
    [8.5, 12.5, 15, 18, 19.3, 19.4, 19, 18.2, 17, 15.8, 13.7, 13.1, 12.2, 11.5, 10.8, 9.2, 6.5],
)
sh = []
sa = []
for x in np.arange(-14.15, 59, d):
    zm = min(15.0, max([abs(z) for z in Z if tail(z) <= x <= nose(z)] or [0.5]))
    yt = top(x)
    ysh = min(11.5, yt - 0.5)
    rz = min(zm * 0.95, 8.5 if -2 < x < 40 else 11.0)
    st = np.hypot(1, (top(x + 0.25) - top(x - 0.25)) / 0.5)
    # flat roof / hood, sloping side windows, vertical flank
    for z in np.arange(-rz + d / 2, rz, d):
        sh.append((x, yt - 0.25 * (abs(z) / rz) ** 2, z))
        sa.append(d * d * st)
    L = np.hypot(zm - rz, yt - ysh)
    n = max(1, int(round(L / d)))
    for i in range(n):
        q = (i + 0.5) / n
        for s in (-1, 1):
            sh.append((x, yt + (ysh - yt) * q, s * (rz + (zm - rz) * q)))
            sa.append(d * L / n)
    yl = 10.0 if (abs(x - 46.35) < 7.5 or abs(x) < 7.5) else (6.0 if x > 8 else 8.0)
    for y in np.arange(yl, ysh, d):
        for s in (-1, 1):
            sh.append((x, y, s * zm))
            sa.append(d * d)
for z in Z:  # front and rear skin of the shell
    if abs(z) < 14:
        sh += [(nose(z), y, z) for y in np.arange(6.8, 9, d)]
        sa += [d * d] * len(np.arange(6.8, 9, d))
shell = sheet(sh, sa)
inn = [(x, 5.0, z) for x in np.arange(-11, 56, d) for z in np.arange(-10, 10, d)] + [
    (x, y, s * 10.5) for x in np.arange(-11, 56, d) for y in np.arange(5, 10, d) for s in (-1, 1)
]
inner = sheet(inn, np.full(len(inn), d * d))


def props(P, m):
    M = m.sum()
    c = (P * m[:, None]).sum(0) / M
    Q = P - c
    I = np.array(
        [
            (m * (Q[:, 1] ** 2 + Q[:, 2] ** 2)).sum(),
            (m * (Q[:, 0] ** 2 + Q[:, 2] ** 2)).sum(),
            (m * (Q[:, 0] ** 2 + Q[:, 1] ** 2)).sum(),
        ]
    )
    return M, c, I


def sample(g, mean=False):
    N = lambda m, s: m if mean else m + s * g.standard_normal()
    s = N(SCALE, SCALE_ERROR)
    T = lambda m, sd, lo: max(lo, N(m, sd))
    rz = N(6.65, 0.05)
    tb = T(1.2, 0.2, 0.8)
    parts = []
    fac = [
        1.0,
        T(1.5, 0.4, 0.8),
        T(1.0, 0.25, 0.4),
        T(0.85, 0.2, 0.4),
        T(1.0, 0.3, 0.4),
    ]  # thickness of bumper, sills, wells/rails, tail face relative to the plate
    for (P, a), f in zip(base, fac):
        parts.append((P * s, a * s * s * tb * f * rz * 1e-3))
    ribs = T(0.8, 0.5, 0.0)  # ribs, pins and lettering on the inside of the base, spread like the plate
    P, a = base[0]
    parts.append((P * s + [0, 1.8, 0], a / a.sum() * ribs))
    mb = sum(m.sum() for _, m in parts)
    parts += [
        (np.array([[54 * s, 3 * s, 0.0]]), np.array([1.0 if mean else 2.0 * g.random()])),
        (np.array([[-9 * s, 3 * s, 0.0]]), np.array([0.7 if mean else 1.4 * g.random()])),
    ]
    mb += parts[-1][1][0] + parts[-2][1][0]  # unseen solid lumps front and rear
    P, a = shell
    ts = T(1.2, 0.2, 0.7)
    parts.append((P * s, a * s * s * ts * N(1.12, 0.05) * 1e-3))
    parts += [
        (np.array([[x * s, y * s, 0.0]]), np.array([T(0.18, 0.05, 0.05)])) for x in (52.2, -7.2) for y in (3.0, 9.0)
    ]
    P, a = inner
    mi = T(2.2, 0.6, 0.8)
    w = a * np.exp(-((P[:, 0] - N(20, 8)) ** 2) / 2 / 22.0**2)
    parts.append((P * s + [0, N(0, 1.0), 0], w / w.sum() * mi))
    mw = T(0.42, 0.1, 0.2)
    ax = T(0.21, 0.04, 0.12)
    tt = np.linspace(0, 2 * np.pi, 13)[:-1]
    for x, y, R, z0 in ((46.35, 3.37, 6.4, 13.1), (0, 2.26, 6.6, 13.4)):
        for sg in (-1, 1):
            parts.append(
                (
                    np.c_[x + 0.75 * R * np.cos(tt), y + 0.75 * R * np.sin(tt), np.full(12, sg * z0)] * s,
                    np.full(12, mw / 12),
                )
            )
        zz = np.linspace(-15, 15, 31)
        parts.append((np.c_[np.full(31, x), np.full(31, y), zz] * s, np.full(31, ax / 31)))
    P = np.vstack([p for p, _ in parts])
    m = np.concatenate([q for _, q in parts])
    M, c, I = props(P, m)
    gy = np.interp(c[0] / s, [0, 46.35], [-4.30, -3.25]) * s  # road under the CoM
    return dict(
        s=s,
        m=M,
        base=mb,
        shell=(shell[1].sum() * s * s * ts * 1.12e-3),
        inner=mi,
        wheels=4 * mw,
        axles=2 * ax,
        xc=c[0],
        yc=c[1] - gy,
        zc=c[2],
        Ipitch=I[2],
        Iyaw=I[1],
        Iroll=I[0],
        k=np.sqrt(I[2] / M),
        frac=c[0] / (46.35 * s),
        mf=M * c[0] / (46.35 * s),
    )


if __name__ == "__main__":
    r0 = sample(None, True)
    print(
        "areas (pu^2): plate %.0f bumper %.0f sills %.0f wells %.0f tail face %.0f | shell %.0f inner %.0f"
        % (*[a.sum() for _, a in base], shell[1].sum(), inner[1].sum())
    )
    print("central:", {k: round(float(v), 3) for k, v in r0.items()})
    g = np.random.default_rng(1)
    R = [sample(g) for _ in range(1500)]
    K = list(r0)
    A = np.array([[r[k] for k in K] for r in R])
    np.savez("car/massmc.npz", A=A, K=K)
    for k, a in zip(K, A.T):
        print("%-7s mean %.3f sd %.3f" % (k, a.mean(), a.std()))
    w = np.exp(-((A[:, 1] - 32) ** 2) / 2 / 6.0**2)
    w /= w.sum()
    print("weighted with the usual weight of such cars, 32+-6 g:")
    [
        print("   %-7s mean %.3f sd %.3f" % (k, (w * a).sum(), np.sqrt((w * a * a).sum() - (w * a).sum() ** 2)))
        for k, a in zip(K, A.T)
    ]
    c = np.corrcoef(A.T)
    print(
        "correlation of mass with k %.2f, xc %.2f, yc %.2f"
        % (c[1, K.index("k")], c[1, K.index("xc")], c[1, K.index("yc")])
    )
