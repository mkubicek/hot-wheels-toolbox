# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""CHECK: the same four recordings with another method, a sum over six harmonics and a smooth path through the pitch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/motor_sound/pitch_alone_second.py

Input   motor_A_D.*, motor_A_E.*, motor_B_D.*, motor_B_E.* (private; ffmpeg reads them)
Output  A,D 246.2, A,E 255.2, B,D 255.2, B,E 262.8 Hz
Time    some seconds
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()


def read_sound(f, sr=8000):
    return np.frombuffer(
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", f, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True,
        ).stdout,
        np.float32,
    ), sr


def pitch_over_time(x, sr, lo=185, hi=330, n=4096, hop=800):
    w = np.hanning(n)
    F = np.array([np.abs(np.fft.rfft(x[i : i + n] * w, 4 * n)) for i in range(0, max(1, len(x) - n), hop)])
    fr = np.fft.rfftfreq(4 * n, 1 / sr)
    # pitches to try, in Hz
    c = np.arange(lo, hi, 0.25)
    L = np.log(F + 1e-4 * F.max())
    # take out the slow part of the spectrum, only the lines stay
    base = np.array([np.convolve(l, np.ones(161) / 161, "same") for l in L])
    L = L - base
    S = np.zeros((len(F), len(c)))
    for k in (1, 2, 3, 4, 5, 6):
        S += np.array([np.interp(c * k, fr, l) for l in L]) / k**0.5
    # smooth path through the pitch candidates
    J = S[0].copy()
    B = []
    W = 12
    for s in S[1:]:
        best = np.full(len(c), -1e9)
        arg = np.zeros(len(c), int)
        for d in range(-W, W + 1):
            q = np.full(len(c), -1e9)
            q[max(0, d) : len(c) + min(0, d)] = J[max(0, -d) : len(c) - max(0, d)]
            q = q - 0.02 * abs(d)
            m = q > best
            best[m] = q[m]
            arg[m] = d
        J = best + s
        B.append(arg)
    i = int(J.argmax())
    P = [i]
    for a in B[::-1]:
        i = i - a[i]
        P.append(i)
    P = np.array(P[::-1])
    return np.arange(len(P)) * hop / sr + n / 2 / sr, c[P], S[np.arange(len(P)), P], np.sqrt((F**2).mean(1))


if __name__ == "__main__":
    for f in ("motor_A_D", "motor_A_E", "motor_B_D", "motor_B_E"):
        x, sr = read_sound(private_file(f))
        t, p, s, e = pitch_over_time(x, sr)
        loud = e > 0.35 * np.percentile(e, 90)
        q = p[loud]
        h, b = np.histogram(q, np.arange(184, 332, 2))
        m = b[h.argmax()] + 1
        st = np.abs(q - m) < 5
        print(
            "%s: %.1f s, motor sound %.1f s, steady pitch %.1f Hz (middle half %.1f to %.1f), share of time near it "
            "%.0f %%"
            % (
                f,
                len(x) / sr,
                loud.sum() * 0.1,
                np.median(q[st]),
                *np.percentile(q[st], [25, 75]),
                100 * st.mean(),
            )
        )
