# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""RESULT: pitch of each motor running alone, from the four sound recordings.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/motor_sound/pitch_alone.py

Input   motor_A_D.*, motor_A_E.*, motor_B_D.*, motor_B_E.* (private; ffmpeg reads them)
Output  pitch in Hz from 3 to 13 s after the start: A,D 246.2, A,E 255.2, B,D 255.2, B,E 262.8, and how fast the motor
        gets there
Time    about 5 seconds

data/motor_pitch.csv was made by code/render/chart_sound.py, which looks at 6 to 12 s and gives 0.1 Hz more for two of
the four.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()


np.seterr(divide="ignore", invalid="ignore")  # the recordings start with silence
RECORDINGS = ("motor_A_D", "motor_A_E", "motor_B_D", "motor_B_E")


def read_sound(name):
    """the recording as one channel, and its samples per second"""
    wav = f"motor_sound/{name}.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", private_file(name), "-vn", wav], check=True)
    rate, x = wavfile.read(wav)
    x = x.astype(float) / 32768
    return (x if x.ndim == 1 else x.mean(1)), rate


def pitch_over_time(sound, rate, start, length, step, low, high):
    """for every piece of sound: time since the start, loudest pitch between low and high, how far it stands above the
    noise in dB, half of the loudest pitch one octave higher (a check)"""
    n = 2**19  # the piece is filled up with zeros, so the spectrum has steps of 0.1 Hz or less
    f = np.fft.rfftfreq(n, 1 / rate)
    k = (f > low) & (f < high)
    k2 = (f > 2 * low) & (f < 2 * high)
    window = np.hanning(length)
    out = []
    for i in range(0, len(sound) - length, step):
        spectrum = np.abs(np.fft.rfft(sound[i : i + length] * window, n))
        a = spectrum[k]
        out.append(
            (
                (i + length / 2) / rate - start,
                f[k][a.argmax()],
                20 * np.log10(a.max() / np.median(a)),
                f[k2][spectrum[k2].argmax()] / 2,
            )
        )
    return np.array(out)


def time_to_reach(track, pitch, share):
    """first time from which five pieces in a row are above this share of the final pitch and not far from it"""
    for i, row in enumerate(track[:-4]):
        five = track[i : i + 5, 1]
        if (five > share * pitch).all() and (abs(five / pitch - 1) < 0.08).all():
            return row[0]
    return np.nan


if __name__ == "__main__":
    for name in RECORDINGS:
        sound, rate = read_sound(name)
        loudness = np.array([np.sqrt((sound[i : i + 480] ** 2).mean()) for i in range(0, len(sound) - 480, 480)])
        start = np.argmax(loudness > 0.03) * 480 / rate
        slow = pitch_over_time(sound, rate, start, rate // 2, rate // 10, 170, 300)
        fast = pitch_over_time(sound, rate, start, int(0.12 * rate), rate // 50, 120, 300)
        steady = slow[(slow[:, 0] > 3) & (slow[:, 0] < 13)]
        pitch = np.median(steady[:, 1])
        spin_up = fast[(fast[:, 0] > 0.1) & (fast[:, 2] > 12)]
        between = lambda a, b: np.median(slow[(slow[:, 0] > a) & (slow[:, 0] < b), 1])
        print(
            f"{name}  3 to 13 s: {pitch:.2f} Hz, half of the pieces between {np.percentile(steady[:, 1], 25):.2f} and "
            f"{np.percentile(steady[:, 1], 75):.2f}, n {len(steady)} | 1-2 s {between(1, 2):.1f}, 3-4 s "
            f"{between(3, 4):.1f}, 7-8 s {between(7, 8):.1f}, 12-13 s {between(12, 13):.1f} | half of the octave "
            f"{np.median(steady[:, 3]):.1f} | {np.median(steady[:, 2]):.0f} dB above the noise | 95% of the pitch "
            f"after "
            f"{time_to_reach(spin_up, pitch, 0.95):.2f} s, 98% after {time_to_reach(spin_up, pitch, 0.98):.2f} s"
        )
