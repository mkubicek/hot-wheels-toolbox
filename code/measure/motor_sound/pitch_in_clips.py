# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""RESULT: pitch of the motor in the launch clips, from the quiet seconds before every launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/motor_sound/pitch_in_clips.py

Input   the four launch clips (private; ffmpeg reads them), clips/launch_list.py
Output  median and scatter for every track, set of cells and car, from three different pieces of sound. The document
        gives the first line of every group, only for C2 on B with cells E the third one: there the first piece finds
        the motor in 4 of 13 launches and one of them is wrong.
Time    about 10 seconds

The motor runs all the time. The clips are slowed down five times, their sound too: real pitch = 5 x pitch in the clip.
A launch counts only if the line of the motor stands more than 14 dB above its surroundings.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS, SCORES

SLOWED = 5
# start and end of the piece of sound, in seconds of the video before the launch
PIECES = ((6.0, 1.2), (4.5, 1.0), (8.0, 1.5))


def read_sound(clip):
    """sound of a clip as one channel with 4000 samples per second"""
    wav = f"motor_sound/{clip}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", clip_file(clip), "-vn", "-ac", "1", "-ar", "4000", wav], check=True
    )
    rate, x = wavfile.read(wav)
    return x.astype(float), rate


def motor_line(sound, rate, start, end):
    """loudest pitch between 243 and 270 Hz (real), and how far it stands above its surroundings in dB"""
    a, b = int(start * rate), int(end * rate)
    spectrum = np.abs(np.fft.rfft(sound[a:b] * np.hanning(b - a), 2**18))
    f = np.fft.rfftfreq(2**18, 1 / rate) * SLOWED
    k = (f > 243) & (f < 270)
    i = int(spectrum[k].argmax())
    around = np.median(spectrum[(f > 225) & (f < 290)])
    return f[k][i], 20 * np.log10(spectrum[k][i] / around)


if __name__ == "__main__":
    for clip, seconds in LAUNCH_SECONDS.items():
        launches = [float(t) for t in seconds.replace("|", " ").split()]
        n1 = len(SCORES[clip].split()[0])  # the first launches are those of car C1
        sound, rate = read_sound(clip)
        for before, after in PIECES:
            line = np.array([motor_line(sound, rate, t - before, t - after) for t in launches])
            clear = line[:, 1] > 14
            for car, part in (("C1", slice(0, n1)), ("C2", slice(n1, None))):
                p = line[part][clear[part]][:, 0]
                print(
                    f"{clip} {car}, {before} to {after} s before the launch: median {np.median(p):.2f} Hz, scatter "
                    f"{p.std(ddof=1):.1f}, clear in {len(p)} of {len(line[part])} launches"
                )
