# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""CHECK: pitch of the motor in the launch clips with another method, every harmonic on its own over whole blocks.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/motor_sound/pitch_in_clips_second.py

Input   the four launch clips (private; ffmpeg reads them), clips/launch_list.py
Output  for harmonics 1 to 7 of every block: median pitch of the clear pieces, and the pitch of the mean spectrum.
        Harmonic 1: A,D 248.5 and 248.5, A,E 260.6 and 260.3, B,D 248.3 and 248.6, B,E 265.0 and 263.8 Hz
Time    about 20 seconds
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS, SCORES
from motor_sound.pitch_in_clips import SLOWED, read_sound

if __name__ == "__main__":
    for clip, seconds in LAUNCH_SECONDS.items():
        launches = [float(t) for t in seconds.replace("|", " ").split()]
        n1 = len(SCORES[clip].split()[0])
        sound, rate = read_sound(clip)
        sound = sound - sound.mean()
        for car, block in (("C1", launches[:n1]), ("C2", launches[n1:])):
            y = sound[int((block[0] - 8) * rate) : int((block[-1] + 4) * rate)]
            length = int(16 * rate)  # pieces of 16 s of video
            window = np.hanning(length)
            f = np.fft.rfftfreq(2**20, 1 / rate) * SLOWED
            top = int(2200 / SLOWED / (rate / 2**20))
            spectra = np.array(
                [
                    np.abs(np.fft.rfft(y[s : s + length] * window, 2**20))[:top]
                    for s in range(0, len(y) - length, length // 4)
                ]
            )
            f = f[: spectra.shape[1]]
            row = []
            for h in range(1, 8):
                k = (f > h * 240) & (f < h * 272)
                part = spectra[:, k]
                pitch = f[k][part.argmax(1)] / h
                clear = 20 * np.log10(part.max(1) / np.median(part, 1)) > 16
                mean = np.exp(np.log(part + 1e-9).mean(0))
                middle = np.median(pitch[clear]) if clear.sum() > 2 else float("nan")
                row.append(
                    f"h{h} {middle:.1f} ({clear.sum()} of {len(clear)}), mean spectrum {f[k][mean.argmax()] / h:.1f} "
                    f"{20 * np.log10(mean.max() / np.median(mean)):.0f} dB"
                )
            print(clip, car, " | ".join(row))
