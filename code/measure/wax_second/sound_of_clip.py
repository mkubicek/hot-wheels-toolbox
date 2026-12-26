# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Sound of the wax clip in real time. The clip is slowed down five times, so the sound is played five times faster.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/sound_of_clip.py

Input   the clip of the wax test (private; ffmpeg reads its stereo sound)
Output  work/wax_second/sound/sound.npy: one channel, 48,000 values per real second. Takes some seconds.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()


raw = subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        private_file("wax_clip"),
        "-map",
        "0:2",
        "-vn",
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "-",
    ],
    capture_output=True,
    check=True,
).stdout  # stream 2 of the file is the stereo sound, 48,000 values per second of the clip
x = np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.float32) / 32768
mono = x.mean(1)
y = resample_poly(mono.astype(np.float64), 1, 5).astype(np.float32)
np.save("wax_second/sound/sound.npy", y)
print(len(y) / 48000, "real seconds")
