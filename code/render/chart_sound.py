# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2", "scipy>=1.13"]
# ///
"""Chart: the hum of the motor, running empty. Its pitch follows the speed of the motor.

    JFD12_PRIVATE=<folder> uv run code/render/chart_sound.py
    JFD12_PRIVATE=<folder> uv run code/render/chart_sound.py --simple     only the two hums, one above the other

NEEDS PRIVATE DATA: four phone recordings of the motor, motor_A_D, motor_A_E, motor_B_D and motor_B_E (track and
batteries, any format that ffmpeg reads). They are not in this repository, because voices can be heard on them.
The pitches that this script finds are in data/motor_pitch.csv.

Input    the four recordings; the program ffmpeg must be installed
Output   out/render/charts/motor_sound.png or motor_sound_simple.png, 1600 x 900 pixels, both also in figures/
Time     5 seconds
"""

import subprocess

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.signal import resample_poly, spectrogram

import render_data as data
import style

RATE = 4000  # values per second that are kept; enough for pitches up to 2000 Hz
FROM_SECOND, TO_SECOND = 6, 12  # the motor runs evenly here
LOWEST, HIGHEST = 236, 272  # Hz, the strongest hum of both motors lies in between
GLOW = LinearSegmentedColormap.from_list("glow", ["#0e1013", "#3b2417", "#9a4a1f", "#f0a04b", "#fff3d6"])

TRACKS = (("A", "Motor A", style.TRACK_A), ("B", "Motor B", style.TRACK_B))
SETS = (("D", "Duracell, slightly more used", 0.815), ("E", "Energizer, newer", 0.505))  # last: height on the page


def read_sound(track, cells):
    path = data.private_file(f"motor_{track}_{cells}", "sound recordings of the motor")
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return resample_poly(np.frombuffer(raw, np.float32), 1, 48000 // RATE)


def loudness_by_pitch(sound):
    """Pitches between LOWEST and HIGHEST, and how loud each one is while the motor runs evenly."""
    part = sound[FROM_SECOND * RATE : TO_SECOND * RATE]
    size = 1 << 17  # much longer than the sound itself, so that the steps between the pitches get small (0.03 Hz)
    loudness = np.abs(np.fft.rfft(part * np.hanning(len(part)), size))
    pitch = np.fft.rfftfreq(size, 1 / RATE)
    wanted = (pitch > LOWEST) & (pitch < HIGHEST)
    return pitch[wanted], loudness[wanted]


def draw_start_of_motor(page):
    """Left: motor A while it speeds up."""
    axes = page.add_axes([0.065, 0.215, 0.42, 0.57])
    pitch, seconds, strength = spectrogram(
        read_sound("A", "E"), RATE, window="hann", nperseg=1024, noverlap=960, mode="magnitude"
    )
    shown = pitch < 1700
    decibel = 20 * np.log10(strength + 1e-7)[shown]
    darkest, brightest = np.percentile(decibel, 55), np.percentile(decibel, 99.85)
    axes.pcolormesh(
        seconds - 1,  # the motor was switched on one second after the start of the recording
        pitch[shown],
        decibel,
        cmap=GLOW,
        vmin=darkest,
        vmax=brightest,
        shading="auto",
        rasterized=True,
    )
    axes.set_xlim(0, 9)
    axes.set_xlabel("seconds after switching on")
    axes.set_ylabel("pitch in Hz")
    axes.set_title("Motor A spinning up, with overtones", loc="left", size=19, color=style.INK, pad=12)
    axes.spines[["top", "right"]].set_visible(False)


def draw_pitches(page):
    """Right: the strongest hum of both tracks, once for each set of batteries."""
    left, width = 0.565, 0.325
    whole_page = page.add_axes([0, 0, 1, 1], zorder=9)
    whole_page.set_xlim(0, 1)
    whole_page.set_ylim(0, 1)
    whole_page.axis("off")
    for cells, set_name, top in SETS:
        page.text(left, top, set_name, size=19, weight="bold", va="center")
        strongest, heights = [], []
        for i, (track, track_name, colour) in enumerate(TRACKS):
            pitch, loudness = loudness_by_pitch(read_sound(track, cells))
            peak = pitch[loudness.argmax()]
            bottom = top - 0.127 - i * 0.12
            axes = page.add_axes([left, bottom, width, 0.095])
            axes.fill_between(pitch, loudness / loudness.max(), color=colour, lw=0)
            axes.set_xlim(LOWEST, HIGHEST)
            axes.set_ylim(0, 1.12)
            axes.set_yticks([])
            axes.spines[["top", "right", "left"]].set_visible(False)
            axes.text(LOWEST + 0.3, 0.52, track_name, size=17, color=style.INK)
            axes.text(peak + 1.3, 0.5, f"{peak:.1f} Hz", size=21, weight="bold")
            if cells == "E" and track == "B":  # only the lowest one gets numbers
                axes.set_xlabel("pitch of the strongest hum in Hz")
            else:
                axes.set_xticklabels([])
            print(f"track {track}, batteries {cells}: {peak:.1f} Hz")
            strongest.append(peak)
            heights.append(bottom + 0.045)
        lower = 100 * (strongest[1] - strongest[0]) / strongest[1]
        print(f"batteries {cells}: motor A {lower:.2f} % lower")
        x = left + width + 0.012
        bracket = [heights[0], heights[0], heights[1], heights[1]]
        whole_page.plot([x, x + 0.008, x + 0.008, x], bracket, color=style.MUTED, lw=2)
        text = f"{lower:.1f}%\nlower"
        whole_page.text(x + 0.016, sum(heights) / 2, text, size=19, weight="bold", va="center", linespacing=1.15)


def hum(track, switched_on):
    """How strong every pitch from 130 to 300 Hz is in the 7 seconds after switching on, from 0 to 1."""
    pitch, seconds, strength = spectrogram(
        read_sound(track, "E"), RATE, window="hann", nperseg=1536, noverlap=1504, nfft=16384, mode="magnitude"
    )
    shown = (pitch > 130) & (pitch < 300)
    moments = np.linspace(0, 7, 1400) + switched_on
    decibel = 20 * np.log10(strength[shown] + 1e-7)
    decibel = np.stack([np.interp(moments, seconds, row) for row in decibel])
    darkest, brightest = np.percentile(decibel, 90), np.percentile(decibel, 99.7)
    return pitch[shown], np.clip((decibel - darkest) / (brightest - darkest), 0, 1) ** 1.6


def measured_pitch(track, cells):
    """Pitch in Hz of the motor alone, from data/motor_pitch.csv."""
    rows = data.read_rows("motor_pitch.csv")
    (row,) = [r for r in rows if (r["track"], r["cells"]) == (track, cells) and r["where"].startswith("motor alone")]
    return float(row["pitch_hz"])


def draw_both_motors(folder):
    """The simple picture: the hum of both motors with the same batteries, motor A orange, motor B blue."""
    page = style.chart_page(
        "Is motor A just weaker?",
        "Slower motors hum lower. So I recorded both with a phone, same batteries in both.",
    )
    axes = page.add_axes([0.065, 0.185, 0.645, 0.61])
    light = 1 - np.array(to_rgb(style.BACKGROUND)) * np.ones((1, 1, 3))
    for (track, _, colour), switched_on in zip(TRACKS, (1.0, 0.36)):  # seconds after the start of each recording
        pitch, strength = hum(track, switched_on)
        light = light * (1 - strength[..., None] * np.minimum(np.array(to_rgb(colour)) * 1.08, 1))
    axes.imshow(1 - light, origin="lower", aspect="auto", extent=[0, 7, pitch[0], pitch[-1]], interpolation="bilinear")
    axes.set_xlabel("seconds after switching on")
    axes.set_ylabel("pitch in Hz")
    axes.spines[["top", "right"]].set_visible(False)
    axes.text(6.9, 270, "Motor B", size=23, weight="bold", color=style.TRACK_B, ha="right")
    axes.text(6.9, 246, "Motor A", size=23, weight="bold", color=style.TRACK_A, ha="right", va="top")
    lower = {}
    for cells, _, _ in SETS:  # measured with the motor running empty, data/motor_pitch.csv
        pitch_a, pitch_b = (measured_pitch(track, cells) for track in "AB")
        lower[cells] = f"{100 * (1 - pitch_a / pitch_b):.0f}% lower"
    page.text(0.735, 0.655, lower["E"], size=40, weight="bold", va="center")
    page.text(0.735, 0.585, f"With the other batteries:\n{lower['D']}.", size=19, color=style.MUTED, va="center")
    page.text(0.05, 0.043, "But it shoots the car out just as fast, within 2%.", size=24, va="center")
    style.save_chart(page, folder, "motor_sound_simple.png")


def main():
    parser = style.chart_options(__doc__)
    parser.add_argument("--simple", action="store_true", help="only the two hums, one above the other")
    options = parser.parse_args()
    folder = options.out
    for track, _, _ in TRACKS:  # stop before any work is done if a recording is missing
        for cells, _, _ in SETS:
            data.private_file(f"motor_{track}_{cells}", "sound recordings of the motor")
    if options.simple:
        draw_both_motors(folder)
        return
    page = style.chart_page(
        "We recorded the motors with a phone. Motor A hums lower.",
        "Running empty, motor A hums 3 to 4% lower, with slightly used and with newer batteries.",
    )
    draw_start_of_motor(page)
    draw_pitches(page)
    note = "Duracells slightly more used, but still well above 1.5 V each. So compare A with B within one set."
    page.text(0.05, 0.078, note, size=20.5, color=style.MUTED)
    note = "Just before the filmed launches the difference was smaller: none with the Duracells, about 1.5% with the Energizers."
    page.text(0.05, 0.033, note, size=20.5, color=style.MUTED)
    style.save_chart(page, folder, "motor_sound.png")


if __name__ == "__main__":
    main()
