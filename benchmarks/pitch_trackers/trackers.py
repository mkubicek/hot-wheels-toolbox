# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2"]
# ///
"""Reads the pitch of a running toy motor from a sound, in three ways.

    uv run benchmarks/pitch_trackers/trackers.py recording.wav [more files]

Input    sound or film files that begin shortly before the motor is switched on and last at least 13 s; the program
         ffmpeg must be installed. Our own four recordings are private.
Output   one line for each file, on the screen
Time     1 second for each file

strongest_line   The loudest pitch between 170 and 300 Hz in windows of half a second. Simple, and it does not know
                 what a motor sounds like.
harmonic_sum     Looks for a pitch whose overtones are there as well: it adds up how far the pitch and its next five
                 overtones stand out from the noise. Then it takes the path through all windows that is loudest and
                 has no jumps.
one_spectrum     One spectrum of the six seconds from 6 to 12 s. The numbers in data/motor_pitch.csv were read this way.

All three give the pitch of the hum in Hz. That is a sign of the motor speed, not turns per minute.
synthetic_test.py checks them on made-up sounds with a known pitch.
"""

import pathlib
import subprocess
import sys

import numpy as np


def read_sound(path, rate):
    """A sound or film file as one row of numbers from -1 to 1."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        sys.exit(f"ffmpeg cannot read this file. {result.stderr.decode().strip()}")
    return np.frombuffer(result.stdout, np.float32).astype(float)


# ---------------------------------------------------------------- 1. strongest line


def strongest_line(sound, rate, lowest=170, highest=300):
    """Times in s and the loudest pitch in Hz, ten times per second."""
    window, hop = rate // 2, rate // 10
    size = round(rate * 2**19 / 48000)  # zeros behind each window make the steps between the pitches 0.09 Hz small
    pitch = np.fft.rfftfreq(size, 1 / rate)
    wanted = (pitch > lowest) & (pitch < highest)
    shape = np.hanning(window)
    starts = np.arange(0, len(sound) - window, hop)
    found = [np.abs(np.fft.rfft(sound[start : start + window] * shape, size))[wanted].argmax() for start in starts]
    return (starts + window / 2) / rate, pitch[wanted][found]


def switched_on(sound, rate, threshold=0.03):
    """Time of the first 10 ms that are louder than the threshold."""
    block = rate // 100
    blocks = sound[: len(sound) // block * block].reshape(-1, block)
    return np.argmax(np.sqrt((blocks**2).mean(1)) > threshold) * 0.01


def from_3_to_13_s(time, sound, rate):
    """Which windows lie 3 to 13 s after switching on."""
    time = time - switched_on(sound, rate)
    return (time > 3) & (time < 13)


def steady_by_strongest_line(sound, rate):
    """Middle pitch from 3 to 13 s after switching on."""
    time, pitch = strongest_line(sound, rate)
    return np.median(pitch[from_3_to_13_s(time, sound, rate)])


# ---------------------------------------------------------------- 2. harmonic sum


def harmonic_sum(sound, rate, lowest=185, highest=330):
    """Times in s, pitch in Hz and loudness, ten times per second. Made for 8000 values per second."""
    window, hop = 4096, rate // 10
    shape = np.hanning(window)
    starts = range(0, max(1, len(sound) - window), hop)
    spectra = np.array([np.abs(np.fft.rfft(sound[start : start + window] * shape, 4 * window)) for start in starts])
    steps = np.fft.rfftfreq(4 * window, 1 / rate)

    # how far each pitch stands out from the 80 Hz around it
    loud = np.log(spectra + 1e-4 * spectra.max())
    stands_out = np.array([row - np.convolve(row, np.ones(161) / 161, "same") for row in loud])

    candidates = np.arange(lowest, highest, 0.25)
    score = np.zeros((len(spectra), len(candidates)))
    for overtone in range(1, 7):
        score += np.array([np.interp(candidates * overtone, steps, row) for row in stands_out]) / np.sqrt(overtone)
    path = smooth_path(score)
    return np.arange(len(path)) * hop / rate + window / 2 / rate, candidates[path], np.sqrt((spectra**2).mean(1))


def smooth_path(score, most_steps=12, cost=0.02):
    """The path through a table (time x candidate) with the highest sum, where each step sideways costs something."""
    count = score.shape[1]
    total, moves = score[0].copy(), []
    for row in score[1:]:
        best, move = np.full(count, -1e9), np.zeros(count, int)
        for step in range(-most_steps, most_steps + 1):
            shifted = np.full(count, -1e9)
            shifted[max(0, step) : count + min(0, step)] = total[max(0, -step) : count - max(0, step)]
            shifted -= cost * abs(step)
            better = shifted > best
            best[better], move[better] = shifted[better], step
        total = best + row
        moves.append(move)
    path = [int(total.argmax())]
    for move in reversed(moves):
        path.append(path[-1] - move[path[-1]])
    return np.array(path[::-1])


def is_steady(pitch, loudness):
    """Which windows are loud and within 5 Hz of the most common pitch."""
    loud = loudness > 0.35 * np.percentile(loudness, 90)
    count, edges = np.histogram(pitch[loud], np.arange(184, 332, 2))
    return loud & (np.abs(pitch - edges[count.argmax()] - 1) < 5)


def steady_by_harmonic_sum(sound, rate):
    """Middle pitch of all steady windows."""
    _, pitch, loudness = harmonic_sum(sound, rate)
    return np.median(pitch[is_steady(pitch, loudness)])


# ---------------------------------------------------------------- 3. one long spectrum


def one_spectrum(sound, rate, start=6, end=12, lowest=236, highest=272):
    """The loudest pitch in one spectrum of a long piece of sound."""
    part = sound[start * rate : end * rate]
    if len(part) < rate:  # less than one second of sound
        return np.nan
    size = 1 << int(np.ceil(np.log2(rate / 0.031)))  # steps of 0.03 Hz or less
    pitch = np.fft.rfftfreq(size, 1 / rate)
    wanted = (pitch > lowest) & (pitch < highest)
    return pitch[wanted][np.abs(np.fft.rfft(part * np.hanning(len(part)), size))[wanted].argmax()]


def main():
    if len(sys.argv) < 2:
        sys.exit("Give one or more sound files: uv run benchmarks/pitch_trackers/trackers.py recording.wav")
    print(f"{'':24}strongest line   harmonic sum   one spectrum")
    for path in sys.argv[1:]:
        fine, coarse = read_sound(path, 48000), read_sound(path, 8000)
        values = steady_by_strongest_line(fine, 48000), steady_by_harmonic_sum(coarse, 8000), one_spectrum(coarse, 8000)
        print(f"{pathlib.Path(path).name[:24]:24}" + "".join(f"{value:11.2f} Hz " for value in values))


if __name__ == "__main__":
    main()
