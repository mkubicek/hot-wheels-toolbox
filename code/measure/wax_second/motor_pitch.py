# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT 1.7, "the motor was not faster after the wax": pitch of the motor in the 32 runs with the motor on.

    uv run code/measure/wax_second/motor_pitch.py

Input   none. The turning speed of every run is typed in below.
Output  prints the change against the runs before the wax: -0.16 +- 0.04% (one standard error). Takes a second.

The turning speeds come from a long analysis of the sound that is not in this repository: a fit of 44 overtones of the
hum at once, from 1.3 s after the launch to the next launch. Its error is about 0.002 turns per second in most runs.
"""

import numpy as np

# turns per second of the gear wheel; None = motor switched off during the run
TURNS = [
    29.3575, 29.3861, 29.3726, 29.4144, 29.3682, 29.3839, 29.4033, 29.3698, 29.3769, 29.3530, None,
    29.4296, 29.4042, 29.3894, 29.3862, 29.3282, 29.3433, 29.3239, 29.3749, 29.3370, 29.3571, 29.3678,
    29.3095, 29.3446, 29.3182, 29.3170, 29.3152, 29.3035, 29.3039, 29.2686, 29.2621, 29.2656, 29.2483,
    None,
]  # fmt: skip
PITCH = np.array([np.nan if v is None else v for v in TURNS]) * 98 / 11  # the hum we hear, in Hz
before = PITCH[:10]
print("before the wax: %.2f Hz, %d runs" % (before.mean(), len(before)))
for name, first, last in (("all runs after the wax", 11, 33), ("runs 1 to 4", 11, 15), ("last ten", 23, 33)):
    after = PITCH[first:last]
    after = after[np.isfinite(after)]
    error = np.hypot(after.std(ddof=1) / len(after) ** 0.5, before.std(ddof=1) / len(before) ** 0.5)
    change = 100 * (after.mean() / before.mean() - 1)
    print(
        "%-24s %.2f Hz, %d runs: %+.2f +- %.2f%%"
        % (name, after.mean(), len(after), change, 100 * error / before.mean())
    )
