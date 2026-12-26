# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Collects the results of this second analysis with their errors.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/collect_results.py

Input   none: all numbers were typed in from the output of the other scripts and rounded. JFD12_PRIVATE may be an empty
        folder, it only gets the output.
Output  work/jump3_clips_second/result.json
Time    about 1 second

speed_use are the speeds in docs/RESULTS.md, chapter 1.3, "second analysis of the jump". They are the medians of
jump3_clips/ (0.723, 0.837, 0.847 and 0.917 m/s) times 1.025. This factor is what this second analysis found for the
scale of the speeds (speed_scale). Its own medians are 0.744 (A, C1), 0.878 (A, C2), 0.863 (B, C1) and 0.946 m/s (B,
C2), see launch_speeds.py. "claimed" means the first analysis in jump3_clips/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


RESULT = dict(
    about="independent check of jump3_clips. Own method: 3D outline of the car model fitted to the picture edges of "
    "all frames of a launch, motion = plain mechanics of rolling off an edge (g, wheelbase, centre of mass, "
    "geometry), 6 numbers per launch; after the landing: place of the tail end above the near blue wall. 87 "
    "launches measured, 20 with stored frames and looked at by eye. Speeds in m/s, d in mm past the front edge "
    "of the lower road, frames of 1/119.97 s",
    speed_scale=dict(
        factor_on_claimed=1.025,
        sd_common=0.02,
        sd_A_against_B=0.02,
        sd_per_launch=0.01,
        evidence=dict(
            camera_plus_mechanics={"A_C2": 1.043, "B_C2": 1.032, "B_C1": 1.036, "A_C1": 1.020},
            mechanics_only_dive_and_landing_limits={"A": 1.005, "B": 1.025},
        ),
    ),
    speed_use={"A_C2": 0.868, "B_C2": 0.940, "B_C1": 0.858, "A_C1": 0.741},
    own_speeds_per_launch="speeds.json: [own, drift -0.04 per mm; own, drift free; claimed]",
    sideways_drift_per_mm=dict(value=-0.042, sd=0.012, note="claimed -0.028; ramp axis -0.048"),
    rear_axle_leaves=dict(
        pitch_deg={"A_C2": [19.7, 1.2], "B_C2": [16.7, 1.0], "B_C1": [19.0, 1.0], "A_C1": [24.6, 1.2]},
        ms_after_front_axle_passed_the_edge={"A_C2": 50, "B_C2": 46, "B_C1": 50, "A_C1": 57},
    ),
    pitch_rate_free_flight_rad_s={"A_C2": [11.5, 0.4], "B_C2": [10.4, 0.4], "B_C1": [11.1, 0.5], "A_C1": [13.0, 0.6]},
    pitch_rate_note="the claimed 10.7/9.15/9.55/11.4 are slopes over a window that starts 2.6 frames before the rear "
    "axle leaves, not the rate in flight",
    contact=dict(
        frames_after_nose_at_edge={"A_C2": 10.05, "B_C2": 9.8, "B_C1": 9.9, "A_C1": 10.6},
        sd=0.3,
        ms_after_front_axle_passed_the_edge={"A_C2": 73, "B_C2": 73, "B_C1": 72.5, "A_C1": 76},
        place_past_front_edge_mm={"A_C2": [7.5, 2], "B_C2": [13.5, 2.5], "B_C1": [6.5, 2.5], "A_C1": [0, 2]},
        pitch_deg={"A_C2": 34.5, "B_C2": 32.8, "B_C1": 33.8, "A_C1": 38},
        falling_speed_m_s=dict(centre_of_mass=0.49, nose=0.78),
        claimed_zero_is_early_by_frames={"A": 0.55, "B": 0.35},
    ),
    landing=dict(
        rear_axle_past_front_edge_47ms_after_contact_mm={
            "A_C2_stalled": [-9, 3],
            "B_C1_stalled": [-5.5, 3],
            "B_C1_through": [4, 3],
            "B_C2_through": [7, 4],
        },
        dividing_place_mm=[-1.5, 1.5],
        wrongly_sorted_of_58=dict(own=3, claimed_series=1),
        A_minus_B_at_equal_speed_mm=dict(own=[-10.3, 0.8], claimed_series=[-6.9, 1.2]),
        forward_speed_first_42ms_after_contact_over_flight_speed={"A": [0.80, 0.07], "B": [0.97, 0.06]},
        A_over_B=[0.80, 0.05],
        speed_63_to_108ms_after_contact={
            "A_C2_stalled": [0.2, 0.1],
            "B_C1_stalled": [0.3, 0.1],
            "B_C1_through": [0.68, 0.1],
            "B_C2_through": [0.77, 0.06],
        },
        roll_far_side_down_deg=[26, 5],
    ),
    limits_true_scale=dict(
        B_C1=[0.90, 0.02],
        B_C2="below 0.88",
        A_C2="above 0.905 (fastest stall), about 0.94+-0.03 from the place of the rear axle",
        stays_on_lower_road=[0.82, 0.02],
        dive_below=[0.74, 0.02],
        one_common_limit="do not use: 9 of 58 wrong with own speeds; needs speeds on A 4 to 6 % too high against B",
    ),
    outcomes_seen=dict(
        stalled=29,
        still_in_view_after_0p5_s=14,
        wheel_seen_in_gap_after_0p25_s=["A-D-1_13", "A-D-1_15", "A-D-1_17", "B-D-3_06", "B-E-4_05"],
        still_hanging_after_0p5_s=["A-D-1_15", "A-D-1_17", "B-D-3_06"],
    ),
    clips="project files are re-encoded slow motion (H.264, 30 fps, 10.5 Mbit/s, 24 of 30 pictures real = 120 fps at "
    "1/5 speed); unmodified originals would be cleaner",
)
json.dump(RESULT, open("jump3_clips_second/result.json", "w"), indent=1)
