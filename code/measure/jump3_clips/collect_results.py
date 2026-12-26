# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Collects the results of the jump tracking in one file, with limits and errors.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/collect_results.py

Input   work/jump3_clips/medians.json (medians.py), launches.json (launch_results.py)
Output  work/jump3_clips/result.json
Time    about 1 second

Many numbers were typed in from the output of the other scripts: the limits from speed_limits.py, limits_per_group.py
and same_limit.py, the landing from landing.py, far_rear_wheel.py and sudden_loss.py. They do not change by
themselves.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


J = "jump3_clips/"
GROUPS = json.load(open(J + "medians.json"))["groups"]
numbers_of = lambda k: {a: [b["median"], b["p16"], b["p84"], b["n"]] for a, b in GROUPS[k]["scalars"].items()}
RESULT = dict(
    about="jump 3 measured from the clips. Speeds in m/s (0.12 x mm/frame), times in frames of 1/120 s after the "
    "nose passed d=0, d in mm along the take-off direction, angles in degrees (pitch nose-down +, roll far "
    "side down +, yaw nose to the far wall +). [median, 16 %, 84 %, n]",
    files=dict(launches="launches.json", medians="medians.json"),
    lip_of_lower_road_d=dict(A=57.5, B=57.3),
    groups={
        k: numbers_of(k)
        for k in (
            "A-C2 stalled",
            "B-C2",
            "B-C1 stalled",
            "B-C1 through",
            "A-C1",
            "A-C2 missed",
            "B-C1 missed",
            "M dive",
            "M bounce",
            "M slides_back",
        )
    },
    limits_take_off_speed=dict(
        gets_through=dict(
            all=dict(v=0.870, stat=0.005, width=0.010, wrong="5 of 87"),
            B_C1=dict(v=0.876, stat=0.003, highest_stall=0.866, lowest_through=0.885, wrong="0 of 22"),
            B_C2=dict(
                v_below=0.842, at="1 sigma", v_below_2sigma=0.854, lowest_through=0.855, note="all 24 get through"
            ),
            A_C2=dict(v_above=0.894, at="1 sigma", v_above_2sigma=0.881, highest_stall=0.883, note="none gets through"),
            A_C1=dict(note="none faster than 0.80, no information"),
            B_both_cars=dict(v=0.859, stat=0.005, wrong="3 of 46"),
        ),
        stays_on_the_road=dict(
            all=dict(v=0.800, stat=0.004, width=0.006, wrong="1 of 87"),
            A_C2=dict(v=0.803, stat=0.012),
            B_C1=dict(v=0.796, stat=0.004, highest_missed=0.790, lowest_landed=0.804),
            A_C1=dict(note="all 20 missed, fastest 0.798"),
        ),
        A_against_B=dict(
            same_car_overlap="measured 0.855 to 0.883 m/s: A 5 of 5 stall, B 6 of 6 get through",
            one_limit_rejected_2dlogL=dict(scale_exact=24.8, scale_1pct=15.6, scale_2pct=6.6),
            A_needs_more_by_at_least=dict(one_sigma=0.041, two_sigma=0.014, with_scale_error_pct=2),
            tipping_clock="true/measured speed on A relative to B: 0.98 +-0.03 (car C2), 0.88 to 0.95 with the slow "
            "missed runs (simple model fits those less well); an A scale 2 to 4 % lower would remove "
            "most of the difference",
        ),
        common_scale_error_pct=4,
        relative_scale_error_A_B_pct=2.5,
    ),
    landing=dict(
        roll="level at the first nose contact (0+-2), 23 to 25 degrees far side down 4 to 6 frames later in every "
        "landing on both tracks, so the far rear wheel comes down first",
        far_rear_wheel_at_road_level_minus_lip=dict(
            A_C2_stall=[-8.8, 3.5],
            B_C1_stall=[-7.8, 3.2],
            B_C1_through=[-0.9, 1.8],
            B_C2=[-1.3, 2.7],
            dividing_place=-3,
            wrong="7 of 58",
            per_mm_s="78 mm per m/s",
            systematic=2.5,
        ),
        speed_of_com_then=dict(
            A_C2_stall=[0.71, 0.14], B_C1_stall=[0.83, 0.08], B_C1_through=[0.95, 0.01], B_C2=[0.92, 0.07]
        ),
        speed_ratio_first_4_frames_after_nose_contact=dict(
            A_C2_stall=0.905,
            B_C1_stall=1.015,
            B_C1_through=1.08,
            B_C2=1.055,
            scatter=0.05,
            systematic=0.04,
            note="values above 1 are not physical and show the size of the error; the difference of A to B (-0.10) is"
            " about 2 sigma",
        ),
        big_speed_loss=dict(
            rear_axle_d=dict(A_C2_stall=[55.8, 2.1], B_C1_stall=[58.3, 4.3], B_C1_through=[72, 5], B_C2=[74.5, 6.7]),
            speed_before_after=dict(
                A_C2_stall=[0.79, 0.21], B_C1_stall=[0.86, 0.29], B_C1_through=[0.93, 0.67], B_C2=[0.95, 0.72]
            ),
            frames_after_contact=6.1,
        ),
    ),
    rest_of_stopped_cars_minus_lip={
        r["id"]: dict(
            nose=r["rest"]["nose_minus_lip"],
            tail=r["rest"]["tail_minus_lip"],
            far_rear_wheel=r["rest"]["far_rear_wheel_minus_lip"],
            roll=r["rest"]["roll_deg"],
            how=r["how"],
            seen=r["rest"]["rear_seen_past_the_wall_end"],
        )
        for r in json.load(open(J + "launches.json"))["launches"]
        if r.get("rest")
    },
    green_edge=dict(
        tail="rear axle is already 30 to 40 mm past the green edge when the tail comes down: it does not catch",
        underside_gap_mm=dict(A_C2=1.3, B_C2=0.5, B_C1=0.3, A_C1=0.4),
        note="smallest gap of base plate or rails to the edge, +-1 mm",
    ),
    tipping=dict(
        model="free tipping about the rear axle while it is still on the ramp, a/(k2+a2)=0.0241 per mm fitted, "
        "0.0230 from the shape of the car (car/); plateau pitch rate 8 to 16 % below this simple model"
    ),
    brief_times="the nose times in takeoff.json are 1.4 to 1.5 frames early on both tracks, the tail times late by "
    "2.9 frames on A but 1.9 on B: part of the clean pass-time split between A and B comes from this",
)
json.dump(RESULT, open(J + "result.json", "w"), indent=1)
