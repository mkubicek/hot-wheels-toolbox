"""Finds the private photos, clips and recordings, and the folder for everything that is calculated from them.

Not a script of its own: the scripts in the sub-folders of code/measure import it.

The private files are not in this repository. The environment variable JFD12_PRIVATE names the folder that holds them:

    photos_A/, photos_B/               photos of the two tracks, each folder with shots.json, the list that code/capture
                                       writes (id, file, position, sharpness of every photo); photos_A also with
                                       model.npz from code/capture/tools/mapper.py
    scan_A.glb                         phone scan of the whole track A
    clip1.*, clip2.*, clip3.*, clip4.* the launch clips, see docs/PROTOCOL.md
    wax_clip.*                         the clip of the wax test
    motor_A_D.*, motor_A_E.*,
    motor_B_D.*, motor_B_E.*           sound recordings of the motors (track and cells in the name)
    underside_C1.*, underside_C2.*     a clip of each car turned under the camera, seen from below

Everything the scripts calculate goes to JFD12_PRIVATE/work/, so nothing private can land in this repository.
A path like "clips/takeoff.json" in a script is a place in that folder.
"""

import os
import sys
import traceback
from pathlib import Path

# Names of the clips inside the scripts: track, cells, number. Launch "A-D-1_00" is the first one of clip 1. The
# scripts count launches from 0, data/launches.csv counts from 1 ("1-01").
CLIPS = {"A-D-1": "clip1", "A-E-2": "clip2", "B-D-3": "clip3", "B-E-4": "clip4"}

WORK_FOLDERS = (
    "photos",
    "clips",
    "route",
    "friction",
    "jump3_clips",
    "jump3_clips_second",
    "jump3_photos",
    "jump3_photos_second",
    "car",
    "motor_sound",
    "wax/f3",
    "wax/f4",
    "wax_second/timer/trk",
    "wax_second/timer/kym",
    "wax_second/timer/still",
    "wax_second/sound",
    "speed_curves/st",
    "speed_curves/pas",
)


def private_folder():
    """The folder of the private files. Stops the script with one sentence if there is none."""
    name = os.environ.get("JFD12_PRIVATE")
    if not name or not Path(name).is_dir():
        sys.exit(
            "This script needs the private photos and clips, which are not in this repository: "
            "set JFD12_PRIVATE to the folder that holds them (see code/measure/README.md)."
        )
    return Path(name).resolve()


def private_file(stem):
    """The path of the private file with this name, whatever its ending is."""
    found = sorted(p for p in private_folder().glob(stem + ".*") if p.is_file())
    if not found:
        sys.exit(f"This script needs the private file {stem}.* in the folder JFD12_PRIVATE, and it is not there.")
    return str(found[0])


def clip_file(clip):
    """The path of a launch clip from its name inside the scripts, "A-D-1" for example."""
    return private_file(CLIPS[clip])


def photo_folder(track):
    """The folder with the photos of track A or B, with a slash at the end."""
    folder = private_folder() / f"photos_{track}"
    if not folder.is_dir():
        sys.exit(
            f"This script needs the private folder photos_{track} in the folder JFD12_PRIVATE, and it is not there."
        )
    return f"{folder}/"


def explain_error(kind, error, trace):
    """One sentence in place of a long error message if an earlier step or an argument is missing."""
    if issubclass(kind, FileNotFoundError) and error.filename:
        if error.filename in ("ffmpeg", "jpegtran"):
            sys.exit(f"This script needs the program {error.filename}, and it is not installed.")
        sys.exit(f"Missing: {error.filename}. An earlier step makes it, see the order of running in README.md.")
    if kind in (IndexError, ValueError) and "sys.argv" in (traceback.extract_tb(trace)[-1].line or ""):
        sys.exit("This script needs arguments after its name. The first lines of the file show an example.")
    sys.__excepthook__(kind, error, trace)


def go_to_work_folder():
    """Makes JFD12_PRIVATE/work the current folder. All other paths in the scripts start there."""
    private = private_folder()
    os.environ["JFD12_PRIVATE"] = str(private)  # the full path, because the current folder changes now
    work = private / "work"
    for name in WORK_FOLDERS:
        (work / name).mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    sys.excepthook = explain_error
