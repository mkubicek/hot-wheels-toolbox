# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Builds the page of the ghost replay: one HTML file with everything inside, which later needs no internet.

Input   page/              frame (index.html), program (app.js), camera path, version of three.js (package.json),
                           licence text for the room light
        motion.json        the typical run of car C2 on both tracks
        the packed 3D model, taken from the finished page replay/ghost-replay.html,
        or with --model from a file made by pack_model.py
Output  out/replay/ghost-replay.html below the repository folder
Run     uv run code/replay/build_page.py
        uv run code/replay/build_page.py --model out/replay/model.bin
Needs   bun (https://bun.sh), tested with 1.3.12. The first run downloads three.js, the next ones work without internet.
Time    about 5 seconds
"""

import argparse
import base64
import gzip
import json
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent
FINISHED_PAGE = REPOSITORY / "replay" / "ghost-replay.html"
OUT = REPOSITORY / "out" / "replay"

NOTICE = """/*
This program contains three.js {version}, https://threejs.org

{licence}

The room that lights the scene (RoomEnvironment in three.js) is based on EnvironmentScene of the project model-viewer,
Copyright 2021 Google LLC, under the Apache License 2.0. three.js turned it into JavaScript and changed it.

{apache}
*/"""


def bundle(work):
    """Joins app.js, the camera path and three.js to one short program. Returns it with the licences of others."""
    if not shutil.which("bun"):
        sys.exit("This script needs the program bun, see https://bun.sh")
    work.mkdir(parents=True, exist_ok=True)
    (work / ".gitignore").write_text("*\n")  # three.js is copied into this folder, git shall not see it
    for name in ("app.js", "camera_path.json", "package.json"):
        shutil.copy(HERE / "page" / name, work / name)
    wanted = json.loads((work / "package.json").read_text())["dependencies"]["three"]
    package = work / "node_modules" / "three" / "package.json"
    if not package.exists() or json.loads(package.read_text())["version"] != wanted:
        subprocess.run(["bun", "install"], cwd=work, check=True)
    subprocess.run(["bun", "build", "app.js", "--minify", "--outfile=app.min.js"], cwd=work, check=True)
    program = (work / "app.min.js").read_text(encoding="utf-8").strip()
    licence = (package.parent / "LICENSE").read_text(encoding="utf-8").strip()
    apache = (HERE / "page" / "licence_apache_2.0.txt").read_text(encoding="utf-8").strip()
    notice = NOTICE.format(version=wanted, licence=licence, apache=apache)
    # the text "</script" would end the script element of the page too early
    return notice, program.replace("</script", "<\\/script")


def packed_model(path):
    """The 3D model as text: from a file made by pack_model.py, or as it stands in the finished page."""
    if path:
        # mtime=0: no time stamp, so the same model always gives the same text
        return base64.b64encode(gzip.compress(path.read_bytes(), 9, mtime=0)).decode()
    page = FINISHED_PAGE.read_text(encoding="utf-8")
    return re.search(r'<script type="text/plain" id="track">\s*([\w+/=]+)\s*</script>', page).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=pathlib.Path, help="packed 3D model, made by pack_model.py")
    parser.add_argument("--out", type=pathlib.Path, default=OUT / "ghost-replay.html", help="the page to write")
    options = parser.parse_args()
    if options.model and not options.model.exists():
        sys.exit(f"There is no file {options.model}. pack_model.py makes it.")

    notice, program = bundle(OUT / "bundle")
    contents = {
        "/*MOTION*/": (HERE / "motion.json").read_text(encoding="utf-8"),
        "/*MODEL*/": packed_model(options.model),
        "/*LICENCE*/": notice,
        "/*PROGRAM*/": program,
    }
    frame = (HERE / "page" / "index.html").read_text(encoding="utf-8")
    page = re.sub(r"/\*[A-Z]+\*/", lambda place: contents[place.group()], frame)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(page, encoding="utf-8", newline="\n")
    print(f"{options.out}: {len(page.encode()) / 1e6:.1f} MB")
    if page == FINISHED_PAGE.read_text(encoding="utf-8"):
        print("The same as replay/ghost-replay.html, byte for byte")
    else:
        print("Not the same as replay/ghost-replay.html")


if __name__ == "__main__":
    main()
