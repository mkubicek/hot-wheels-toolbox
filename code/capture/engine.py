"""Checks each photo as it arrives: is it sharp, where was it taken from, and which wanted view does it fulfil?

Part of the capture app (see README.md), used by server.py and tools/make_map.py. Not started by itself.

One PhotoSet looks after the photos of one item, for example track A. It writes

    <photos>/wide_0001.jpg ...       the photos, unchanged, as they came from the phone
    <photos>/not-used/ ...           blurry or removed ones. Nothing is ever deleted.
    <work>/shots.json                what is known about each photo
"""

import base64
import io
import json
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from guide import find_features, focal_length
from PIL import ExifTags, Image, ImageOps

pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = 120_000_000  # more than twice as many are refused
cv2.setNumThreads(4)

FORMATS = {"JPEG": "jpg", "HEIF": "heic", "PNG": "png"}
WORKING_SIDE = 1600  # longer side of the copy that is compared with the map
SMALLEST_SIDE = 640  # longer side; the sharpness test needs some size
SHARP_ENOUGH = 0.084  # sharp photos scored 0.088 to 0.18; a shake of 10 pixels brought them down to 0.07 to 0.083


class NotSaved(Exception):
    """The computer could not write a file: disk full, or no right to write there."""


@dataclass
class Picture:
    kind: str  # JPEG, HEIF or PNG
    size: tuple  # width and height of the file, before it is turned upright
    orientation: int  # how the file wants to be turned: 1 not at all, 6 a quarter to the right, 3 half, 8 to the left
    focal_35mm: float | None
    half: np.ndarray  # upright, grey, half size
    small: np.ndarray  # upright, grey, longer side WORKING_SIDE


def shrink(gray, factor):
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def decode(data):
    image = Image.open(io.BytesIO(data), formats=list(FORMATS))
    kind = "JPEG" if image.format == "MPO" else image.format  # MPO = JPEG with a second picture in it, ignored here
    size = image.size
    if max(size) < SMALLEST_SIDE:
        raise ValueError("the photo is too small")
    details = image.getexif()
    focal_35mm = details.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.FocalLengthIn35mmFilm)
    # HEIF pictures are turned upright while they are read; the reader keeps the old value here
    orientation = image.info.get("original_orientation") or details.get(ExifTags.Base.Orientation, 1)
    if kind == "JPEG":
        image.draft("RGB", (size[0] // 2, size[1] // 2))  # unpack at half size right away, much faster
    gray = np.array(ImageOps.exif_transpose(image).convert("L"))

    factor = max(size) / 2 / max(gray.shape)
    half = shrink(gray, factor) if factor < 0.98 else gray
    factor = WORKING_SIDE / max(half.shape)
    small = shrink(half, factor) if factor < 1 else half
    return Picture(kind, size, orientation, float(focal_35mm) if focal_35mm else None, half, small)


def sharpness(gray):
    """How steep the edges in the middle of the picture are, in the most smeared direction.

    For each tile of 72 x 72 pixels the step in brightness over 1 pixel is compared with the step over 4 pixels.
    About 0.25 is crisp, 0.06 is smeared.
    """
    tile = 72
    height, width = gray.shape
    centre = gray[height // 7 : -(height // 7), width // 7 : -(width // 7)].astype(np.float32)
    height, width = centre.shape
    rows, columns = (height - 8) // tile, (width - 8) // tile
    if rows < 1 or columns < 1:
        return 0.0  # far too narrow for a photo: goes to not-used

    def steps(down, right, pixels):
        """Mean squared step in brightness per tile, over so many pixels in this direction."""
        y, x = down * pixels, right * pixels
        here = centre[: height - y, max(0, -x) : width - max(0, x)]
        there = centre[y:, max(0, x) : width - max(0, -x)]
        squared = (there - here) ** 2
        return cv2.resize(squared[: rows * tile, : columns * tile], (columns, rows), interpolation=cv2.INTER_AREA)

    scores = []
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        near, far = steps(down, right, 1), steps(down, right, 4)
        noise = np.percentile(near, 10)  # taken from the plainest tiles
        near = np.maximum(near - noise, 0)
        far = np.maximum(far - noise, 1e-3)
        with_edges = far >= max(np.percentile(far, 80), 25)
        if with_edges.sum() >= 6:
            scores.append(np.percentile(near[with_edges] / far[with_edges], 75))
    return float(min(scores)) if scores else 0.0


class PhotoSet:
    def __init__(self, name, photos, work, guide):
        self.name = name
        self.photos = Path(photos)
        self.work = Path(work)
        self.guide = guide
        self.lock = threading.RLock()  # for the list of photos
        self.busy = threading.Lock()  # one photo is checked at a time
        self.work.mkdir(parents=True, exist_ok=True)

        file = self.work / "shots.json"
        stored = json.loads(file.read_text()) if file.exists() else {}
        self.shots = stored.get("shots", [])
        self.skipped = set(stored.get("skipped", []))  # views nobody can get to
        self.shown = {}  # photo id -> parts it shows
        for shot in self.shots:
            self._place(shot)
        self._refresh()

    # ---------- a photo arrives ----------

    def add(self, data, stage, spot, source, near=None, light=False):
        """Saves and checks one photo and returns the new state of the set.

        stage = wide or close, spot = the view it was taken for, source = which way the page took it,
        near = rough camera position, light = a copy, compressed more; the original follows later (see original()).
        """
        with self.busy:
            start = time.time()
            picture = decode(data)
            with self.lock:
                number = self._next_number()
                name = f"close{spot}" if stage == "close" else "wide"
                file = f"{name}_{number}.{FORMATS[picture.kind]}"
                arriving = (self.photos / file).with_suffix(".part")  # a half-written photo never gets its real name
                try:
                    self.photos.mkdir(parents=True, exist_ok=True)
                    arriving.write_bytes(data)
                    arriving.replace(self.photos / file)
                except OSError as error:
                    arriving.unlink(missing_ok=True)
                    raise NotSaved(error) from error

            height, width = picture.small.shape
            sharp = sharpness(picture.half)
            positions, descriptions = find_features(picture.small, 3000)
            focal = focal_length(width, height, picture.focal_35mm)
            found = self.guide.find(positions, descriptions, (width, height), focal, near, tolerance=8.0)
            shot = {
                "id": number,
                "file": file,
                "stage": stage,
                "spot": spot,
                "source": source,
                "size": list(picture.size),
                "upright_size": [width, height],  # of the working copy
                "sharp": round(sharp, 3),
                "use": sharp >= SHARP_ENOUGH,
                "why": "" if sharp >= SHARP_ENOUGH else "blurry",
                "pose": np.round(found["pose"], 6).tolist() if found else None,
                "agree": found["agree"] if found else 0,
            }
            if light:
                shot["light"] = True
            try:
                if not shot["use"]:
                    self._park(shot)
                with self.lock:
                    before = set(self.done)
                    self._place(shot)
                    self.shots.append(shot)
                    self._refresh()
                    self._save()
                    state = self.state()
            except OSError as error:
                raise NotSaved(error) from error
            state["shot"] = {
                "id": number,
                "use": shot["use"],
                "why": shot["why"],
                "placed": bool(found),
                "sharp": shot["sharp"],
                "agree": shot["agree"],
                "new": sorted(self.done - before),
            }
            state["seconds"] = round(time.time() - start, 2)
            state["good"] = bool(shot["use"] and found)
            if not shot["use"]:
                state["verdict"] = "Blurry. Hold still and take it again."
            elif not found:
                state["verdict"] = "Saved, but I can't tell where it was taken from."
            else:
                state["verdict"] = "Got it."
            return state

    def original(self, number, data):
        """Swaps a light copy for the full-size photo, after checking that it is complete and the same picture."""
        with self.busy:
            shot = self._shot(number)
            new = decode(data)
            with self.lock:
                old = decode(self._file(shot).read_bytes())
            same = new.small.shape == old.small.shape and np.abs(new.small.astype(int) - old.small).mean() <= 6
            if new.kind != "JPEG" or not same:
                return "not the same picture"
            if not shot.get("light"):
                return "already here"
            arriving = (self.photos / shot["file"]).with_suffix(".part")
            arriving.write_bytes(data)
            with self.lock:
                arriving.replace(self._file(shot))  # "Remove last" may have moved it in the meantime
                shot["light"] = False
                self._save()
            return "swapped"

    # ---------- buttons on the page ----------

    def use(self, number, on):
        """Takes a photo out of the set, or back into it."""
        with self.lock:
            shot = self._shot(number)
            if shot["use"] != on:
                shot["use"] = on
                shot["why"] = "" if on else "removed"
                self._park(shot, back=on)
                self._place(shot)
                self._refresh()
                self._save()
            return self.state()

    def skip(self, view, on):
        """Marks a view as impossible to reach, or takes the mark away."""
        with self.lock:
            if on:
                self.skipped.add(view)
            else:
                self.skipped.discard(view)
            self._save()
            self._refresh()
            return self.state()

    def state(self, version=None):
        """All the page needs to know. The coverage is left out if the page already has this version."""
        with self.lock:
            used = [shot for shot in self.shots if shot["use"]]
            state = {
                "item": self.name,
                "photos": len(used),
                "unused": len(self.shots) - len(used),
                "done": sorted(self.done),
                "skipped": sorted(self.skipped),
                "last": used[-1]["id"] if used else None,
                "version": self.version,
                "painted": round(float((self.cover[~self.guide.hidden] >= 250).mean()) * 100),
            }
            if version != self.version:
                state["cover"] = base64.b64encode(self.cover.tobytes()).decode()
            return state

    # ---------- inside ----------

    def _shot(self, number):
        for shot in self.shots:
            if shot["id"] == number:
                return shot
        raise ValueError("there is no photo with this number")

    def _file(self, shot):
        """Where the photo is at this moment."""
        return self.photos / ("" if shot["use"] else "not-used") / shot["file"]

    def _next_number(self):
        """One more than the highest number in the list or in the folder, so that no photo is ever overwritten."""
        numbers = [int(shot["id"]) for shot in self.shots]
        for file in self.photos.rglob("*_*"):
            found = re.search(r"_(\d+)\.\w+$", file.name)
            if found:
                numbers.append(int(found[1]))
        return f"{max(numbers, default=0) + 1:04d}"

    def _place(self, shot):
        """Works out what a photo shows and which wanted views it fulfils."""
        if shot["pose"] and shot["use"]:
            pose = np.array(shot["pose"])
            self.shown[shot["id"]] = self.guide.shows(pose, shot["upright_size"])
            shot["views"] = [i for i, view in enumerate(self.guide.views) if self.guide.fulfils(view, pose)]
        else:
            self.shown.pop(shot["id"], None)
            shot["views"] = []

    def _refresh(self):
        self.done = {view for shot in self.shots for view in shot["views"]}
        self.cover = self.guide.cover(self.shown.values())
        self.version = f"{time.time():.3f}"

    def _save(self):
        draft = self.work / "shots.tmp"
        draft.write_text(json.dumps({"shots": self.shots, "skipped": sorted(self.skipped)}))
        draft.replace(self.work / "shots.json")

    def _park(self, shot, back=False):
        """Moves a photo that is not wanted into the folder not-used, or back."""
        wanted, parked = self.photos / shot["file"], self.photos / "not-used" / shot["file"]
        source, target = (parked, wanted) if back else (wanted, parked)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.exists() and not target.exists():
            shutil.move(source, target)
