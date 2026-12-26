# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "opencv-python-headless>=5.1,<5.2",
#     "pillow==13.0.0",
#     "pillow-heif==1.9.0",
#     "pycolmap==4.2.1",
#     "segno==1.6.6",
#     "scipy==1.18.1",
#     "trimesh==5.2.6",
#     "embreex==4.4.0.post1",
#     "playwright==1.66.1",
# ]
# ///
"""Tests the whole app without a phone: a pretend person with a pretend phone does what the page says.

It starts the server and opens the page in a browser without a window. The camera of this browser shows pictures from
pretend_photos.py, and its motion sensors give fitting angles. The pretend person knows nothing about the wanted views.
It only reads the instruction on the page ("A step to your right"), makes that step and looks again. So the test shows
that position, instructions, automatic shutter, sending and checking work together.

input:   a guide whose map was made from the photos of pretend_photos.py, see "Try it without a phone" in README.md
output:  what the page said, how many views are done, how exact the positions are; screenshots in <out>
run:     uv run test/pretend_phone.py --guide <guide> --out <folder> [--views 10]
needs:   Chromium. Get it once with: uv run --with playwright==1.66.1 playwright install chromium
time:    about 5 s for each view
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from pretend_photos import MIDDLE, TABLE, PretendCamera, save_photo
from running_server import running_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import camera_position, look_at  # noqa: E402

LIVE = (756, 1008)  # width and height of the pretend video
PHOTO = (1512, 2016)

# Runs in the page before anything else and takes the place of the camera and the motion sensors.
FAKE_CAMERA = """(() => {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [%d, %d];
  const context = canvas.getContext("2d");
  let angles = null;
  window.pretend = {
    async show(newAngles) {
      const picture = await (await fetch("/pretend/live")).blob();
      context.drawImage(await createImageBitmap(picture), 0, 0);
      angles = newAngles;
    },
  };
  const noise = (strength) => strength * (Math.random() - 0.5);
  setInterval(() => {
    context.fillStyle = `rgba(0, 0, 0, ${Math.random() * 0.004})`; // the video goes on only if something changes
    context.fillRect(0, 0, 1, 1);
    if (!angles) return;
    const [alpha, beta, gamma] = angles.map((angle) => angle + noise(0.3));
    dispatchEvent(new DeviceOrientationEvent("deviceorientation", { alpha, beta, gamma }));
    const rotationRate = { alpha: noise(2), beta: noise(2), gamma: noise(2) };
    const acceleration = { x: noise(0.2), y: noise(0.2), z: noise(0.2) };
    dispatchEvent(new DeviceMotionEvent("devicemotion", { rotationRate, acceleration, interval: 33 }));
  }, 33);
  navigator.mediaDevices.getUserMedia = async () => canvas.captureStream(30);
  navigator.mediaDevices.enumerateDevices = async () => [];
  window.ImageCapture = class {
    getPhotoCapabilities = async () => ({ imageWidth: { max: %d }, imageHeight: { max: %d } });
    takePhoto = async () => (await fetch("/pretend/photo")).blob();
  };
})()""" % (*LIVE, *PHOTO)


def sensor_angles(pose, north=37):
    """The three angles a phone held upright reports when it takes this picture. Its north is off by some amount."""
    a = np.radians(north)
    earth = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ pose[:, :3].T
    phone = np.array([earth[0], -earth[2], earth[1]]) * [1, -1, -1]  # x east, y north, z up; phone: x right, y up
    alpha = np.arctan2(-phone[0, 1], phone[1, 1])
    beta = np.arcsin(np.clip(phone[2, 1], -1, 1))
    gamma = np.arctan2(-phone[2, 0], phone[2, 2])
    return [float(np.degrees(angle)) for angle in (alpha, beta, gamma)]


def turned(vector, axis, degrees):
    """The vector after a turn round this axis."""
    axis, angle = axis / np.linalg.norm(axis), np.radians(degrees)
    return (
        vector * np.cos(angle) + np.cross(axis, vector) * np.sin(angle) + axis * (axis @ vector) * (1 - np.cos(angle))
    )


class PretendPerson:
    """Stands at `eye`, points the phone at `aim`, and follows the instructions of the page word by word."""

    def __init__(self):
        self.eye = MIDDLE + np.array([500.0, 350.0, 800.0])
        self.aim = MIDDLE.copy()

    def pose(self):
        return look_at(self.eye, self.aim)

    def follow(self, words):
        side = 1 if "right" in words else -1
        out = self.eye - self.aim
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(-out, up)
        if words.startswith("Point the phone at the"):  # the page is lost: step back and look at the whole object
            self.eye, self.aim = self.eye + 0.3 * out, self.aim + 0.5 * (MIDDLE - self.aim)
        elif words.startswith("Point"):
            angle = 5 if "a bit" in words else 14
            if "right" in words or "left" in words:
                self.aim = self.eye - turned(out, up, -side * angle)
            else:
                self.aim = self.eye - turned(out, right, angle if "up" in words or "higher" in words else -angle)
        elif "to your" in words:
            angle = 35 if "other side" in words else 24 if "Walk" in words else 13 if "step" in words else 6
            self.eye = self.aim + turned(out, up, side * angle)
        elif words.startswith(("Raise", "Lower")):
            angle = (14 if "a lot" in words else 6) * (1 if "Raise" in words else -1)
            self.eye = self.aim + turned(out, right, -angle)
        elif words.startswith("Move"):
            self.eye = self.aim + out * (0.87 if "closer" in words else 1.12)
        self.eye[1] = max(self.eye[1], TABLE + 70)


def jpeg(camera, pose, size, sideways=False):
    file = io.BytesIO()
    save_photo(file, camera.picture(pose, *size), sideways)
    return file.getvalue()


def play(page, person, sensors, views, seconds, out):
    """The person follows the page until enough views are done. Returns how often each instruction came."""

    def look():
        page.evaluate("angles => pretend.show(angles)", sensor_angles(person.pose()) if sensors else None)

    said, last, start, changes = {}, "", time.time(), 0
    look()
    page.click("#start")
    page.wait_for_selector("#shoot:not([disabled])", timeout=30000)
    while time.time() - start < seconds:
        page.wait_for_timeout(300)
        words = page.inner_text("#headline")
        done, wanted = (int(number) for number in page.inner_text("#count").split(" · ")[0].split(" of "))
        if words != last:
            print(f"{time.time() - start:6.1f} s  {done:3d} of {wanted}  {words}", flush=True)
            said[words] = said.get(words, 0) + 1
            last = words
            if changes % 5 == 0 and changes < 30:
                page.screenshot(path=out / f"step_{changes:02d}.png")
            changes += 1
        if done >= views:
            break
        person.follow(words)
        look()
    page.wait_for_timeout(1500)
    page.screenshot(path=out / "end.png")
    return said


def read_shots(out):
    """What the app has written down about each photo."""
    file = out / "work" / "A" / "shots.json"
    return json.loads(file.read_text())["shots"] if file.exists() else []


def wait_for_full_size(page, out, seconds=90):
    """While the camera runs, only light copies are sent. The full-size photos must follow, even after a reload."""
    page.reload()
    light = 0
    for _ in range(seconds):
        light = sum(shot.get("light", False) for shot in read_shots(out))
        if not light:
            break
        page.wait_for_timeout(1000)
    page.screenshot(path=out / "after_reload.png")
    return light


def error_of_positions(shots, truth):
    """Compares the positions the app has found with the true ones, after laying one set on the other.

    Returns the size of the guide (1 = as large as the pretend track) and the distances that are left, in mm.
    """
    placed = [(shot, true) for shot, true in zip(shots, truth, strict=False) if shot["pose"]]
    found = np.array([camera_position(np.array(shot["pose"])) for shot, _ in placed])
    real = np.array([camera_position(true) for _, true in placed])
    a, b = found - found.mean(0), real - real.mean(0)
    u, stretch, v = np.linalg.svd(b.T @ a)
    mirror = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    size = (stretch * mirror).sum() / (a**2).sum()
    return 1 / size, np.linalg.norm(size * a @ (u @ np.diag(mirror) @ v).T - b, axis=1)


def main():
    options = argparse.ArgumentParser(description="Test the capture app with a pretend phone.")
    options.add_argument("--guide", type=Path, required=True)
    options.add_argument("--out", type=Path, required=True, help="a new folder for photos and screenshots")
    options.add_argument("--views", type=int, default=10, help="stop after so many finished views")
    options.add_argument("--seconds", type=float, default=300, help="stop after this time at the latest")
    options.add_argument("--no-sensors", action="store_true", help="a phone without motion sensors")
    options.add_argument("--browser", help="path of a Chromium or Chrome program, if playwright has none of its own")
    args = options.parse_args()

    if args.out.exists():
        sys.exit(f"{args.out} exists already. Please name a new folder.")
    args.out.mkdir(parents=True)
    goal = min(args.views, len(json.loads((args.guide / "plan.json").read_text())["views"]))
    camera, person = PretendCamera(), PretendPerson()
    truth, errors = [], []

    def answer(route):
        """The browser asks for /pretend/live or /pretend/photo and gets what the person sees right now."""
        if route.request.url.endswith("live"):
            picture = jpeg(camera, person.pose(), LIVE)
        else:
            truth.append(person.pose())
            picture = jpeg(camera, person.pose(), PHOTO, sideways=len(truth) % 2 == 0)
        route.fulfill(body=picture, content_type="image/jpeg")

    with running_server(args.guide, args.out) as (port, key), sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.browser)
        window = browser.new_context(
            ignore_https_errors=True, viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True
        )
        page = window.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda entry: errors.append(entry.text) if entry.type == "error" else None)
        page.add_init_script(FAKE_CAMERA)
        page.route("**/pretend/*", answer)
        page.goto(f"https://127.0.0.1:{port}/{key}/")
        page.wait_for_selector("#start:not([disabled])", timeout=60000)
        said = play(page, person, not args.no_sensors, goal, args.seconds, args.out)
        sent_light = sum("light" in shot for shot in read_shots(args.out))
        still_light = wait_for_full_size(page, args.out)
        browser.close()

    shots = read_shots(args.out)
    done = {view for shot in shots for view in shot["views"]}
    print(f"\n{len(shots)} photos, {len(done)} views done, {len(said)} different instructions")
    if len(shots) > 3:
        size, error = error_of_positions(shots, truth)
        print(f"positions of the photos: median error {np.median(error):.1f} mm, largest {error.max():.1f} mm")
        print(f"size of the object in the guide: {size:.3f} of the true one")
    print(f"{sent_light} photos came as a light copy first, {still_light} of them still wait for the full size")
    print("errors on the page:", errors or "none")
    print(f"photos, screenshots and server.log are in {args.out}")
    sys.exit(len(done) < goal or still_light > 0 or bool(errors))


if __name__ == "__main__":
    main()
