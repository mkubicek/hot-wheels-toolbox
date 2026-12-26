# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "opencv-python-headless>=5.1,<5.2",
#     "pillow==13.0.0",
#     "pillow-heif==1.9.0",
#     "pycolmap==4.2.1",
#     "segno==1.6.6",
# ]
# ///
"""Photo capture with live guidance: the phone takes the photos, this computer says at once which views are missing.

input:   a guide folder (made by tools/build_guide.py) and a phone in the same network
output:  <data>/photos/<item>/     the photos, unchanged
         <data>/work/<item>/       what is known about each photo
         <data>/private/           access key, certificate and the address as a QR code. Never share this folder.
run:     uv run server.py        stop with Ctrl-C
time:    starts in a few seconds. In our test on an M3 Max a live picture was answered in 0.1 to 0.2 s, a photo of 3
         megapixels in 0.3 s.

Everything stays on this computer. The app sends nothing to the internet and loads nothing from it.
"""

import argparse
import gzip
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import signal
import ssl
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import segno
from engine import NotSaved, PhotoSet
from geometry import PHOTO_SIDE, focal_length
from guide import Guide

HERE = Path(__file__).resolve().parent
MB = 2**20

# The only files that can be fetched, each under a fixed name. No path from a request ever reaches the disk.
PAGE_FILES = {"": ("index.html", "text/html; charset=utf-8"), "style.css": ("style.css", "text/css; charset=utf-8")}
for script in ("app.js", "advice.js", "position.js", "scene.js", "storage.js", "vectors.js"):
    PAGE_FILES[script] = (script, "text/javascript; charset=utf-8")

# What the page may send, and how large it may be.
BODY_LIMITS = {
    "api/log": 100_000,
    "api/look": 2 * MB,
    "api/photo": 90 * MB,
    "api/original": 90 * MB,
    "api/use": 0,
    "api/skip": 0,
}

SAFETY_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",  # the access key is part of the address
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
}


# ---------- network, access key, certificate ----------


def own_addresses():
    """The addresses of this computer in the home network (Wi-Fi or cable)."""
    addresses, interface = [], ""
    listing = ""
    if shutil.which("ifconfig"):
        listing = subprocess.run(["ifconfig"], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if line and not line[0].isspace():
            interface = line.split(":")[0]
        found = re.search(r"inet (?:addr:)?(\S+)", line)
        if found and interface.startswith(("en", "eth", "wl")):
            address = ipaddress.ip_address(found[1])
            if address.is_private and not address.is_link_local:
                addresses.append(str(address))
    if not addresses:
        sys.exit("No home network found. Connect this computer to it, or give its address with --address.")
    return addresses


def access_key(folder):
    """Whoever knows this key can use the app. It is made once and then stays the same."""
    file = folder / "key.txt"
    if not file.exists():
        letters = "abcdefghjkmnpqrstuvwxyz23456789"  # without those that look alike
        file.touch(mode=0o600)
        file.write_text("".join(secrets.choice(letters) for _ in range(10)))
    return file.read_text().strip()


def certificate(folder, addresses):
    """A self-signed certificate for these addresses. Browsers allow the camera only on encrypted pages."""
    name = "_".join(addresses)
    public, private = folder / f"{name}.crt", folder / f"{name}.key"
    check = ["openssl", "x509", "-checkend", "86400", "-noout", "-in", str(public)]
    if public.exists() and subprocess.run(check, capture_output=True).returncode == 0:
        return public, private  # still good for a day or more
    private.unlink(missing_ok=True)
    private.touch(mode=0o600)
    command = ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "90", "-subj", "/CN=Photo capture"]
    command += ["-addext", "subjectAltName=" + ",".join(f"IP:{address}" for address in addresses)]
    command += ["-addext", "extendedKeyUsage=serverAuth", "-keyout", str(private), "-out", str(public)]
    subprocess.run(command, check=True, capture_output=True)
    return public, private


# ---------- web server ----------


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, port, app):
        super().__init__((address, port), Handler)
        self.app = app

    def get_request(self):
        connection, client = super().get_request()
        connection.settimeout(90)
        # The handshake happens later, in the thread of this connection. So a slow client cannot hold up the others.
        return self.app.tls.wrap_socket(connection, server_side=True, do_handshake_on_connect=False), client

    def handle_error(self, request, client):
        error = sys.exc_info()[1]
        if not isinstance(error, (ssl.SSLError, ConnectionError, TimeoutError)):
            traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "capture"
    sys_version = ""

    def log_message(self, *_):
        pass

    def reply(self, status, content, kind="application/json"):
        body = content if isinstance(content, bytes) else json.dumps(content).encode()
        compress = len(body) > 4000 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compress:
            body = gzip.compress(body, 5)
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SAFETY_HEADERS.items():
            self.send_header(name, value)
        if compress:
            self.send_header("Content-Encoding", "gzip")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status, text):
        """Answers without reading what the client still wants to send. The connection must end after that."""
        self.close_connection = True
        self.reply(status, {"error": text})

    def split_address(self):
        """Splits /<key>/<path>?<options>. The path is None if the key is wrong."""
        try:
            address = urlsplit(self.path)
        except ValueError:
            return None, {}
        parts = address.path.split("/", 2)
        if len(parts) < 3 or not hmac.compare_digest(parts[1].encode(), self.server.app.key.encode()):
            return None, {}
        return parts[2], {name: values[0] for name, values in parse_qs(address.query).items()}

    def do_GET(self):
        path, options = self.split_address()
        app = self.server.app
        photo_set = app.sets.get(options.get("item"))
        if path in PAGE_FILES:
            file, kind = PAGE_FILES[path]
            self.reply(200, (HERE / "page" / file).read_bytes(), kind)
        elif path == "api/plan":
            self.reply(200, app.plan)
        elif path == "api/model":
            self.reply(200, app.model, "application/octet-stream")
        elif path == "api/state" and photo_set:
            self.reply(200, photo_set.state(options.get("version")))
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        path, options = self.split_address()
        if path not in BODY_LIMITS:  # also when the key is wrong
            return self.refuse(404, "Not found")
        length = self.headers.get("Content-Length") or "0"
        if not re.fullmatch("[0-9]{1,12}", length) or "Transfer-Encoding" in self.headers:
            return self.refuse(400, "Bad request")
        if int(length) > BODY_LIMITS[path]:
            return self.refuse(413, "That file is too large.")
        body = self.rfile.read(int(length))
        try:
            status, answer = self.server.app.answer(path, options, body)
        except NotSaved:  # not the fault of the photo: the phone must keep it
            traceback.print_exc()
            status, answer = 507, {"error": "The computer could not save that photo."}
        except Exception:  # whatever goes wrong with one photo: the phone needs an answer, or it sends it for ever
            traceback.print_exc()
            status, answer = 400, {"error": "The computer couldn't read that photo."}
        self.reply(status, answer)


# ---------- what the app can do ----------


def rough_position(text):
    """Turns 12,340,-56 into three numbers (millimetres). None if the page does not know where the phone is."""
    if not text:
        return None
    numbers = [float(part) for part in text.split(",")]
    if len(numbers) != 3 or not all(math.isfinite(number) for number in numbers):
        raise ValueError("a position has three numbers")
    return np.array(numbers)


def readable(text):
    """Text from outside, without control characters that could play tricks on the terminal."""
    return "".join(letter if letter.isprintable() else " " for letter in text)


class App:
    def __init__(self, data, guide_folder, items, verbose):
        self.verbose = verbose
        self.guide = Guide(guide_folder)
        self.plan = json.loads((guide_folder / "plan.json").read_text())
        long_side_angle = 2 * math.degrees(math.atan(PHOTO_SIDE / 2 / focal_length(PHOTO_SIDE * 3 / 4, PHOTO_SIDE)))
        self.plan.update(items=items, has_map=self.guide.has_map, long_side_angle=long_side_angle)
        self.model = (guide_folder / "mesh.bin").read_bytes()
        self.sets = {item: PhotoSet(item, data / "photos" / item, data / "work" / item, self.guide) for item in items}
        self.key = None
        self.tls = None

    def answer(self, path, options, body):
        """Handles one POST request. Returns the status and the answer."""
        if path == "api/log":
            print("[phone]", readable(body[:2000].decode("utf-8", "replace")), flush=True)
            return 200, {}
        if path == "api/look":
            return 200, self.look(body, rough_position(options.get("near")))

        photo_set = self.sets.get(options.get("item"))
        if not photo_set:
            return 404, {"error": "The app was started without this item."}
        if path == "api/photo":
            return 200, self.photo(photo_set, options, body)
        if path == "api/original":  # the full-size version of a photo that came as a light copy
            result = photo_set.original(options["id"], body)
            print(f"[{photo_set.name}] {options['id']} full size, {len(body) // 1024} KB: {result}", flush=True)
            return 200, {"ok": result}
        if path == "api/use":
            return 200, photo_set.use(options["id"], options["on"] == "1")
        if path == "api/skip" and 0 <= int(options["view"]) < len(self.guide.views):
            return 200, photo_set.skip(int(options["view"]), options["on"] == "1")
        return 404, {"error": "Not found"}

    def look(self, jpeg, near):
        """One small live picture: where is the phone?"""
        start = time.time()
        found = self.guide.look(jpeg, near)
        milliseconds = round(1000 * (time.time() - start))
        if self.verbose:
            place = np.round(found["place"]).astype(int).tolist() if found else "not found"
            agree = found["agree"] if found else 0
            print(f"[look] {len(jpeg) // 1024} KB, {milliseconds} ms, {agree} features agree, {place}", flush=True)
        if not found:
            return {"pose": None, "agree": 0, "ms": milliseconds}
        return {"pose": np.round(found["pose"], 5).ravel().tolist(), "agree": found["agree"], "ms": milliseconds}

    def photo(self, photo_set, options, body):
        close = options.get("stage") == "close"
        stage = "close" if close else "wide"
        spot = re.sub(r"[^a-z0-9]", "", options.get("spot", ""))[:6] if close else ""  # becomes part of the file name
        source = options.get("source", "")[:12]
        near = rough_position(options.get("near"))
        state = photo_set.add(body, stage, spot, source, near, options.get("light") == "1")
        shot = state["shot"]
        print(
            f"[{photo_set.name}] {shot['id']} {stage} {spot} sharpness {shot['sharp']}, {shot['agree']} features agree,"
            f" new views {shot['new']}, {state['painted']}% done, {state['seconds']} s: {state['verdict']}",
            flush=True,
        )
        return state


# ---------- start ----------


def inside_repository(folder):
    marks = (".git", "tools/privacy_check.py")  # a ZIP download has no .git
    root = next((parent for parent in HERE.parents if any((parent / mark).exists() for mark in marks)), HERE)
    return folder.is_relative_to(root)


def read_options():
    options = argparse.ArgumentParser(description="Photo capture with live guidance.")
    options.add_argument("--data", type=Path, default=Path.home() / "my-capture", help="where photos are stored")
    options.add_argument("--guide", type=Path, help="guide folder (default: <data>/guide)")
    options.add_argument("--items", default="A", help="names of the copies you want to photograph, e.g. A,B")
    options.add_argument("--port", type=int, default=8443)
    options.add_argument("--address", type=ipaddress.IPv4Address, help="own address, if the app does not find it")
    options.add_argument("--verbose", action="store_true", help="one line for each live picture")
    args = options.parse_args()

    args.data = args.data.expanduser().resolve()
    args.guide = (args.guide or args.data / "guide").expanduser().resolve()
    args.items = [item.strip() for item in args.items.split(",")]
    if inside_repository(args.data):
        sys.exit(
            "The data folder is inside this repository. Photos must not get in there: choose another --data folder."
        )
    if not all(re.fullmatch(r"[A-Za-z0-9-]{1,20}", item) for item in args.items):  # they become folder names
        sys.exit("--items: use letters, digits and - only.")
    if not (args.guide / "plan.json").exists():
        sys.exit(f"There is no guide in {args.guide}. Make one with tools/build_guide.py, see README.md.")
    return args


def main():
    args = read_options()
    private = args.data / "private"
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)  # only for this user

    app = App(args.data, args.guide, args.items, args.verbose)
    addresses = [str(args.address)] if args.address else own_addresses()
    app.key = access_key(private)
    app.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    app.tls.load_cert_chain(*certificate(private, addresses))
    if not app.guide.has_map:
        print("This guide has no map: the app cannot tell where the phone is. It only saves and checks the photos.")

    try:
        servers = [Server(address, args.port, app) for address in addresses]
    except OSError as error:
        sys.exit(f"Cannot use port {args.port} ({error.strerror}). Does the app run already? Else try another --port.")

    links = [f"https://{address}:{args.port}/{app.key}/" for address in addresses]
    code = segno.make(links[0])
    code.save(private / "open-on-phone.png", scale=12, border=3)
    (private / "open-on-phone.png").chmod(0o600)
    code.terminal(compact=True)
    for link in links:
        print(f"Open on the phone: {link}", flush=True)
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # keeps a Mac awake while this runs

    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" ends it like Ctrl-C
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
