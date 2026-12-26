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
"""Checks the web server: does it answer the page, and does it refuse everything it should refuse?

input:   any guide folder
output:  one line for each check, "ok" or "WRONG"; exit code 1 if something is wrong
run:     uv run test/check_server.py --guide ~/my-capture/guide
time:    about 5 s

It starts a server of its own on this computer, with a temporary data folder. A running app is not touched.
"""

import argparse
import http.client
import io
import json
import socket
import ssl
import stat
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from running_server import running_server

MB = 2**20


class Client:
    def __init__(self, port, key):
        self.port = port
        self.key = key
        self.wrong = 0
        self.tls = ssl.create_default_context()
        self.tls.check_hostname = False
        self.tls.verify_mode = ssl.CERT_NONE  # the certificate is self-signed

    def ask(self, method, path, body=None, headers=None, with_key=True):
        """Returns status, headers and content. The path is sent as it is, tricks included."""
        connection = http.client.HTTPSConnection("127.0.0.1", self.port, context=self.tls, timeout=120)
        connection.request(method, f"/{self.key}/{path}" if with_key else path, body, headers or {})
        answer = connection.getresponse()
        content = answer.read()
        connection.close()
        return answer.status, dict(answer.getheaders()), content

    def raw(self, text):
        """Sends any text and returns the first line of the answer."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as plain:
            with self.tls.wrap_socket(plain) as connection:
                connection.sendall(text.encode())
                return connection.recv(4000).decode("latin-1").split("\r\n")[0]

    def check(self, what, good, seen=""):
        self.wrong += not good
        print(f"{'ok   ' if good else 'WRONG'}  {what}{'' if good else f'  ->  {seen}'}", flush=True)


def picture(width, height, kind="JPEG", seed=0):
    """A sharp picture of random blocks. It shows no object, so the server must say that it cannot place it."""
    chance = np.random.default_rng(seed)
    blocks = chance.integers(0, 255, (height // 24 + 1, width // 24 + 1, 3), np.uint8)
    pixels = blocks.repeat(24, 0).repeat(24, 1)[:height, :width]
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, kind)
    return file.getvalue()


def gigantic_png(side):
    """A small file that unpacks into side x side pixels."""

    def chunk(kind, content):
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))

    packer = zlib.compressobj(9)
    row = bytes(side // 8 + 1)
    rows = b"".join(packer.compress(row * 500) for _ in range(side // 500)) + packer.flush()
    header = struct.pack(">IIBBBBB", side, side, 1, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", rows) + chunk(b"IEND", b"")


def check_pages(client):
    status, headers, content = client.ask("GET", "")
    client.check("the page opens with the key", status == 200 and b"<title>" in content, status)
    client.check("no answer is kept by the browser", headers.get("Cache-Control") == "no-store", headers)
    client.check("the page may load nothing from elsewhere", "default-src 'self'" in headers["Content-Security-Policy"])
    client.check("the server does not tell its versions", headers.get("Server", "").strip() == "capture", headers)
    for file in ("style.css", "app.js", "advice.js", "position.js", "scene.js", "storage.js", "vectors.js"):
        status, headers, content = client.ask("GET", file)
        client.check(f"{file} comes", status == 200 and len(content) > 500, status)
    status, _, content = client.ask("GET", "api/plan")
    client.check("the plan comes", status == 200 and json.loads(content)["items"] == ["A", "B"], status)
    status, _, content = client.ask("GET", "api/model")
    client.check("the model comes", status == 200 and len(content) > 1000, status)


def check_doors(client):
    wrong = "x" * len(client.key)
    for path in (
        "/",
        "/index.html",
        f"/{wrong}/",
        f"/{wrong}/api/plan",
        "//",
        f"/{client.key}",
        f"/{client.key[:-1]}/",
    ):
        status, _, content = client.ask("GET", path, with_key=False)
        shown = path.replace(client.key, "<key>").replace(client.key[:-1], "<key without its last letter>")
        client.check(f"no way in without the key: GET {shown}", status == 404, status)
    for path in (
        "../server.py",
        "server.py",
        "%2e%2e/server.py",
        "..%2f..%2fprivate%2fkey.txt",
        "private/key.txt",
        "page/app.js",
        "/etc/hosts",
        "app.js/",
        "app.js%00",
        "api/state?item=C",
        "api/state",
    ):
        status, _, content = client.ask("GET", path)
        client.check(f"only the listed files: GET {path}", status == 404 and len(content) < 100, status)
    for method in ("PUT", "DELETE", "OPTIONS"):
        status, _, _ = client.ask(method, "api/plan")
        client.check(f"{method} is not known", status == 501, status)


def check_sizes(client):
    key = client.key
    line = client.raw(f"POST /{key}/api/photo?item=A HTTP/1.1\r\nHost: x\r\nContent-Length: {91 * MB}\r\n\r\n")
    client.check("a photo of 91 MB is refused before it is sent", " 413 " in line, line)
    line = client.raw(f"POST /{key}/api/look HTTP/1.1\r\nHost: x\r\nContent-Length: {3 * MB}\r\n\r\n")
    client.check("a live picture of 3 MB is refused before it is sent", " 413 " in line, line)
    line = client.raw(f"POST /wrong/api/photo HTTP/1.1\r\nHost: x\r\nContent-Length: {50 * MB}\r\n\r\n")
    client.check("without the key nothing is read", " 404 " in line, line)
    for length in ("-1", "abc", "1e9", "9" * 5000):
        line = client.raw(f"POST /{key}/api/look HTTP/1.1\r\nHost: x\r\nContent-Length: {length}\r\n\r\n")
        client.check(f"bad length {length[:8]} is refused", " 400 " in line, line)
    line = client.raw(f"POST /{key}/api/look HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
    client.check("content without a length is refused", " 400 " in line, line)


def check_pictures(client, data):
    bomb = gigantic_png(20000)
    small_bomb = Image.new("L", (9000, 9000))
    file = io.BytesIO()
    small_bomb.save(file, "JPEG")
    status, _, content = client.ask("POST", "api/look", file.getvalue())
    client.check(
        "a live picture with too many pixels is not unpacked", json.loads(content).get("pose", 1) is None, content
    )
    status, _, content = client.ask("POST", "api/look?near=1,2", picture(540, 720))
    client.check("a strange rough position is refused", status == 400, status)
    status, _, content = client.ask("POST", "api/look?near=1,2,nan", picture(540, 720))
    client.check("a rough position that is no number is refused", status == 400, status)

    for what, body in {
        "an empty photo": b"",
        "a text": b"this is not a photo" * 100,
        "half a photo": picture(1200, 1600)[:20000],
        "a tiny photo": picture(48, 64),
        f"a PNG of {len(bomb) // 1024} KB that unpacks to 400 million pixels": bomb,
        "a GIF": picture(1200, 1600, "GIF"),
    }.items():
        status, _, content = client.ask("POST", "api/photo?item=A&stage=wide&source=guided", body)
        client.check(f"{what} gets a clear answer", status == 400 and b"error" in content, (status, content[:80]))
    status, _, _ = client.ask("POST", "api/photo?item=C&stage=wide&source=guided", picture(1512, 2016))
    client.check("a photo of an unknown item gets 404, then the phone keeps it", status == 404, status)
    client.check("none of them is stored", not list((data / "photos").rglob("*.*")), list((data / "photos").rglob("*")))

    options = "item=A&stage=close&spot=../../v7&source=guided"
    status, _, content = client.ask("POST", f"api/photo?{options}", picture(1512, 2016))
    client.check("a good photo is stored", status == 200, (status, content[:80]))
    files = [str(file.relative_to(data / "photos")) for file in (data / "photos").rglob("*.jpg")]
    client.check("under a name the server has chosen", files == ["A/closev7_0001.jpg"], files)
    state = json.loads(client.ask("GET", "api/state?item=A")[2])
    client.check("and it is counted", state["photos"] == 1 and state["last"] == "0001", state)
    for path in ("api/use?item=A&id=../key&on=0", "api/skip?item=A&view=99999&on=1", "api/skip?item=A&view=-1&on=1"):
        status, _, _ = client.ask("POST", path)
        client.check(f"refused: {path}", status in (400, 404), status)
    status, _, content = client.ask("POST", "api/use?item=A&id=0001&on=0")
    client.check(
        "Remove puts it aside, it is not deleted", (data / "photos/A/not-used/closev7_0001.jpg").exists(), status
    )


def check_folder(client, data):
    private = data / "private"
    client.check("the private folder is only for this user", stat.S_IMODE(private.stat().st_mode) == 0o700)
    for file in private.iterdir():
        mode = stat.S_IMODE(file.stat().st_mode)
        client.check(
            f"only this user can read {file.suffix} files there", file.suffix == ".crt" or mode == 0o600, oct(mode)
        )
    log = "\x1b[2J evil \x07"
    client.ask("POST", "api/log", json.dumps(log, ensure_ascii=False).encode())
    text = (data / "server.log").read_text()
    client.check("the page cannot send control characters to the terminal", "evil" in text and "\x07" not in text)
    client.check("the server never had an unexpected error", "BrokenPipe" not in text and "thread" not in text.lower())


def main():
    options = argparse.ArgumentParser(description="Check the web server of the capture app.")
    options.add_argument("--guide", type=Path, required=True)
    args = options.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder)
        with running_server(args.guide, data) as (port, key):
            client = Client(port, key)
            check_pages(client)
            check_doors(client)
            check_sizes(client)
            check_pictures(client, data)
            check_folder(client, data)
    print("everything as it should be" if not client.wrong else f"{client.wrong} things are wrong")
    sys.exit(client.wrong > 0)


if __name__ == "__main__":
    main()
