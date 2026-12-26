#!/usr/bin/env python3
"""Tries to get private things past privacy_check.py. Standard library only.

    python3 tools/test_privacy_check.py

All names, days and places in here are invented. Never put a real one in: the check does not look for patterns in here.
Texts and small binary files are checked directly. For the hooks it makes throw-away repositories in a temporary folder.
Takes 5 to 15 seconds.
"""

import base64
import gzip
import importlib.util
import io
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("privacy_check", HERE / "privacy_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

NAMES = ["Quelbert", "Van der Björk", "Güney", "Rosa Campo", "Mia", "Ida", "Ada"]
wrong = []


def expect(what, found, should):
    if bool(found) != should:
        wrong.append(what)
        print(f"WRONG  {what}: {'found, but harmless' if found else 'NOT FOUND'}")


# ---------------------------------------------------------------- texts

NAME_FOUND = """Quelbert|QUELBERT|Quelberts room|Quelberts-MacBook-Pro.local|quelbert_room|roomQuelbert|QuelbertRoom|fquelbert
quelbertson|van der Björk|van der Bjoerk|van der bjork|van_der_björk|Güney|Gueney|Guney|G\\u00fcney|G&uuml;ney|Gu\u0308ney
rosacampo|Rosa-Campo|rosa_campo|rosaCampo|Rosa%20Campo.md|G%C3%BCney|Quel\u00adbert|100%Ada|by\u200bMia|Mia|Mias|MIA was here|photoMia.png|mia_01|Ida"""
NAME_HARMLESS = "Miami|Idaho|Friday|Motor|torsion|roses in a camp|miasma"
PATTERN_FOUND = r"""/Users/quelbert/x|/home/quelbert|C:\Users\quelbert|/private/tmp/x|a.person@example.org|a@example.co.uk
The server runs at 192.168.1.23.|person@EXAMPLE.ORG
192.168.1.23|10.0.0.7:8443|2001:db8::1c2b:3d4e|my-mac.ts.net|IMG_1234.jpg|IMG_E1234.jpg|IMG-20290716-WA0001.jpg|PXL_20290716_101112345.jpg
MVIMG_20290716_1011|20290716_101112.jpg|DSC01234.JPG|clip.MOV|sound.m4a|2029-07-16|2029-07-16 10:11|10:11:12|16.07.2029
16. 7. 2029|16.07.29|2029/07/16|16/07/2029|07/16/2029|16-07-2029|20290716|16 July 2029|July 16, 2029|16 July
16. July|Jul 16|on the 16th of July|3 May|3. March|sk-ant-api03-aaaaaaaaaaaaaaaaaaaa|ghp_aaaaaaaaaaaaaaaaaaaaaaaa
github_pat_aaaaaaaaaaaaaaaaaaaaaaaa|token = "abcdefgh"|-----BEGIN PRIVATE KEY-----|GPSLatitude|latitude: 12
mask_IMG_1234.png|IMG 1234|clip_2029-07-16.csv|clip_2029-07-16_10-11.mp4|2029_07_16|16_07_2029|2029.07.16|16-Jul-2029|July 2029|March 2004
at 3:30 pm|3pm|Asia/Tokyo|API_KEY = "abcdefgh"|HF_TOKEN = "abcdefgh"|"token": "abcdefgh"|https://share.icloud.com/photos/0abc
https://photos.app.goo.gl/abc|https://claude.ai/artifact/0abc"""
PATTERN_HARMLESS = r"""127.0.0.1:8377|0.0.0.0|/Users/<you>/x|24 of 24 launches|1.0192 and 0.0102|1920/1080|3 may differ|in 2 decimal places
at 0.90 to 0.95 m/s|section 3.12.2|10 separate cars|5 marks|2026 mm|a token for the page|key.txt|4:3|the second of 12 runs
clip1.mov|a[10:20]|1.2 am|2000_steps|threejs.org 0.180.0|Dec|in May|reverts commit e32feb1f20bb7557bedf85bb9af1d004d2eb4a97|Version 2.0, January 2004
adopted on December 20, 1996|the Council of 11 March 1996"""


def texts():
    for text in NAME_FOUND.replace("\n", "|").split("|"):
        expect(f"name in {text!r}", [1 for what, _, _ in check.scan(text, NAMES) if what == "private word"], True)
    for text in NAME_HARMLESS.split("|"):
        expect(f"name in {text!r}", list(check.scan(text, NAMES)), False)
    for text in PATTERN_FOUND.replace("\n", "|").split("|"):
        expect(f"pattern in {text!r}", list(check.scan(text, [])), True)
    for text in PATTERN_HARMLESS.replace("\n", "|").split("|"):
        expect(f"pattern in {text!r}", list(check.scan(text, [])), False)


# ---------------------------------------------------------------- binary files


def png(*extra, end=b""):
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    picture = part(b"IDAT", zlib.compress(b"\0" + b"\x40\x80\xc0"))
    head = part(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + head + b"".join(part(*e) for e in extra) + picture + part(b"IEND", b"") + end


def webp(*extra, in_picture=(), end=b""):
    part = lambda kind, data: kind + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)
    picture = part(b"ANMF", bytes(16) + part(b"VP8L", bytes(5)) + b"".join(part(*e) for e in in_picture))
    body = b"WEBP" + part(b"VP8X", bytes(10)) + part(b"ANIM", bytes(6)) + picture + b"".join(part(*e) for e in extra)
    return b"RIFF" + struct.pack("<I", len(body)) + body + end


def box(kind, data):
    return struct.pack(">I", 8 + len(data)) + kind + data


def mp4(made=0, kind=b"vide", extra=b"", name=b"VideoHandler\0"):
    times = struct.pack(">III", 0, made, made)
    track = box(b"tkhd", times + bytes(72))
    media = box(b"mdhd", times + bytes(12)) + box(b"hdlr", bytes(8) + kind + bytes(12) + name)
    movie = box(b"mvhd", times + bytes(88)) + box(b"trak", track + box(b"mdia", media)) + extra
    return box(b"ftyp", b"isom" + bytes(4)) + box(b"moov", movie) + box(b"mdat", bytes(16))


def glb(description, extra=b""):
    text = json.dumps({"asset": {"version": "2.0"}, **description}, ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", 4, b"BIN\0") + bytes(4) + extra
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def npz(kind, data, name="a.npy", made=(1980, 1, 1, 0, 0, 0), shape="(2,)"):
    head = f"{{'descr': '{kind}', 'fortran_order': False, 'shape': {shape}, }}\n".encode()
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as z:
        z.writestr(zipfile.ZipInfo(name, made), b"\x93NUMPY\x01\0" + struct.pack("<H", len(head)) + head + data)
    return file.getvalue()


def page(b):
    return f'<script>const model = "{base64.b64encode(b).decode()}"</script>'.encode()


NOISE = b"".join(struct.pack(">I", zlib.crc32(bytes([i, j]))) for i in range(40) for j in range(40))
GPS_PHOTO = b"\xff\xd8\xff\xe1\x00\x20Exif\0\0" + bytes(400)
BINARY = [  # name, bytes, should something be found?
    ("figures/clean.png", png(), False),
    ("figures/text.png", png((b"tEXt", b"Comment\0hello")), True),
    ("figures/exif.png", png((b"eXIf", bytes(20))), True),
    ("figures/profile.png", png((b"iCCP", b"monitor\0\0" + zlib.compress(b"x"))), True),
    ("figures/behind.png", png(end=b"more"), True),
    ("figures/photo.png", GPS_PHOTO, True),
    ("figures/clean.webp", webp(), False),
    ("figures/exif.webp", webp((b"EXIF", bytes(21))), True),
    ("figures/text.webp", webp((b"XMP ", b"made by somebody")), True),
    ("figures/profile.webp", webp((b"ICCP", b"monitor")), True),
    ("figures/hidden.webp", webp(in_picture=((b"NOTE", b"hello"),)), True),
    ("figures/behind.webp", webp(end=b"more"), True),
    ("figures/sound.webp", b"RIFF" + struct.pack("<I", 4) + b"WAVE", True),
    ("figures/clean.mp4", mp4(), False),
    ("figures/time.mp4", mp4(made=3_800_000_000), True),
    ("figures/sound.mp4", mp4(kind=b"soun"), True),
    ("figures/place.mp4", mp4(extra=box(b"udta", box(b"\xa9xyz", b"+12.3+045.6/"))), True),
    ("figures/adobe.mp4", mp4() + box(b"uuid", bytes(40)), True),
    ("figures/track_name.mp4", mp4(name=b"clip by Quelbert\0"), True),
    ("models/clean.glb", glb({"nodes": [{"name": "car"}]}), False),
    ("models/name.glb", glb({"nodes": [{"name": "Güney"}]}), True),
    ("models/picture.glb", glb({"images": [{"bufferView": 0}]}), True),
    ("models/more.glb", glb({}, extra=struct.pack("<I4s", 4, b"XTRA") + b"abcd"), True),
    ("data/clean.npz", npz("<U4", "stop1-02".encode("utf-32-le")), False),
    ("data/names.npz", npz("<U3", "MiaAda".encode("utf-32-le")), True),
    ("data/names_big_endian.npz", npz(">U3", "MiaAda".encode("utf-32-be")), True),
    ("data/names_bytes.npz", npz("|S3", b"MiaAda"), True),
    ("data/array_name.npz", npz("<f4", bytes(8), name="Quelbert.npy"), True),
    ("data/time.npz", npz("<f4", bytes(8), made=(2029, 7, 16, 10, 11, 12)), True),
    ("data/objects.npz", npz("|O", bytes(8)), True),
    ("replay/clean.html", page(gzip.compress(NOISE, mtime=0)), False),
    ("replay/time.html", page(gzip.compress(NOISE, mtime=1_900_000_000)), True),
    ("replay/name.html", page(gzip.compress(NOISE + b'{"made by": "Quelbert"}', mtime=0)), True),
    ("replay/photo.html", page(GPS_PHOTO), True),
    ("replay/sound.html", page(b"ID3\x04\0" + NOISE), True),
    ("docs/photo_in_lines.md", base64.encodebytes(GPS_PHOTO), True),
    ("docs/linked.md", None, True),
    ("docs/not_text.md", b"\xff\xfe\0\0", True),
    ("docs/photo.jpg", GPS_PHOTO, True),
    ("photos/list.md", b"nothing", True),
    ("docs/Quelbert.md", b"nothing", True),
    ("docs/clean.md", "The car stops at jump 3 in 0 of 10 launches.\n".encode(), False),
    ("docs/utf16.md", "Quelbert".encode("utf-16-le"), True),
]


def binary():
    for name, b, should in BINARY:
        expect(name, list(check.about_the_file(name, b, NAMES)), should)


# ---------------------------------------------------------------- hooks and allow-list

MADE_UP = """figures/living_room.png figures/clip.mp4 models/room.glb data/point_cloud.npz data/photos/list.csv data/keys/key.json
docs/private/diary.md code/.env code/capture/.env.json code/.claude/settings.json code/work/shots.json photos/a.png notes.md
benchmarks/room.png out/a.md sound.m4a a.mov a.HEIC .private-words id_rsa key.pem replay/other.html docs/a.pdf""".split()


class Repository:
    """A throw-away copy of the tools and .gitignore, with the hooks switched on."""

    def __init__(self, folder, names=True):
        self.root = folder / "repository"
        ignore = shutil.ignore_patterns("__pycache__", "test_*")  # this file holds the invented names
        shutil.copytree(HERE, self.root / "tools", ignore=ignore)
        shutil.copy(HERE.parent / ".gitignore", self.root)
        if names:
            (folder / ".private-words").write_text("\n".join(NAMES), encoding="utf8")
        self.git("init", "-q")
        for hook in (HERE / "hooks").iterdir():
            shutil.copy(hook, self.root / ".git/hooks")

    def git(self, *a, name="toolbox", mail="toolbox@hot-wheels-toolbox.invalid", zone="UTC"):
        who = {
            f"GIT_{role}_{what}": text
            for role in ("AUTHOR", "COMMITTER")
            for what, text in (("NAME", name), ("EMAIL", mail))
        }
        return subprocess.run(
            ["git", *a], cwd=self.root, env={**os.environ, **who, "TZ": zone}, capture_output=True, text=True
        )

    def write(self, name, text):
        file = self.root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf8")

    def refuses(self, message="Update", **who):
        return self.git("commit", "-qm", message, **who).returncode != 0


def hooks():
    folder = lambda name: pathlib.Path(tempfile.mkdtemp(prefix=f"{name}-", dir=temporary))
    with tempfile.TemporaryDirectory() as temporary:
        repo = Repository(folder("a"))
        for name in MADE_UP:
            repo.write(name, "x")
        waiting = repo.git("ls-files", "-co", "--exclude-standard").stdout.split()
        for name in MADE_UP:
            expect(f".gitignore lets in {name}", name in waiting, False)

        repo = Repository(folder("b"))
        repo.write("docs/a.md", "Nothing private.\n")
        repo.git("add", "-A")
        expect("commit with an ordinary address", repo.refuses(mail="somebody@example.org"), True)
        expect("commit with a private author", repo.refuses(name="Mia Quelbert"), True)
        expect("commit with a name in the address", repo.refuses(mail="1+mia-quelbert@users.noreply.github.com"), True)
        expect("commit with a name behind the @", repo.refuses(mail="lab@quelbert.invalid"), True)
        expect("commit with a time zone", repo.refuses(zone="Asia/Tokyo"), True)
        expect("commit with a name in the message", repo.refuses("Thanks to Quelbert"), True)
        expect("commit with a date in the message", repo.refuses("Filmed on 16 July"), True)
        expect("commit with a date behind an issue number", repo.refuses("#12 filmed on 16 July"), True)
        expect("commit with a date in a line with #", repo.refuses("# Filmed on 16 July"), True)
        expect("commit with an address in the message", repo.refuses("Update\n\nHelped-by: A <a@example.org>"), True)
        expect("neutral commit", repo.refuses(), False)

        repo.write("docs/a.md", "Quelbert filmed this.\n")
        repo.git("add", "-A")
        expect("private word in a file", repo.refuses(), True)
        repo.write("docs/a.md", "Somebody filmed this.\n")
        expect("corrected in the folder, but not staged", repo.refuses(), True)
        repo.git("add", "-A")
        expect("corrected and staged", repo.refuses(), False)

        (repo.root / "docs/a.md").unlink()
        (repo.root / "docs/a.md").symlink_to("/somewhere/private.md")
        repo.git("add", "-A")
        expect("file replaced by a link", repo.refuses(), True)
        repo.git("rm", "-qf", "docs/a.md")
        expect("file taken out", repo.refuses(), False)

        repo.write("figures/room.png", "x")
        (repo.root / "figures/room.png").write_bytes(png())
        repo.git("add", "-f", "figures/room.png")
        expect("picture that is not named in .gitignore, taken in with git add -f", repo.refuses(), True)

        repo.git("switch", "-q", "--orphan", "gh-pages")
        repo.write("photos/room.txt", "x")
        repo.git("add", "-A")
        expect("commit in a new empty branch, without the check and without .gitignore", repo.refuses(), True)

        away = folder("away")  # stands for the public place
        repo = Repository(folder("d"))
        subprocess.run(["git", "init", "-q", "--bare", str(away)], check=True)
        repo.git("remote", "add", "origin", str(away))
        push = lambda *a: repo.git("push", "-q", "origin", *a).returncode != 0
        repo.git("checkout", "-qb", "main")
        repo.write("docs/a.md", "Nothing private.\n")
        repo.git("add", "-A")
        repo.git("commit", "-qm", "Start")
        repo.write("docs/a.md", "Nothing private in here.\n")
        repo.git("commit", "-qam", "Better sentence")
        expect("neutral push", push("main"), False)
        repo.git("checkout", "-qb", "elsewhere")  # made without the hooks, as on a web page
        repo.write("docs/b.md", "Quelbert filmed this.\n")
        repo.git("add", "-A")
        repo.git("commit", "-qnm", "More")
        repo.git("rm", "-qf", "docs/b.md")
        repo.git("commit", "-qnm", "Less")
        repo.git("checkout", "-q", "main")
        repo.git("merge", "-q", "--no-ff", "--no-edit", "elsewhere")
        expect("push of a private word that a later commit took out again", push("main"), True)
        repo.git("reset", "-q", "--hard", "origin/main")
        repo.git("revert", "--no-edit", "HEAD", zone="Asia/Tokyo")
        expect("push of a revert with a time zone", push("main"), True)
        repo.git("reset", "-q", "--hard", "origin/main")
        repo.git("tag", "-a", "v1", "-m", "Filmed by Mia")
        expect("push of a tag with a name", push("v1"), True)
        repo.git("tag", "-a", "v2", "-m", "First release")
        expect("push of a neutral tag", push("v2"), False)
        expect("push of a branch with a name", push("main:refs/heads/mia-test"), True)
        repo.git("tag", "-a", "v3", "-m", "Clean", "v1")
        expect("push of a tag on a tag with a name", push("v3"), True)
        expect("push of a single file as a tag", push("main:docs/a.md:refs/tags/file"), True)
        repo.git("push", "-q", "--no-verify", "origin", "elsewhere")
        subprocess.run(["git", "init", "-q", "--bare", str(away / "public")], check=True)
        repo.git("remote", "set-url", "origin", str(away / "public"))
        expect("push of old commits after origin got a new address", push("elsewhere"), True)

        for text, how in (("Quelbert  # last name\nMia", "a comment behind it"), ("Quelbert, Mia", "a comma")):
            repo = Repository(folder("e"))
            (repo.root.parent / ".private-words").write_text(text, encoding="utf8")
            repo.write("docs/a.md", "Quelbert filmed this.\n")
            repo.git("add", "-A")
            expect(f"private word with {how} in the list", repo.refuses(), True)

        repo = Repository(folder("c"), names=False)
        repo.write("docs/a.md", "Nothing private.\n")
        repo.git("add", "-A")
        expect("no list of private words", repo.refuses(), True)


if __name__ == "__main__":
    texts()
    binary()
    hooks()
    print(f"{len(wrong)} wrong" if wrong else "everything private was found, everything harmless passed")
    sys.exit(1 if wrong else 0)
