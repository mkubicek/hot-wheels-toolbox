#!/usr/bin/env python3
"""Privacy check for this repository. Standard library only.

    python3 tools/privacy_check.py                 every file git would commit (or every file, before "git init")
    python3 tools/privacy_check.py --staged        only what is staged (hook pre-commit)
    python3 tools/privacy_check.py --message FILE  text, author and time zone of a commit (hook commit-msg)
    python3 tools/privacy_check.py --push ADDRESS  every new commit and tag, with each file they bring (hook pre-push)

Switch the hooks on in every new clone, before the first commit:  cp tools/hooks/* .git/hooks/
Do not use core.hooksPath for this: a new empty branch, for example gh-pages, has neither this folder nor .gitignore, so
nothing at all would be checked there. With the copies every commit and push without this script is refused.
If "git config core.hooksPath" already prints a folder, git looks only in there and the copies do nothing. Then also run
"git config core.hooksPath .git/hooks" in this repository.
With the hooks on, a commit also needs a no-reply address and the time zone UTC, otherwise it is refused:

    git config user.email <name>@users.noreply.github.com   once
    TZ=UTC git commit                                       every time
    TZ=UTC git commit --amend --no-edit --reset-author      repairs the last commit

1. Allow-list: only known file types in known folders, no large files. Anything else is refused.
2. Patterns: home folders, e-mail addresses, network addresses, phone file names, dates, keys, places.
3. Private words (names, places), also in other spellings and inside longer words.
4. Hidden data in pictures, films, 3D models, NumPy archives and in the packed blocks of web pages.
5. What every commit shows: name, address and time zone of the author, and the message. Its date and hour are not checked.

Private words must not stand in this file, because this file is public. Put them, one per line, into a file
`.private-words` in the folder ABOVE this repository, so it can never be committed. Without that file the check fails.

What it cannot do:
- It does not see what a picture shows. Look at every new picture, film and 3D model yourself, then name it in .gitignore.
- Called by hand it reads the files of today, not older commits. The hook pre-push asks the other side what it has and
  reads every commit that is new there. This is needed because cherry-pick, rebase, revert and tag call neither of the
  other two hooks, and merge calls only commit-msg. If it reports an old commit from a web page, run "git fetch" first.
- The hooks run only where they were switched on. An edit, an upload or a merge on the web page of GitHub is not checked,
  and it writes the name of the account, a time zone and maybe an address into the commit.
- The patterns do not know every form: phone numbers, bare coordinates and passwords without quotes are not found.
  The list of private words is the place for such things.
Last step before publishing: clone the repository into a folder next to it, switch the hooks on and run the check there.
"""

import base64
import gzip
import html
import io
import json
import pathlib
import re
import struct
import subprocess
import sys
import unicodedata
import urllib.parse
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_MB = 25
TEXT = {".md", ".py", ".js", ".css", ".html", ".csv", ".json", ".txt", ".toml", ".sh", ".swift", ".c", ".cff", ".yml"}
PLAIN_NAMES = {".gitignore", ".gitattributes", "LICENSE", "pre-commit", "commit-msg", "pre-push", "uv.lock"}
FOLDERS = {"", "docs", "data", "models", "figures", "code", "tools", "replay", "benchmarks"}
# how the allowed binary files begin: a photo with a wrong name must not slip through
FIRST_BYTES = {".png": (0, b"\x89PNG\r\n\x1a\n"), ".mp4": (4, b"ftyp"), ".glb": (0, b"glTF"), ".npz": (0, b"PK\3\4")}
FIRST_BYTES[".webp"] = (8, b"WEBP")
# the only parts a picture or a film may have. Text, dates, places, sound and colour profiles are not among them
PNG_PARTS = set("IHDR PLTE tRNS IDAT IEND sRGB gAMA pHYs".split())
WEBP_PARTS = {"VP8X", "VP8 ", "VP8L", "ALPH", "ANIM", "ANMF"}
MP4_BOXES = set(
    "ftyp free mdat moov mvhd trak tkhd edts elst mdia mdhd hdlr minf vmhd dinf dref stbl stsd stts stss ctts stsc stsz "
    "stco co64 sgpd sbgp udta meta ilst \xa9too data".split()
)
MP4_CONTAINERS = set("moov trak edts mdia minf stbl udta meta ilst \xa9too".split())

# Only English months. Months in another language, holidays and weekdays belong into the list of private words
MONTH = (
    r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|apr(?:il)?|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?"
    r"|nov(?:ember)?|dec(?:ember)?)|M(?:ay|ar(?:ch)?)|MA(?:Y|R(?:CH)?))"
)
PATTERNS = {
    "home folder": r"/Users/(?!<)[\w.-]+|/home/[\w.-]+|[A-Z]:\\\\?Users|/private/(?:tmp|var)|/var/folders|scratchpad",
    "e-mail address": r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}(?:\.[A-Za-z]{2,})?",
    "network address": r"(?<![\w.])(?!127\.0\.0\.1|0\.0\.0\.0)(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)"
    r"|\b[\w-]+\.ts\.net\b|(?i:tailscale)"
    r"|(?i:(?<![\w:])(?:fe80|f[cd][0-9a-f]{2}|2[0-9a-f]{3}):(?:[0-9a-f]{0,4}:){2,6}[0-9a-f]{1,4}(?![\w:]))",
    # \b does not help next to "_", so these ask for "no digit" or "no letter" instead: clip_2029-07-16.csv, mask_IMG_1234
    "phone file name": r"(?i:(?<![a-z])(?:MV)?(?:IMG|DSC[FN]?|MOV|VID|PXL)[ _-]?E?\d{3,})|\.(?:HEIC|MOV|m4a)\b",
    "time of day": r"(?<!\d)20\d\d-\d\d-\d\d[T _]\d\d[:-]\d\d|(?<!\d)\d{1,2}:\d\d:\d\d(?!\d)"
    r"|(?i:(?<![\d.])\d{1,2}(?:[:.]\d\d)?\s?[ap]m\b)"
    r"|(?<![\w:.\[])(?<!, )(?:[01]\d|2[0-3]):[0-5]\d(?![\w:\]])"
    r"|\b(?:Africa|America|Asia|Australia|Europe|Pacific)/[A-Z]\w+",
    "date": r"(?<!\d)20\d\d[-/_.][01]?\d[-/_.][0-3]?\d(?!\d)"
    r"|(?<![\d.])[0-3]?\d[-/_.][0-3]?\d[-/_.]20\d\d(?!\d)"
    r"|(?<!\d)[0-3]?\d\.\s?[01]?\d\.\s?20\d\d(?!\d)|(?<!\d)[0-3]\d\.[01]\d\.2\d(?!\d)"
    r"|(?<!\d)20[23]\d(?:0\d|1[0-2])(?:[0-2]\d|3[01])(?!\d)"
    r"|(?<![\d.])2\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)|(?<![\d./])[0-3]?\d/[0-3]?\d/2\d(?![\d./])"
    rf"|(?<![\d.])\d{{1,2}}(?:st|nd|rd|th|\.)?[\s_-]?(?:of\s)?{MONTH}(?![A-Za-z])"
    rf"|(?<![A-Za-z]){MONTH}\.?[\s_-]?(?:20\d\d|\d{{1,2}}(?:st|nd|rd|th)?)(?!\d)",
    "secret": r"-----BEGIN|(?i:(?:api[_-]?key|passw(?:or)?d|secret|token)['\"]?\s*[=:]\s*['\"][^'\"]{6,})"
    r"|\bsk-[\w-]{16,}|\bgithub_pat_\w{20,}|\bgh[pousr]_[A-Za-z0-9]{20,}",
    "private link": r"(?i:\b(?:icloud\.com|(?:photos|maps)\.app\.goo\.gl|(?:photos|drive|docs)\.google\.com"
    r"|google\.[a-z.]{2,6}/maps|dropbox\.com|we\.tl|1drv\.ms|claude\.ai|chatgpt\.com)\b)",
    "position": r"(?i)\bGPS\w*|\blatitude\b|\blongitude\b",
}
# the only dates that may stand anywhere: they belong to the texts of the Apache License and of CC BY 4.0
PUBLIC_DATES = "Version 2.0, January 2004", "adopted on December 20, 1996", "the Council of 11 March 1996"
# these files explain or test the patterns. Private words are looked for in them too
SELF = {"tools/privacy_check.py", "tools/test_privacy_check.py", ".gitignore"}


# ---------------------------------------------------------------- which files, and what is in them


def git(*a):
    # "git replace" hides an old commit only in here, a push sends it all the same: --no-replace-objects shows it
    how = ["--no-replace-objects", "--literal-pathspecs", "-C", str(ROOT)]
    return subprocess.run(["git", *how, *a], capture_output=True, check=True).stdout


def files(staged):
    if not (ROOT / ".git").exists():
        every = (p for p in ROOT.rglob("*") if p.is_symlink() or p.is_file())
        return [p for p in every if p.name != ".private-words" and "__pycache__" not in p.parts]
    if staged:
        names = git("diff", "--cached", "--name-only", "--no-renames", "--diff-filter=d", "-z")
    else:
        names = git("ls-files", "-co", "--exclude-standard", "-z")
    paths = [ROOT / f for f in names.decode().split("\0") if f]
    return paths if staged else [p for p in paths if p.is_symlink() or p.exists()]


def content(p, staged):
    """The bytes of a file. Staged: as the commit will hold it. The folder can be different by now.

    None for a link and for another git repository inside this one (a submodule).
    """
    if not staged:
        return None if p.is_symlink() or p.is_dir() else p.read_bytes()
    rel = p.relative_to(ROOT).as_posix()
    no_file = git("ls-files", "-s", "--", rel).startswith((b"120000", b"160000"))
    return None if no_file else git("cat-file", "blob", f":{rel}")


def not_let_in(names):
    """Those of the files that .gitignore does not let in. "git add -f" takes them in all the same."""
    if not (ROOT / ".git").exists():
        return []
    ask = ["git", "-C", str(ROOT), "check-ignore", "--no-index", "-z", "--stdin"]
    answer = subprocess.run(ask, input="\0".join(names).encode(), capture_output=True)
    if answer.returncode > 1:  # 1 means: all of them are let in
        raise RuntimeError(answer.stderr.decode())
    shut_out = [name for name in answer.stdout.decode().split("\0") if name]
    advice = "Look at it, then name it there. If you push another branch, check that branch out first"
    return [f"{name}  is not let in by the .gitignore in this folder. {advice}" for name in shut_out]


# ---------------------------------------------------------------- words and patterns


def words():
    """One word or name per line or between commas. Everything behind a # is a comment."""
    f = ROOT.parent / ".private-words"
    text = re.sub(r"#.*", "", f.read_text(encoding="utf-8-sig")) if f.exists() else ""
    return [w.strip() for w in re.split(r"[\n,;]", text) if w.strip()]


def plain(text):
    """Small letters without dots and accents, aB as a b. Line breaks stay, so the line numbers stay right."""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), html.unescape(text))
    text = unicodedata.normalize("NFKD", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)).casefold()
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub("(?<=[aou])e", "", text)  # ae, oe and ue count as a, o and u, like the letters with dots


def spellings(word):
    """A pattern for plain(text): any space, line break, _ or - may stand between the parts of a name.

    A long word also counts inside a longer one, for example first and last name in one word. A short one would turn up
    in ordinary words, so it counts only alone or with an s at the end.
    """
    body = r"[\W_]*".join(re.escape(part) for part in re.split(r"[\W_]+", plain(word)) if part)
    return body if len(re.sub(r"[\W_]", "", word)) > 4 else rf"(?<![a-z]){body}s?(?![a-z])"


def scan(text, private):
    """(what, the place itself, line). Of a private word only the first letter is shown."""
    # the name of a commit, as in "This reverts commit e32feb1f20...", can hold something like 32feb
    text = re.sub(r"\b[0-9a-f]{40}\b", "x" * 40, re.sub("|".join(map(re.escape, PUBLIC_DATES)), " ", text))
    for name, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text):
            yield name, m.group(0)[:60], text.count("\n", 0, m.start()) + 1
    # read twice: as it stands, and with links decoded (%20, %C3%BC) and invisible characters (Cf) taken out. The second
    # reading alone could eat the first letters of a name right behind a % sign, or make one word of two
    decoded = "".join(c for c in urllib.parse.unquote(html.unescape(text)) if unicodedata.category(c) != "Cf")
    for flat in dict.fromkeys([plain(text), plain(decoded)]):
        for w in private:
            for m in re.finditer(spellings(w), flat):
                yield "private word", w[0] + "...", flat.count("\n", 0, m.start()) + 1


# ---------------------------------------------------------------- binary files
# Each reader yields a sentence for everything that should not be there, and ("text", ...) for text to be searched.


def png(b):
    i = 8
    while i + 8 <= len(b):
        n, kind = struct.unpack(">I4s", b[i : i + 8])
        i += 12 + n
        if kind.decode("latin1") not in PNG_PARTS:
            yield f"PNG carries {kind.decode('latin1')!r}, save it without metadata"
        if kind == b"IEND" and i < len(b):
            yield f"{len(b) - i} bytes after the end of the PNG"
            return


def webp(b):
    def parts(i, end):
        while i + 8 <= end:
            kind, n = struct.unpack("<4sI", b[i : i + 8])
            yield kind.decode("latin1")
            if kind == b"ANMF":  # one picture of a moving one: 16 bytes about its place and time, then parts again
                yield from parts(i + 24, i + 8 + n)
            i += 8 + n + n % 2
        if i != end:
            yield "a broken end"

    for kind in parts(12, len(b)):
        if kind not in WEBP_PARTS:
            yield f"WebP carries {kind!r}, save it without metadata"
    if struct.unpack("<I", b[4:8])[0] + 8 != len(b):
        yield "WebP is longer or shorter than it says"


def mp4(b):
    def boxes(i, end):
        while i + 8 <= end:
            n, kind = struct.unpack(">I4s", b[i : i + 8])
            kind, head = kind.decode("latin1"), 8
            if n == 1:
                n, head = struct.unpack(">Q", b[i + 8 : i + 16])[0], 16
            if n < head:
                yield "broken", i, end
                return
            yield kind, i + head, i + n
            if kind in MP4_CONTAINERS:
                yield from boxes(i + head + (4 if kind == "meta" else 0), i + n)
            i += n

    for kind, start, end in boxes(0, len(b)):
        if kind not in MP4_BOXES:
            yield f"film carries {kind!r}, write it without metadata"
        if kind in ("mvhd", "tkhd", "mdhd") and any(b[start + 4 : start + (12 if b[start] == 0 else 20)]):
            yield f"film carries a creation time in {kind}"
        if kind == "hdlr" and b[start + 8 : start + 12] not in (b"vide", b"mdir"):
            yield f"film has a track of the kind {b[start + 8 : start + 12]!r}, only a picture is allowed"


def glb(b):
    kinds, i = [], 12
    while i + 8 <= len(b):
        n, kind = struct.unpack("<I4s", b[i : i + 8])
        if kind == b"JSON":
            description = json.loads(b[i + 8 : i + 8 + n])
            if description.get("images"):
                yield f"3D model carries {len(description['images'])} embedded picture(s)"
            yield "text", json.dumps(description, ensure_ascii=False)
        kinds.append(kind)
        i += 8 + n
    if kinds not in ([b"JSON"], [b"JSON", b"BIN\0"]) or i != len(b):
        yield "3D model holds more than one description and one block of numbers"


def npz(b):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        if z.comment:
            yield "archive carries a comment"
        for f in z.infolist():
            yield "text", f.filename
            if f.date_time != (1980, 1, 1, 0, 0, 0) or f.comment:
                yield f"{f.filename} carries a time or a comment"
            head, _, body = z.read(f).partition(b"\n")
            if b"O'" in head:
                yield f"{f.filename} holds Python objects"
            texts = re.search(rb"'descr': '([<>|])([US])(\d+)'", head)
            if texts:
                order, kind, letters = texts[1], texts[2], max(1, int(texts[3]))
                size = 4 * letters if kind == b"U" else letters
                code = {b"U": "utf-32-be" if order == b">" else "utf-32-le", b"S": "utf8"}[kind]
                cells = (body[i : i + size].decode(code, "replace").rstrip("\0") for i in range(0, len(body), size))
                yield "text", "\n".join(cells)


READ = {".png": png, ".webp": webp, ".mp4": mp4, ".glb": glb, ".npz": npz}


def in_the_bytes(ext, b, private):
    """Private words and paths anywhere in a binary file. Short words turn up by chance in packed data."""
    if ext == ".npz":
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            b += b"".join(z.read(f) for f in z.namelist())
    small = b.lower()
    for w in private:
        if len(w) > 4 and any(w.lower().encode(code) in small for code in ("utf8", "utf-16-le", "utf-32-le")):
            yield f"private word {w[0]}..."
    if re.search(rb"/Users/\w|/private/(?:tmp|var)|/home/\w", b):
        yield "home folder"


def unpack(text):
    """Long base64 blocks (pictures or models inside a web page) are cut out of the text and returned decoded."""
    blocks = []

    def cut(m):
        packed = "".join(m[0].split())
        try:
            blocks.append(base64.b64decode(packed + "=" * (-len(packed) % 4)))
        except ValueError:
            return m[0]
        return "<data>" + "\n" * m[0].count("\n")

    # in one piece, or in many lines of 60 letters or more
    return re.sub(r"(?:[A-Za-z0-9+/]{400,}|(?:[A-Za-z0-9+/]{60,}\s+){5,}[A-Za-z0-9+/]*)={0,2}", cut, text), blocks


def inside(b):
    """What a decoded block holds: like the readers above."""
    known = b[:2] == b"\x1f\x8b" or b[:4] == b"glTF"
    if b[:2] == b"\x1f\x8b":  # packed with gzip
        if any(b[4:8]) or b[3]:
            yield "holds a packed block that carries a time or a file name"
        b = gzip.decompress(b)
    if b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n" or b[4:8] == b"ftyp" or b[:4] == b"RIFF":
        yield "holds an embedded picture, film or sound"
    elif not known:  # MP3, WebM, GIF, PDF, ZIP ...
        yield "holds an embedded file that is no 3D model"
    if b[:4] == b"glTF":
        yield from glb(b)
    yield "text", " \n".join(m[0].decode() for m in re.finditer(rb"[\x20-\x7e]{12,}", b))


# ---------------------------------------------------------------- the checks


def about_the_file(rel, b, private):
    """Everything that is wrong with one file, as sentences."""
    name, ext = rel.rsplit("/", 1)[-1], pathlib.PurePosixPath(rel).suffix.lower()
    if b is None:
        yield "is a link or another git repository"
        return
    if (rel.split("/")[0] if "/" in rel else "") not in FOLDERS:
        yield "folder is not on the allow-list"
    if name not in PLAIN_NAMES and ext not in TEXT and ext not in READ:
        yield "file type is not on the allow-list"
        return
    if len(b) > MAX_MB * 1e6:
        yield f"is larger than {MAX_MB} MB"
    for what, hit, _ in scan(rel, private):
        yield f"file name: {what} {hit}"

    if name not in PLAIN_NAMES and ext in READ:
        at, sign = FIRST_BYTES[ext]
        if b[at : at + len(sign)] != sign:
            yield "is not what its name says"
            return
        for found in READ[ext](b):
            if isinstance(found, str):
                yield found
            else:
                yield from (f"inside the file: {what} {hit}" for what, hit, _ in scan(found[1], private))
        yield from (f"inside the file: {what}" for what in in_the_bytes(ext, b, private))
        return

    try:
        text = b.decode("utf8")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:  # UTF-16 can pass as UTF-8, with a zero next to each letter
        yield "is not plain text"
        return
    text, blocks = unpack(text)
    for block in blocks:
        for found in inside(block):
            if isinstance(found, str):
                yield found
            else:
                yield from (f"inside a packed block: {what} {hit}" for what, hit, _ in scan(found[1], private))
    for what, hit, line in scan(text, private):
        if what == "private word" or rel not in SELF:
            yield f"line {line}: {what} {hit}"


def about_a_person(role, line, private):
    """Who and where also become public. The address must be a no-reply one or end with .invalid."""
    name, mail, zone = re.fullmatch(r"(.*) <(.*)> \d+ ([+-]\d{4})", line).groups()
    if not mail.endswith(("@users.noreply.github.com", ".invalid")):
        yield f"{role}: use a no-reply address"
    if zone != "+0000":
        yield f"{role}: the time zone tells the region, commit with TZ=UTC"
    yield from (f"{role}: {what} {hit}" for what, hit, _ in scan(f"{name} {mail.replace('@', ' ')}", private))


def about_the_commit(message, private):
    for who in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        yield from about_a_person(who, git("var", who).decode().strip(), private)
    text = message.read_text(encoding="utf8").split("\n# ------------------------ >8 ------------------------\n")[0]
    lines = text.split("\n")
    for what, hit, line in scan(text, private):
        # git writes a date into its own line "# Date: ...". All other lines with # can stay in the message
        if what == "private word" or not re.match(r"# *(?:Date|Author|Committer): ", lines[line - 1]):
            yield f"commit message, line {line}: {what} {hit}"


def about_the_push(address, refs, private):
    """Every commit and tag that is new for the other side, and each file they bring, also one that is gone again."""
    # git's own notes about the other side, like origin/main, are no proof: they stay when origin gets a new address
    there = [line.split()[0] for line in git("ls-remote", address).decode().splitlines()]
    seen = set()
    for line in refs:
        new, ref, _ = line.split()[-3:]  # the local name in front of them can hold spaces
        if not new.strip("0"):  # this only deletes a branch over there
            continue
        yield from (f"{ref}: {what} {hit}" for what, hit, _ in scan(ref, private))
        todo = []
        while git("cat-file", "-t", new) == b"tag\n":  # a tag can point to another tag
            todo.append(new)
            new = git("cat-file", "tag", new).decode("utf8", "replace").split()[1]
        if git("cat-file", "-t", new) != b"commit\n":
            yield f"{ref}: points to a single file or folder, not to a commit"
            continue
        for sha in todo + git("rev-list", "--ignore-missing", new, "--not", *there).decode().split():
            kind = git("cat-file", "-t", sha).decode().strip()
            head, _, text = git("cat-file", kind, sha).decode("utf8", "replace").partition("\n\n")
            for role, person in re.findall(r"^(author|committer|tagger) (.*)$", head, re.M):
                yield from about_a_person(f"{kind} {sha[:7]}, {role}", person, private)
            yield from (f"{kind} {sha[:7]}, message: {what} {hit}" for what, hit, _ in scan(text, private))
            if kind == "tag":
                continue
            how = ["-r", "-m", "--root", "--no-commit-id", "--no-renames", "--diff-filter=d", "-z"]
            parts = git("diff-tree", *how, sha).decode().split("\0")
            for (_, mode, _, blob, _), name in zip(map(str.split, parts[::2]), parts[1::2]):
                if (name, blob) not in seen:
                    seen.add((name, blob))
                    b = None if mode in ("120000", "160000") else git("cat-file", "blob", blob)
                    yield from (f"{sha[:7]} {name}  {what}" for what in about_the_file(name, b, private))
    yield from not_let_in(name for name, _ in seen)


def main():
    private = words()
    if "--message" in sys.argv:
        bad = list(about_the_commit(pathlib.Path(sys.argv[-1]), private))
        checked = "commit message and author checked"
    elif "--push" in sys.argv:
        bad = list(about_the_push(sys.argv[-1], sys.stdin, private))
        checked = "everything that is about to leave checked"
    else:
        staged, bad = "--staged" in sys.argv, []
        todo = sorted(files(staged))
        for p in todo:
            rel = p.relative_to(ROOT).as_posix()
            bad += [f"{rel}  {what}" for what in about_the_file(rel, content(p, staged), private)]
        bad += not_let_in(p.relative_to(ROOT).as_posix() for p in todo)
        checked = f"{len(todo)} files checked"
        look = [p.relative_to(ROOT).as_posix() for p in todo if staged and p.suffix.lower() in READ]
        if look:
            print("Only you can see what these show, so look at each one now: " + ", ".join(look))
        if not staged and (ROOT / ".git").exists():
            hook = ROOT / git("rev-parse", "--git-path", "hooks/pre-push").decode().strip()
            if not hook.exists() or b"privacy_check.py" not in hook.read_bytes():  # another tool can have its own
                bad.append("The hooks are not switched on here, so no commit is checked: cp tools/hooks/* .git/hooks/")
                bad.append("If they are in there already, git looks elsewhere: git config core.hooksPath .git/hooks")
    if not private:
        bad.append(
            "No words in ../.private-words (one per line, see the top of this script), so names were NOT checked."
        )
    print("\n".join([*bad, f"{checked}, {len(bad)} finding(s)"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
