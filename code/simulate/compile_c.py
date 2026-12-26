"""Compiles one C file into a library on this computer, if that is necessary. Not a script, the two engines in C use it.

Works on macOS and Linux with any C compiler. Another compiler can be chosen with the environment variable CC. The
library lands in a folder build/ next to the C file. Git ignores this folder, so the library never gets into the
repository.
"""

import os
import platform
import shutil
import subprocess
from pathlib import Path


def compiled(source, tag="", include=None, force=False):
    """path of the library made from the C file source. tag: what else must fit, for example a version number"""
    system = platform.system()
    if system == "Windows":
        raise SystemExit("This was made for macOS and Linux. On Windows use the Linux subsystem.")
    # one file per system, so that a shared folder never serves the wrong one
    name = "-".join(filter(None, [source.stem, system, platform.machine(), tag])).lower()
    library = source.parent / "build" / f"{name}.{'dylib' if system == 'Darwin' else 'so'}"
    if not force and library.exists() and library.stat().st_mtime >= source.stat().st_mtime:
        return library
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not compiler:
        raise SystemExit("No C compiler found. On a Mac run: xcode-select --install. On Linux install gcc or clang.")
    library.parent.mkdir(exist_ok=True)
    # several processes may compile at the same time: each writes its own file, then puts it in place
    unfinished = library.with_suffix(f".{os.getpid()}.unfinished")
    command = [compiler, "-O2", "-Wall", "-shared", "-fPIC", str(source), "-o", str(unfinished)]
    if include:
        command.append(f"-I{Path(include)}")
    if system == "Darwin":
        command.append("-Wl,-undefined,dynamic_lookup")  # missing functions are looked up when the library is loaded
    subprocess.run([*command, "-lm"], check=True)
    unfinished.replace(library)
    return library
