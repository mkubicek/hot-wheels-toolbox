"""Starts the app for a test, on a free port that only this computer can reach. Used by the two tests in this folder."""

import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def running_server(guide, data):
    """Gives the port and the access key. The photos of the test go into the folder `data`, the output into server.log."""
    port = free_port()
    data.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(SERVER), "--guide", str(guide), "--data", str(data), "--items", "A,B", "--verbose"]
    command += ["--address", "127.0.0.1", "--port", str(port)]
    with open(data / "server.log", "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
    try:
        for _ in range(240):
            time.sleep(0.25)
            if process.poll() is not None:
                sys.exit(f"The server stopped at once. It said:\n{(data / 'server.log').read_text()}")
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
        yield port, (data / "private" / "key.txt").read_text().strip()
    finally:
        process.terminate()
        process.wait(20)
