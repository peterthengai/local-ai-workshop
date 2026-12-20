"""Local resource probes, model acquisition and checksums."""

import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import ssl
import subprocess
import tempfile
import urllib.parse
import urllib.request

from .runtime import environment, executable, gguf


def memory_gib():
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("rest", ctypes.c_uint64 * 6),
            ]

        stats = Status()
        stats.size = ctypes.sizeof(stats)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stats)):
            return round(stats.total / (1 << 30), 1)
    elif hasattr(os, "sysconf"):
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30), 1)
        except (ValueError, OSError):
            pass
    return None


def doctor(server=None):
    cores = os.cpu_count() or 1
    result = dict(
        os=platform.system(),
        arch=platform.machine(),
        logical_cpus=cores,
        ram_gib=memory_gib(),
        free_disk_gib=round(shutil.disk_usage(".").free / (1 << 30), 1),
        initial_threads=min(8, cores),
    )
    if server:
        proc = subprocess.run(
            [str(executable(server)), "--list-devices"],
            capture_output=True,
            env=environment(),
            timeout=30,
            check=True,
        )
        devices = re.findall(rb"(?im)^\s*([a-z][\w.-]*\d+):", proc.stdout + b"\n" + proc.stderr)
        result["devices"] = ["cpu"] + sorted({dev.decode("ascii") for dev in devices})
    return result


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if not re.fullmatch("[a-fA-F0-9]{64}", expected) or digest(gguf(path)) != expected.lower():
        raise ValueError("Model checksum mismatch")


def check_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("Use HTTPS without embedded credentials")


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, path, expected, limit):
    check_url(url)
    if not re.fullmatch("[a-fA-F0-9]{64}", expected):
        raise ValueError("Supply the published SHA-256 checksum")
    target = Path(path).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError("Destination already exists")
    opener = urllib.request.build_opener(
        HTTPSRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context())
    )
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        tmp = Path(td) / "download"
        with opener.open(url, timeout=60) as response, tmp.open("xb") as stream:
            size = 0
            for block in iter(lambda: response.read(1 << 20), b""):
                size += len(block)
                if size > limit:
                    raise ValueError("File exceeds size limit")
                stream.write(block)
        verify(tmp, expected)
        os.link(tmp, target)  # Atomic, no overwrite even if another process won the race.
    return {"verified": True, "bytes": size}
