"""Find or download ESC-50 and read its metadata."""
import csv
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
REPO_ROOT = Path(__file__).resolve().parent.parent


def default_cache_dir():
    """Where ESC-50 is kept if no path is given: ~/.mixgen/ESC-50 (works on Windows, Mac, Linux)."""
    return Path(os.environ.get("MIXGEN_CACHE", Path.home() / ".mixgen")) / "ESC-50"


def is_esc50(path):
    p = Path(path)
    return (p / "meta" / "esc50.csv").is_file() and (p / "audio").is_dir()


def find_esc50(path=None):
    """Return the first valid ESC-50 folder: given path, $MIXGEN_ESC50, ./ESC-50 in the repo, or the cache."""
    candidates = [path, os.environ.get("MIXGEN_ESC50"), REPO_ROOT / "ESC-50", default_cache_dir()]
    for c in candidates:
        if c and is_esc50(c):
            return Path(c)
    return None


def download_esc50(dest=None, progress=None):
    """Download ESC-50 (~600 MB zip) from GitHub and unpack it to dest (default: the cache)."""
    dest = Path(dest) if dest else default_cache_dir()
    if is_esc50(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="esc50_"))
    zpath = tmp / "esc50.zip"
    try:
        with urllib.request.urlopen(ESC50_ZIP_URL, timeout=60) as r, open(zpath, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        src = next(p for p in tmp.iterdir() if p.is_dir() and is_esc50(p))
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest


def read_meta(root):
    with open(Path(root) / "meta" / "esc50.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
