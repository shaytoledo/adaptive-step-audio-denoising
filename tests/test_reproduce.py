"""Check that the builder still reproduces dataset esc50_v1 byte for byte.

Run from the repo root after changing anything in mixgen/:
    python tests/test_reproduce.py            (needs ESC-50; found or downloaded like the CLI)
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixgen.builder import build, content_hash          # noqa: E402
from mixgen.cli import _esc50                            # noqa: E402
from mixgen.config import load_config                    # noqa: E402

REPO = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    cfg = load_config(REPO / "configs/datasets/esc50_v1.yaml")
    expected = json.load(open(REPO / "data/esc50_v1/manifest.json", encoding="utf-8"))["content_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        got = content_hash(build(cfg, _esc50(None), tmp))
    ok = got == expected
    print("PASS: esc50_v1 reproduced exactly" if ok else f"FAIL: hash {got[:12]} != expected {expected[:12]}")
    sys.exit(0 if ok else 1)
