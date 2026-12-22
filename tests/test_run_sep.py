"""Tests for scripts/run_sep.py that need no GPU and no model.

    python tests/test_run_sep.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_sep as rs  # noqa: E402

DATA = ROOT / "data" / "esc50_v1"


def test_select():
    rows = rs.read_meta(DATA)
    assert len(rows) == 100
    assert [r["mix_id"] for r in rs.select(rows, ids=["mix_002", "mix_001"])] == ["mix_001", "mix_002"]
    assert len(rs.select(rows, limit=3)) == 3
    try:
        rs.select(rows, ids=["mix_999"])
        raise AssertionError("unknown id accepted")
    except SystemExit:
        pass


def test_write_and_validate():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "mix_001" / "steps10_seed0.wav"
        n = 80000
        for length in (81920, 79000, n):          # vocoder output is usually longer than the input
            y = 0.5 * np.sin(np.arange(length) / 10.0)
            assert rs.write_wav(p, y, n) is False
            assert rs.valid_output(p, n)
            assert sf.info(str(p)).frames == n
        assert rs.write_wav(p, np.full(n, 1.5), n) is True   # clipped is reported
        x, sr = sf.read(str(p))
        assert sr == 16000 and np.max(np.abs(x)) <= 1.0
        assert not rs.valid_output(p, n + 1)
        assert not rs.valid_output(Path(d) / "missing.wav", n)
        assert not list(Path(d).rglob("*.part.wav"))


def test_plan_and_resume():
    rows = rs.select(rs.read_meta(DATA), ids=["mix_001", "mix_002"])
    with tempfile.TemporaryDirectory() as d:
        jobs, done = rs.plan(rows, DATA, d, [10, 50], [0, 1])
        assert len(jobs) == 8 and done == 0
        assert [(j["steps"], j["row"]["mix_id"], j["seed"]) for j in jobs[:4]] == \
               [(10, "mix_001", 0), (10, "mix_001", 1), (10, "mix_002", 0), (10, "mix_002", 1)]
        n = jobs[0]["n"]
        rs.write_wav(rs.out_file(d, "mix_001", 10, 0), np.zeros(n), n)
        jobs, done = rs.plan(rows, DATA, d, [10, 50], [0, 1])
        assert done == 1 and jobs[0]["done"] and not jobs[1]["done"]


def test_runs_csv():
    with tempfile.TemporaryDirectory() as d:
        rs.append_run(d, dict(mix_id="mix_001", steps=10, seed=0, status="ok"))
        rs.append_run(d, dict(mix_id="mix_001", steps=20, seed=0, status="ok"))
        lines = (Path(d) / "runs.csv").read_text(encoding="utf-8").splitlines()
        assert lines[0].split(",") == rs.RUN_FIELDS and len(lines) == 3


def test_dry_run():
    with tempfile.TemporaryDirectory() as d:
        assert rs.main(["--dry-run", "--outputs", d, "--limit", "2", "--steps", "10", "20"]) == 0
        assert not list(Path(d).iterdir())    # a dry run writes nothing


def test_convergence_plan():
    rows = rs.select(rs.read_meta(DATA), ids=["mix_001"])
    with tempfile.TemporaryDirectory() as d:
        n = sf.info(str(DATA / "mixtures" / "mix_001" / "mix.wav")).frames
        rs.write_wav(rs.out_file(d, "mix_001", 10, 0), np.zeros(n), n)
        assert rs.plan(rows, DATA, d, [10], [0])[1] == 1                    # done without --convergence
        assert rs.plan(rows, DATA, d, [10], [0], convergence=True)[1] == 0  # not done: no convergence row
        rs.append_convergence(d, dict(mix_id="mix_001", steps=10, seed=0, d50=0.5, d75=0.2, d90=0.1, curve="1;0.5"))
        assert rs.plan(rows, DATA, d, [10], [0], convergence=True)[1] == 1


def test_convergence_from():
    try:
        import torch
    except ImportError:
        print("  (torch not installed: skipped)")
        return
    final = torch.ones(1, 8, 4, 4)
    preds = [final * (1 + 1.0 / (k + 1)) for k in range(20)]   # approaches the final latent
    c = rs.convergence_from(preds, final)
    assert c["d50"] > c["d75"] > c["d90"] > 0
    assert abs(c["d50"] - 1 / 10) < 1e-6 and len(c["curve"].split(";")) == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
