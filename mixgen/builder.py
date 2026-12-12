"""Build a mixture dataset from a config.

Algorithm (per ESC-50 fold):
  1. targets cycle through the categories so every category is the target about equally often;
  2. each mixture gets a TIR, either from a fixed list spread evenly ("levels") or drawn uniformly ("range");
  3. the interferer is a random other category (excluded pairs skipped), from the same fold;
  4. the interferer is scaled so the target-to-interferer ratio, measured on active frames only, equals the TIR;
  5. the mixture is normalized to `peak`, and the same gain is applied to gt1/gt2, so mix = gt1 + gt2.
Both clips come from the same fold and every clip is used once, so splitting by fold keeps sources disjoint.
"""
import csv
import getpass
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__
from .audio import HOP, active_mask, active_rms, load_resampled, overlap_ratio
from .config import config_hash, resolve_categories, save_config, validate
from .esc50 import REPO_ROOT, read_meta

COLUMNS = ["mix_id", "target_class", "interferer_class", "target_clip", "interferer_clip", "tir_db",
           "prompt_target", "prompt_interferer", "split", "fold", "target_active_s",
           "interferer_active_s", "overlap_ratio", "norm_gain"]


class BuildError(RuntimeError):
    pass


def _excluded(a, b, pairs):
    return any({a, b} == set(p) for p in pairs)


def _git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def content_hash(dataset_dir):
    """SHA-256 over metadata.csv and every wav, in a fixed order: same hash = same dataset."""
    d = Path(dataset_dir)
    h = hashlib.sha256()
    files = [d / "metadata.csv"] + sorted((d / "mixtures").rglob("*.wav"))
    for f in files:
        h.update(f.relative_to(d).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def build(cfg, esc50_root, out_root="data", limit=None, overwrite=False, progress=None):
    """Build the dataset described by cfg. limit=N builds only the first N mixtures (preview).
    progress(stage:str, done:int, total:int) is called as work proceeds."""
    resolve_categories(cfg)
    validate(cfg)
    say = progress or (lambda *a: None)
    sr = int(cfg["sample_rate"])
    rng = np.random.default_rng(cfg["seed"])
    cats = list(cfg["categories"])
    thr = cfg["active_threshold_db"]
    excl = cfg.get("exclude_pairs") or []
    folds = set(cfg["folds"])
    n_per_fold = int(cfg["mixtures_per_fold"])
    tir_cfg = cfg["tir"]
    min_overlap = float(cfg.get("min_overlap") or 0)
    vfolds = set(cfg.get("validation_folds") or [])

    out_dir = Path(out_root) / cfg["name"]
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise BuildError(f"{out_dir} already exists. Choose another name, or allow overwrite.")
        shutil.rmtree(out_dir)
    (out_dir / "mixtures").mkdir(parents=True, exist_ok=True)
    try:
        return _build(cfg, esc50_root, out_dir, limit, say, sr, rng, cats, thr, excl, folds,
                      n_per_fold, tir_cfg, min_overlap, vfolds)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)   # never leave a half-built dataset behind
        raise


def _build(cfg, esc50_root, out_dir, limit, say, sr, rng, cats, thr, excl, folds,
           n_per_fold, tir_cfg, min_overlap, vfolds):

    # 1. load every candidate clip once and measure how much of it is actual sound
    rows = [r for r in read_meta(esc50_root) if r["category"] in cfg["categories"]]
    info = {}
    for k, r in enumerate(rows):
        x = load_resampled(Path(esc50_root) / "audio" / r["filename"], sr)
        fm, sm = active_mask(x, sr, thr)
        info[r["filename"]] = dict(x=x, fm=fm, sm=sm, active_s=fm.sum() * HOP, fold=int(r["fold"]), cat=r["category"])
        say("loading ESC-50 clips", k + 1, len(rows))
    pool = {(f, c): [fn for fn, v in info.items() if v["fold"] == f and v["cat"] == c and v["active_s"] >= cfg["min_active_s"]]
            for f in range(1, 6) for c in cats}
    for k in pool:
        rng.shuffle(pool[k])

    # 2. capacity check before mixing, so a too-large request fails early with a clear message
    for fold in sorted(folds):
        avail = {c: len(pool[(fold, c)]) for c in cats}
        need = {c: 0 for c in cats}
        for i in range(n_per_fold):
            need[cats[(i + fold * 5) % len(cats)]] += 1
        short = [c for c in cats if need[c] > avail[c]]
        if short or 2 * n_per_fold > sum(avail.values()):
            cap = sum(avail.values()) // 2
            raise BuildError(f"fold {fold} has too few usable clips for {n_per_fold} mixtures "
                             f"(short: {', '.join(short) or 'interferers'}; about {cap} fit). "
                             f"Lower mixtures_per_fold, add categories, or lower min_active_s.")

    total = len(folds) * n_per_fold if limit is None else min(limit, len(folds) * n_per_fold)
    out_rows, idx = [], 0
    for fold in range(1, 6):
        if fold not in folds:
            continue
        targets = [cats[(i + fold * 5) % len(cats)] for i in range(n_per_fold)]
        if tir_cfg["mode"] == "levels":
            lv = tir_cfg["levels"]
            tirs = [lv[i % len(lv)] for i in range(n_per_fold)]
            rng.shuffle(tirs)
        else:
            lo, hi = tir_cfg["range"]
            tirs = [round(float(v), 1) for v in rng.uniform(lo, hi, n_per_fold)]

        for k, (tcat, tir) in enumerate(zip(targets, tirs)):
            if limit is not None and idx >= limit:
                break
            if not pool[(fold, tcat)]:
                raise BuildError(f"ran out of '{tcat}' clips in fold {fold}. "
                                 f"Lower mixtures_per_fold, add categories, or lower min_active_s.")
            # clips still needed as targets later in this fold are reserved, so they are not used up as interferers
            need = {c: targets[k + 1:].count(c) for c in cats}
            choices = [c for c in cats if c != tcat and len(pool[(fold, c)]) > need[c] and not _excluded(tcat, c, excl)]
            if not choices:
                raise BuildError(f"no interferer category left for '{tcat}' in fold {fold}. "
                                 f"Lower mixtures_per_fold or remove excluded pairs.")
            icat = choices[rng.integers(len(choices))]
            tfn = pool[(fold, tcat)].pop()
            T = info[tfn]

            if min_overlap <= 0:
                ifn = pool[(fold, icat)].pop()
            else:  # find an interferer clip whose sound overlaps the target enough
                order = [icat] + [choices[j] for j in rng.permutation(len(choices)) if choices[j] != icat]
                ifn = None
                for c in order:
                    for cand in pool[(fold, c)]:
                        if overlap_ratio(T["fm"], info[cand]["fm"]) >= min_overlap:
                            ifn, icat = cand, c
                            break
                    if ifn:
                        break
                if ifn is None:
                    raise BuildError(f"no interferer with overlap >= {min_overlap} for {tfn} (fold {fold}). "
                                     f"Lower min_overlap.")
                pool[(fold, icat)].remove(ifn)
            I = info[ifn]

            n = min(len(T["x"]), len(I["x"]))
            t, i = T["x"][:n], I["x"][:n]
            g = active_rms(t, T["sm"][:n]) / (active_rms(i, I["sm"][:n]) * 10 ** (tir / 20))
            i = g * i
            mix = t + i
            norm = cfg["peak"] / np.max(np.abs(mix))
            t, i = t * norm, i * norm
            mix = t + i
            ov = overlap_ratio(T["fm"], I["fm"])

            idx += 1
            mid = f"mix_{idx:03d}"
            d = out_dir / "mixtures" / mid
            d.mkdir(parents=True, exist_ok=True)
            for name, sig in (("mix", mix), ("gt1", t), ("gt2", i)):
                sf.write(str(d / f"{name}.wav"), sig.astype(np.float32), sr, subtype="PCM_16")
            out_rows.append(dict(
                mix_id=mid, target_class=tcat, interferer_class=icat, target_clip=tfn, interferer_clip=ifn,
                tir_db=tir, prompt_target=cfg["categories"][tcat], prompt_interferer=cfg["categories"][icat],
                split=("validation" if fold in vfolds else "test") if vfolds else "", fold=fold,
                target_active_s=round(T["active_s"], 2), interferer_active_s=round(I["active_s"], 2),
                overlap_ratio=round(ov, 3), norm_gain=round(float(norm), 4)))
            say("mixing", idx, total)

    with open(out_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(out_rows)
    save_config(cfg, out_dir / "config.yaml")
    manifest = {
        "name": cfg["name"],
        "mixtures": len(out_rows),
        "preview": limit is not None,
        "config_hash": config_hash(cfg),
        "content_sha256": content_hash(out_dir),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "created_by": getpass.getuser(),
        "platform": platform.platform(),
        "mixgen_version": __version__,
        "git_commit": _git_commit(),
        "source": "ESC-50 (CC BY-NC 3.0)",
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_dir
