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
import os
import pickle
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
from .audio import FRAME, HOP, active_mask, active_rms, load_resampled, overlap_ratio
from .config import config_hash, resolve_categories, save_config, validate
from .esc50 import REPO_ROOT, default_cache_dir, read_meta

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


# ---------------------------------------------------------------- activity cache
# Measuring how much of each clip is sound needs the audio, which is slow (~500 clips).
# The result is kept in memory and on disk (~/.mixgen/activity_<sr>_<thr>.pkl), so after the
# first run, planning and capacity checks take a fraction of a second.
_ACT = {}


def _cache_file(sr, thr):
    return default_cache_dir().parent / f"activity_{sr}_{thr}.pkl"


def _load_activity(esc50_root, rows, sr, thr, say):
    key = (sr, thr)
    mem = _ACT.setdefault(key, None)
    if mem is None:
        mem = {}
        try:
            with open(_cache_file(sr, thr), "rb") as f:
                mem = pickle.load(f)
        except Exception:
            mem = {}
        _ACT[key] = mem
    todo = []
    for r in rows:
        path = Path(esc50_root) / "audio" / r["filename"]
        size = path.stat().st_size
        hit = mem.get(r["filename"])
        if not hit or hit["size"] != size:
            todo.append((r["filename"], path, size))
    for k, (fn, path, size) in enumerate(todo):
        x = load_resampled(path, sr)
        fm, _ = active_mask(x, sr, thr)
        mem[fn] = {"size": size, "fm": fm, "n": len(x)}
        say("measuring ESC-50 clips (first time only)", k + 1, len(todo))
    if todo:
        try:
            _cache_file(sr, thr).parent.mkdir(parents=True, exist_ok=True)
            tmp = str(_cache_file(sr, thr)) + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(mem, f)
            os.replace(tmp, _cache_file(sr, thr))
        except Exception:
            pass
    return mem


def _sample_mask(fm, n, sr):
    """Per-sample mask, identical to the one active_mask() returns."""
    f, h = int(FRAME * sr), int(HOP * sr)
    sm = np.zeros(n, bool)
    for i in np.flatnonzero(fm):
        sm[i * h:i * h + f] = True
    return sm


# ---------------------------------------------------------------- planning
class _Short(Exception):
    def __init__(self, fold, what):
        self.fold, self.what = fold, what


def _settings(cfg):
    return dict(cats=list(cfg["categories"]), excl=cfg.get("exclude_pairs") or [], folds=set(cfg["folds"]),
                n=int(cfg["mixtures_per_fold"]), tir=cfg["tir"], min_overlap=float(cfg.get("min_overlap") or 0))


def _pools(cfg, info, rng, cats):
    pool = {(f, c): [fn for fn, v in info.items() if v["fold"] == f and v["cat"] == c and v["active_s"] >= cfg["min_active_s"]]
            for f in range(1, 6) for c in cats}
    for k in pool:
        rng.shuffle(pool[k])
    return pool


def _plan(cfg, info, n_per_fold, limit=None):
    """Choose every (target clip, interferer clip, TIR) without touching audio.
    Uses the random generator in exactly the same order as the original builder,
    so existing configs still produce byte-identical datasets."""
    S = _settings(cfg)
    cats, excl, folds, tir_cfg, min_overlap = S["cats"], S["excl"], S["folds"], S["tir"], S["min_overlap"]
    rng = np.random.default_rng(cfg["seed"])
    pool = _pools(cfg, info, rng, cats)

    for fold in sorted(folds):                      # quick count check first
        need = {c: 0 for c in cats}
        for i in range(n_per_fold):
            need[cats[(i + fold * 5) % len(cats)]] += 1
        short = {c: (need[c], len(pool[(fold, c)])) for c in cats if need[c] > len(pool[(fold, c)])}
        if short:
            raise _Short(fold, "; ".join(f"'{c}' is the target {nd} times but has only {av} usable clips"
                                         for c, (nd, av) in short.items()))
        if 2 * n_per_fold > sum(len(pool[(fold, c)]) for c in cats):
            raise _Short(fold, f"{2 * n_per_fold} clips needed, {sum(len(pool[(fold, c)]) for c in cats)} usable")

    plan, idx = [], 0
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
                raise _Short(fold, f"no '{tcat}' clips left for its turn as target")
            # clips still needed as targets later in this fold are reserved, so they are not used up as interferers
            need = {c: targets[k + 1:].count(c) for c in cats}
            choices = [c for c in cats if c != tcat and len(pool[(fold, c)]) > need[c] and not _excluded(tcat, c, excl)]
            if not choices:
                raise _Short(fold, f"no interferer left for '{tcat}' (other categories' clips are used up"
                                   f"{' or excluded' if excl else ''})")
            icat = choices[rng.integers(len(choices))]
            tfn = pool[(fold, tcat)].pop()
            if min_overlap <= 0:
                ifn = pool[(fold, icat)].pop()
            else:  # find an interferer clip whose sound overlaps the target enough
                order = [icat] + [choices[j] for j in rng.permutation(len(choices)) if choices[j] != icat]
                ifn = None
                for c in order:
                    for cand in pool[(fold, c)]:
                        if overlap_ratio(info[tfn]["fm"], info[cand]["fm"]) >= min_overlap:
                            ifn, icat = cand, c
                            break
                    if ifn:
                        break
                if ifn is None:
                    raise _Short(fold, f"no interferer overlaps '{tfn}' by at least {min_overlap:g}")
                pool[(fold, icat)].remove(ifn)
            plan.append((fold, tcat, tfn, icat, ifn, tir))
            idx += 1
    return plan


def _max_fit(cfg, info, upto):
    """Largest mixtures_per_fold (< upto) that can be planned with these settings."""
    for n in range(upto - 1, 0, -1):
        try:
            _plan(cfg, info, n)
            return n
        except _Short:
            continue
    return 0


def _info(cfg, esc50_root, say):
    rows = [r for r in read_meta(esc50_root) if r["category"] in cfg["categories"]]
    sr, thr = int(cfg["sample_rate"]), cfg["active_threshold_db"]
    act = _load_activity(esc50_root, rows, sr, thr, say)
    return {r["filename"]: dict(fm=act[r["filename"]]["fm"], n=act[r["filename"]]["n"],
                                active_s=act[r["filename"]]["fm"].sum() * HOP, fold=int(r["fold"]), cat=r["category"])
            for r in rows}


def check(cfg, esc50_root, progress=None):
    """Check that the dataset fits, without building it. Returns a short report string;
    raises BuildError with what is missing and how many mixtures per fold would fit."""
    resolve_categories(cfg)
    validate(cfg)
    info = _info(cfg, esc50_root, progress or (lambda *a: None))
    n = int(cfg["mixtures_per_fold"])
    try:
        _plan(cfg, info, n)
    except _Short as e:
        fit = _max_fit(cfg, info, n)
        total_txt = f" ({fit * len(cfg['folds'])} in total)" if fit else ""
        raise BuildError(
            f"Not enough clips for {n} mixtures per fold: fold {e.fold}: {e.what}. "
            f"With these settings up to {fit} mixtures per fold fit"
            f"{total_txt}. "
            f"To fit more: add categories, lower min_active_s (short sounds like glass_breaking or sneezing "
            f"often have under 1 s of sound), or remove excluded pairs / min_overlap.") from None
    usable = {c: sum(1 for v in info.values() if v["cat"] == c and v["active_s"] >= cfg["min_active_s"]
                     and v["fold"] in cfg["folds"]) for c in cfg["categories"]}
    low = [f"{c} ({k})" for c, k in sorted(usable.items(), key=lambda t: t[1]) if k < 4 * len(cfg["folds"])]
    return (f"Fits: {n * len(cfg['folds'])} mixtures." +
            (f" Categories with fewer usable clips: {', '.join(low)}." if low else ""))


# ---------------------------------------------------------------- building
def build(cfg, esc50_root, out_root="data", limit=None, overwrite=False, progress=None):
    """Build the dataset described by cfg. limit=N builds only the first N mixtures (preview).
    progress(stage:str, done:int, total:int) is called as work proceeds.
    Everything is planned and checked before any file is written."""
    resolve_categories(cfg)
    validate(cfg)
    say = progress or (lambda *a: None)
    out_dir = Path(out_root) / cfg["name"]
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise BuildError(f"{out_dir} already exists. Choose another name, or allow overwrite.")

    check(cfg, esc50_root, say)                     # fails here, before writing anything, if it doesn't fit
    info = _info(cfg, esc50_root, say)
    plan = _plan(cfg, info, int(cfg["mixtures_per_fold"]), limit)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "mixtures").mkdir(parents=True, exist_ok=True)
    try:
        return _render(cfg, esc50_root, out_dir, plan, info, limit, say)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)   # never leave a half-built dataset behind
        raise


def _render(cfg, esc50_root, out_dir, plan, info, limit, say):
    sr = int(cfg["sample_rate"])
    vfolds = set(cfg.get("validation_folds") or [])
    out_rows = []
    for idx, (fold, tcat, tfn, icat, ifn, tir) in enumerate(plan, start=1):
        T, I = info[tfn], info[ifn]
        tx = load_resampled(Path(esc50_root) / "audio" / tfn, sr)
        ix = load_resampled(Path(esc50_root) / "audio" / ifn, sr)
        tsm, ism = _sample_mask(T["fm"], len(tx), sr), _sample_mask(I["fm"], len(ix), sr)
        n = min(len(tx), len(ix))
        t, i = tx[:n], ix[:n]
        g = active_rms(t, tsm[:n]) / (active_rms(i, ism[:n]) * 10 ** (tir / 20))
        i = g * i
        mix = t + i
        norm = cfg["peak"] / np.max(np.abs(mix))
        t, i = t * norm, i * norm
        mix = t + i
        ov = overlap_ratio(T["fm"], I["fm"])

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
        say("mixing", idx, len(plan))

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
