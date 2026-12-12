"""Dataset configuration: defaults, loading/saving YAML, and validation.

A config file is the full "recipe" of a dataset: anyone with the same config
(and the same ESC-50 copy) gets byte-identical mixtures.
"""
import copy
import hashlib
import json
from pathlib import Path

import yaml

# All 50 ESC-50 categories with a default text prompt for ZeroSep.
# Prompts are full phrases because AudioLDM was trained on captions.
ESC50_PROMPTS = {
    "airplane": "An airplane flying overhead",
    "breathing": "A person breathing",
    "brushing_teeth": "Someone brushing their teeth",
    "can_opening": "A can being opened",
    "car_horn": "A car horn honking",
    "cat": "A cat meowing",
    "chainsaw": "A chainsaw cutting",
    "chirping_birds": "Birds chirping",
    "church_bells": "Church bells ringing",
    "clapping": "People clapping",
    "clock_alarm": "An alarm clock ringing",
    "clock_tick": "A clock ticking",
    "coughing": "A person coughing",
    "cow": "A cow mooing",
    "crackling_fire": "A fire crackling",
    "crickets": "Crickets chirping",
    "crow": "A crow cawing",
    "crying_baby": "A baby crying",
    "dog": "A dog barking",
    "door_wood_creaks": "A wooden door creaking",
    "door_wood_knock": "Knocking on a wooden door",
    "drinking_sipping": "A person sipping a drink",
    "engine": "An engine running",
    "fireworks": "Fireworks exploding",
    "footsteps": "Footsteps walking",
    "frog": "A frog croaking",
    "glass_breaking": "Glass breaking",
    "hand_saw": "A hand saw cutting wood",
    "helicopter": "A helicopter flying",
    "hen": "A hen clucking",
    "insects": "Insects buzzing",
    "keyboard_typing": "Typing on a keyboard",
    "laughing": "People laughing",
    "mouse_click": "A computer mouse clicking",
    "pig": "A pig oinking",
    "pouring_water": "Water being poured",
    "rain": "Rain falling",
    "rooster": "A rooster crowing",
    "sea_waves": "Sea waves crashing",
    "sheep": "A sheep bleating",
    "siren": "A siren wailing",
    "sneezing": "A person sneezing",
    "snoring": "A person snoring",
    "thunderstorm": "Thunder during a storm",
    "toilet_flush": "A toilet flushing",
    "train": "A train passing",
    "vacuum_cleaner": "A vacuum cleaner running",
    "washing_machine": "A washing machine running",
    "water_drops": "Water dripping",
    "wind": "Wind blowing",
}
ESC50_CATEGORIES = sorted(ESC50_PROMPTS)

# The 12 categories used for dataset v1.
V1_CATEGORIES = ["dog", "rooster", "cat", "crying_baby", "laughing", "church_bells",
                 "clock_alarm", "siren", "car_horn", "chirping_birds", "rain", "engine"]

DEFAULTS = {
    "name": "esc50_v1",
    "seed": 2026,
    "sample_rate": 16000,
    "folds": [1, 2, 3, 4, 5],          # ESC-50 folds to build from
    "mixtures_per_fold": 20,
    "tir": {
        "mode": "levels",              # "levels": fixed values spread evenly; "range": random uniform per mixture
        "levels": [-5, 0, 5],          # dB, used when mode == "levels" (a single value = same level for all)
        "range": [-10, 5],             # dB [min, max], used when mode == "range"
    },
    "peak": 0.9,                       # mixture peak after normalization
    "min_active_s": 1.0,               # skip clips with less sound than this
    "active_threshold_db": 35,         # frames within this many dB of the loudest frame count as sound
    "min_overlap": 0.0,                # minimum share of the target's sound that overlaps the interferer
    "exclude_pairs": [],               # e.g. [["rain", "sea_waves"]] - never mix these two (either order)
    "validation_folds": [],            # folds marked "validation" in metadata.csv; others "test". Empty = leave blank
    "category_selection": {
        "mode": "manual",              # "manual": use `categories` as listed; "random": draw `count` categories
        "count": 12,                   # random: how many categories to draw from the 50
        "seed": 0,                     # random: which draw (same seed = same categories)
    },
    "categories": {c: ESC50_PROMPTS[c] for c in V1_CATEGORIES},
}


class ConfigError(ValueError):
    pass


def default_config():
    return copy.deepcopy(DEFAULTS)


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "categories":
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def draw_categories(count, seed):
    """The categories picked by a random draw: same (count, seed) = same categories, on any machine."""
    import numpy as np
    rng = np.random.default_rng(int(seed))
    picked = set(rng.choice(ESC50_CATEGORIES, size=int(count), replace=False).tolist())
    return [c for c in ESC50_CATEGORIES if c in picked]


def resolve_categories(cfg):
    """In random mode, fill `categories` with the drawn list, keeping any custom prompts already given."""
    sel = cfg.get("category_selection") or {}
    if sel.get("mode") == "random":
        count = int(sel.get("count", 0))
        if not 2 <= count <= len(ESC50_CATEGORIES):
            raise ConfigError(f"category_selection.count must be between 2 and {len(ESC50_CATEGORIES)}")
        old = cfg.get("categories") or {}
        cfg["categories"] = {c: old.get(c, ESC50_PROMPTS[c]) for c in draw_categories(count, sel.get("seed", 0))}
    return cfg


def load_config(path):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, data)
    if (data.get("category_selection") or {}).get("mode") == "random" and "categories" not in data:
        cfg["categories"] = {}          # don't keep the default 12 prompts around in random mode
    resolve_categories(cfg)
    validate(cfg)
    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _norm(v):
    """1.0 and 1 mean the same setting, so they must hash the same."""
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def config_hash(cfg):
    c = dict(cfg)
    if (c.get("category_selection") or {}).get("mode", "manual") == "manual":
        c.pop("category_selection", None)   # irrelevant in manual mode; keeps older configs' hashes
    return hashlib.sha256(json.dumps(_norm(c), sort_keys=True).encode()).hexdigest()[:12]


def validate(cfg):
    """Raise ConfigError with every problem found, in plain words."""
    errs = []
    name = str(cfg.get("name", ""))
    if not name or any(ch in name for ch in '\\/:*?"<>| '):
        errs.append("name must be non-empty, without spaces or any of \\ / : * ? \" < > |")
    cats = cfg.get("categories") or {}
    if len(cats) < 2:
        errs.append("choose at least 2 categories")
    unknown = [c for c in cats if c not in ESC50_PROMPTS]
    if unknown:
        errs.append(f"unknown ESC-50 categories: {unknown}")
    if any(not str(p).strip() for p in cats.values()):
        errs.append("every category needs a non-empty prompt")
    folds = cfg.get("folds") or []
    if not folds or any(f not in (1, 2, 3, 4, 5) for f in folds):
        errs.append("folds must be a non-empty subset of 1..5")
    vf = cfg.get("validation_folds") or []
    if any(f not in folds for f in vf):
        errs.append("validation_folds must be among the selected folds")
    if vf and set(vf) == set(folds):
        errs.append("validation_folds cannot be all folds (nothing left for test)")
    n = cfg.get("mixtures_per_fold")
    if not isinstance(n, int) or n < 1:
        errs.append("mixtures_per_fold must be a positive integer")
    tir = cfg.get("tir") or {}
    if tir.get("mode") not in ("levels", "range"):
        errs.append('tir.mode must be "levels" or "range"')
    elif tir["mode"] == "levels":
        lv = tir.get("levels") or []
        if not lv or not all(isinstance(x, (int, float)) for x in lv):
            errs.append("tir.levels must be a non-empty list of numbers (dB)")
    else:
        rg = tir.get("range") or []
        if len(rg) != 2 or not all(isinstance(x, (int, float)) for x in rg) or rg[0] >= rg[1]:
            errs.append("tir.range must be [min, max] with min < max (dB)")
    if not 0 < float(cfg.get("peak", 0)) <= 1:
        errs.append("peak must be in (0, 1]")
    if int(cfg.get("sample_rate", 0)) < 8000:
        errs.append("sample_rate must be at least 8000")
    if not 0 <= float(cfg.get("min_overlap", 0)) <= 1:
        errs.append("min_overlap must be between 0 and 1")
    for p in cfg.get("exclude_pairs") or []:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            errs.append(f"exclude_pairs entries must be pairs, got {p!r}")
    sel = cfg.get("category_selection") or {}
    if sel.get("mode", "manual") not in ("manual", "random"):
        errs.append('category_selection.mode must be "manual" or "random"')
    if errs:
        raise ConfigError("; ".join(errs))
    return True
