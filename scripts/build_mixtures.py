"""Build two-source mixtures from ESC-50 for the Adaptive ZeroSep project.

For each mixture we pick a target clip and an interferer clip from different
categories (both from the same ESC-50 fold, so splitting by fold keeps source
clips disjoint), scale the interferer to a chosen target-to-interferer ratio
(TIR, measured on the active parts of each clip), and normalize so the mixture
peaks at PEAK. The same gain is applied to gt1 / gt2, so mix = gt1 + gt2.

Output layout (matches the ZeroSep evals toolkit and the team's agreed interface):
    <out>/mixtures/<mix_id>/mix.wav, gt1.wav (target), gt2.wav (interferer)
    <out>/metadata.csv

Usage:
    python build_mixtures.py --esc50 path/to/ESC-50 --out data
"""
import argparse, csv, json, os
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# ---------------- configuration ----------------
CONFIG = {
    "seed": 2026,
    "sample_rate": 16000,
    "mixtures_per_fold": 20,          # 5 folds -> 100 mixtures
    "tir_levels_db": [-5, 0, 5],      # target-to-interferer ratio
    "peak": 0.9,                      # mixture peak after normalization
    "min_active_s": 1.0,              # skip clips with less sound than this
    "active_threshold_db": 35,        # frames within this many dB of the loudest frame count as active
    "categories": {                   # ESC-50 category -> text prompt for ZeroSep
        "dog": "A dog barking",
        "rooster": "A rooster crowing",
        "cat": "A cat meowing",
        "crying_baby": "A baby crying",
        "laughing": "People laughing",
        "church_bells": "Church bells ringing",
        "clock_alarm": "An alarm clock ringing",
        "siren": "A siren wailing",
        "car_horn": "A car horn honking",
        "chirping_birds": "Birds chirping",
        "rain": "Rain falling",
        "engine": "An engine running",
    },
}
FRAME, HOP = 0.025, 0.010


def load_16k(path, sr_out):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != sr_out:
        g = gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g)
    return x


def active_mask(x, sr, thr_db):
    """Frame-level mask of 'active' (non-silent) frames, plus per-sample mask."""
    f, h = int(FRAME * sr), int(HOP * sr)
    n = 1 + max(0, (len(x) - f) // h)
    e = np.array([np.mean(x[i * h:i * h + f] ** 2) for i in range(n)]) + 1e-12
    edb = 10 * np.log10(e)
    fm = edb > edb.max() - thr_db
    sm = np.zeros(len(x), bool)
    for i in np.flatnonzero(fm):
        sm[i * h:i * h + f] = True
    return fm, sm


def active_rms(x, sm):
    return float(np.sqrt(np.mean(x[sm] ** 2))) if sm.any() else float(np.sqrt(np.mean(x ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50", required=True)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    C = CONFIG
    rng = np.random.default_rng(C["seed"])
    sr = C["sample_rate"]
    cats = list(C["categories"])

    rows = list(csv.DictReader(open(os.path.join(args.esc50, "meta", "esc50.csv"))))
    rows = [r for r in rows if r["category"] in C["categories"]]

    # pre-compute activity for every candidate clip
    info = {}
    for r in rows:
        x = load_16k(os.path.join(args.esc50, "audio", r["filename"]), sr)
        fm, sm = active_mask(x, sr, C["active_threshold_db"])
        info[r["filename"]] = dict(x=x, fm=fm, sm=sm, active_s=fm.sum() * HOP, fold=int(r["fold"]), cat=r["category"])
    pool = {(f, c): [fn for fn, v in info.items() if v["fold"] == f and v["cat"] == c and v["active_s"] >= C["min_active_s"]]
            for f in range(1, 6) for c in cats}
    for k in pool:
        rng.shuffle(pool[k])

    out_rows, mix_idx = [], 0
    os.makedirs(os.path.join(args.out, "mixtures"), exist_ok=True)
    for fold in range(1, 6):
        targets = [cats[(i + fold * 5) % len(cats)] for i in range(C["mixtures_per_fold"])]  # balanced target classes
        tirs = [C["tir_levels_db"][i % len(C["tir_levels_db"])] for i in range(C["mixtures_per_fold"])]
        rng.shuffle(tirs)
        for tcat, tir in zip(targets, tirs):
            choices = [c for c in cats if c != tcat and pool[(fold, c)]]
            icat = choices[rng.integers(len(choices))]
            if not pool[(fold, tcat)]:
                raise RuntimeError(f"ran out of clips for {tcat} in fold {fold}")
            tfn, ifn = pool[(fold, tcat)].pop(), pool[(fold, icat)].pop()
            T, I = info[tfn], info[ifn]
            n = min(len(T["x"]), len(I["x"]))
            t, i = T["x"][:n], I["x"][:n]

            g = active_rms(t, T["sm"][:n]) / (active_rms(i, I["sm"][:n]) * 10 ** (tir / 20))
            i = g * i
            mix = t + i
            norm = C["peak"] / np.max(np.abs(mix))
            t, i = t * norm, i * norm
            mix = t + i

            fm_t, fm_i = T["fm"], I["fm"]
            m = min(len(fm_t), len(fm_i))
            overlap = float((fm_t[:m] & fm_i[:m]).sum() / max(1, fm_t[:m].sum()))

            mix_idx += 1
            mid = f"mix_{mix_idx:03d}"
            d = os.path.join(args.out, "mixtures", mid)
            os.makedirs(d, exist_ok=True)
            for name, sig in (("mix", mix), ("gt1", t), ("gt2", i)):
                sf.write(os.path.join(d, f"{name}.wav"), sig.astype(np.float32), sr, subtype="PCM_16")

            out_rows.append(dict(
                mix_id=mid, target_class=tcat, interferer_class=icat,
                target_clip=tfn, interferer_clip=ifn, tir_db=tir,
                prompt_target=C["categories"][tcat], prompt_interferer=C["categories"][icat],
                split="", fold=fold,
                target_active_s=round(T["active_s"], 2), interferer_active_s=round(I["active_s"], 2),
                overlap_ratio=round(overlap, 3), norm_gain=round(float(norm), 4)))

    with open(os.path.join(args.out, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.out, "build_config.json"), "w") as f:
        json.dump(C, f, indent=2, ensure_ascii=False)
    print(f"wrote {len(out_rows)} mixtures to {args.out}")


if __name__ == "__main__":
    main()
