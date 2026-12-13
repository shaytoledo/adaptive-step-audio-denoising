"""Synthetic "separation outputs" for testing the metrics before ZeroSep runs exist.

Each synthetic output is a weighted blend of the two sources of a mixture:

    output = A% * gt1 (target)  +  B% * gt2 (interferer)

So a080_b020 means "a separation that kept 80% of the target and leaked 20% of the
interferer" (amplitude weights, A + B = 100%). a100_b000 is a perfect separation,
a050_b050 is the mixture itself (at half amplitude) = no separation at all, and
a000_b100 is the wrong source. A good metric must rank these levels in order.

Usage (from the repo root):
    python evaluation/make_synthetic_outputs.py                     # 4 mixtures per fold -> 20 mixtures
    python evaluation/make_synthetic_outputs.py --per-fold 20       # all 100 mixtures
    python evaluation/make_synthetic_outputs.py --levels 100 90 50 0

Writes:
    data/<dataset>_synthetic/<mix_id>/a080_b020.wav ...
    data/<dataset>_synthetic/samples.xlsx   one row per file: which mixture, which A and B, what %
    data/<dataset>_synthetic/samples.csv    same table, for scripts
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEVELS = [100, 90, 80, 70, 50, 20, 0]   # % of the target (A); B = 100 - A

LEVEL_NOTES = {
    100: "הפרדה מושלמת: רק המקור הרצוי (תקרת המדדים)",
    90: "הפרדה טובה מאוד: דליפה קלה של המפריע",
    80: "הפרדה טובה: דליפה מורגשת",
    70: "הפרדה בינונית",
    60: "הפרדה חלשה",
    50: "אין הפרדה: זה המיקס עצמו (בחצי עוצמה)",
    20: "כשל: בעיקר המקור הלא נכון",
    0: "כשל מלא: רק המקור הלא נכון (רצפת המדדים)",
}


def sample_name(a):
    return f"a{a:03d}_b{100 - a:03d}"


def pick_mixtures(meta, per_fold):
    """per_fold mixtures from every fold, cycling over the TIR levels so each is represented."""
    picked = []
    for _, g in meta.groupby("fold"):
        by_tir = [list(t.mix_id) for _, t in g.groupby("tir_db")]
        i = 0
        while len([m for m in picked if m in set(g.mix_id)]) < min(per_fold, len(g)):
            lst = by_tir[i % len(by_tir)]
            if lst:
                picked.append(lst.pop(0))
            i += 1
    return sorted(picked)


def energy_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/esc50_v1", help="dataset folder built by mixgen")
    ap.add_argument("--out", default=None, help="output folder (default: <dataset>_synthetic)")
    ap.add_argument("--per-fold", type=int, default=4, help="mixtures per ESC-50 fold (20 = all)")
    ap.add_argument("--levels", type=int, nargs="+", default=DEFAULT_LEVELS, help="target %% levels (0-100)")
    args = ap.parse_args()

    ds = (ROOT / args.dataset).resolve()
    out = Path(args.out).resolve() if args.out else ds.parent / f"{ds.name}_synthetic"
    meta = pd.read_csv(ds / "metadata.csv")
    mix_ids = pick_mixtures(meta, args.per_fold)
    levels = sorted(set(args.levels), reverse=True)

    rows = []
    for mid in mix_ids:
        m = meta.set_index("mix_id").loc[mid]
        g1, sr = sf.read(ds / "mixtures" / mid / "gt1.wav", dtype="float64")
        g2, _ = sf.read(ds / "mixtures" / mid / "gt2.wav", dtype="float64")
        (out / mid).mkdir(parents=True, exist_ok=True)
        for a in levels:
            wa, wb = a / 100, (100 - a) / 100
            y = wa * g1 + wb * g2
            peak = np.max(np.abs(y))
            if peak > 0.999:   # never happens with mixgen's peak=0.9, kept as a guard
                y *= 0.999 / peak
            name = sample_name(a)
            sf.write(out / mid / f"{name}.wav", y, sr, subtype="PCM_16")
            sir = (energy_db(wa * g1) - energy_db(wb * g2)) if 0 < a < 100 else (np.inf if a == 100 else -np.inf)
            rows.append({
                "file": f"{mid}/{name}.wav",
                "sample": name,
                "mix_id": mid,
                "fold": int(m.fold),
                "A_percent": a,
                "A_name": m.target_class,
                "A_prompt": m.prompt_target,
                "A_clip": m.target_clip,
                "B_percent": 100 - a,
                "B_name": m.interferer_class,
                "B_prompt": m.prompt_interferer,
                "B_clip": m.interferer_clip,
                "mix_tir_db": m.tir_db,
                "output_sir_db": round(float(sir), 2) if np.isfinite(sir) else ("inf" if sir > 0 else "-inf"),
                "level_note": LEVEL_NOTES.get(a, ""),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out / "samples.csv", index=False, encoding="utf-8-sig")
    write_excel(df, levels, out / "samples.xlsx", ds)
    (out / "info.json").write_text(json.dumps({
        "source_dataset": ds.name, "mixtures": len(mix_ids), "levels_target_percent": levels,
        "files": len(df), "formula": "output = A/100 * gt1 + B/100 * gt2", "sample_rate": sr,
    }, indent=2), encoding="utf-8")
    print(f"{len(df)} files ({len(mix_ids)} mixtures x {len(levels)} levels) -> {out}")


def write_excel(df, levels, path, ds):
    readme = pd.DataFrame({"הסבר": [
        f"דגימות סינתטיות שנוצרו מ-{ds.name}, כדי לבדוק את המדדים לפני שיש פלט אמיתי של ZeroSep.",
        "כל קובץ = ערבוב של שני המקורות של מיקס אחד: A = המקור הרצוי (gt1), B = המפריע (gt2).",
        "הנוסחה: output = A% * gt1 + B% * gt2  (משקלים על האמפליטודה, A + B = 100%).",
        "שם קובץ a080_b020 = 80% מהמקור הרצוי ו-20% מהמפריע. התיקייה = mix_id.",
        "a100_b000 = הפרדה מושלמת (הציון הכי טוב שאפשר), a050_b050 = המיקס עצמו (אין הפרדה), a000_b100 = המקור הלא נכון.",
        "A_name / B_name = קטגוריית ESC-50; A_prompt = הטקסט שנותנים ל-ZeroSep ול-CLAP-T.",
        "mix_tir_db = יחס המקור למפריע במיקס המקורי. output_sir_db = יחס האנרגיה בין A ל-B בקובץ הזה (גבוה = נקי יותר).",
        "מדד טוב צריך לדרג את הרמות לפי הסדר: 100 > 90 > 80 > 70 > 50 > 20 > 0.",
    ]})
    lv = pd.DataFrame([{"sample": sample_name(a), "A_percent": a, "B_percent": 100 - a,
                        "meaning": LEVEL_NOTES.get(a, "")} for a in levels])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        lv.to_excel(xw, sheet_name="levels", index=False)
        df.to_excel(xw, sheet_name="samples", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 110)
        xw.book["samples"].auto_filter.ref = xw.book["samples"].dimensions


if __name__ == "__main__":
    main()
