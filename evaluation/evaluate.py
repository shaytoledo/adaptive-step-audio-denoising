"""Score separation outputs against the dataset references.

Input layout (works for both the synthetic samples and the ZeroSep runs):
    <outputs>/<mix_id>/<variant>.wav          e.g. data/esc50_v1_synthetic/mix_001/a080_b020.wav
                                                or outputs/esc50_v1/mix_001/steps20_seed0.wav
The reference is <dataset>/mixtures/<mix_id>/gt1.wav and the prompt is prompt_target in metadata.csv.

Usage (from the repo root, inside the venv):
    python evaluation/evaluate.py --outputs data/esc50_v1_synthetic
    python evaluation/evaluate.py --outputs outputs/esc50_v1 --baseline steps50_seed0

Writes <outputs>/metrics/results.csv and results.xlsx (sheets: README, per_file, summary,
normalized, and, for the synthetic set, sanity = does every metric rank the levels in order).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import Scorer, si_sdr, load_mono  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# metric -> (higher is better?, Hebrew explanation, typical range text)
METRICS = {
    "clap_t": (True, "CLAP-T: דמיון קוסינוס בין הפלט לטקסט של המקור הרצוי (prompt_target). לא צריך רפרנס – לכן זה הציון שה-controller משתמש בו בזמן ריצה.",
               "בין -1 ל-1. בפועל ~0.0 עד 0.6. במאמר ZeroSep: MUSIC 0.27, AVE ~0.0. גבוה = טוב."),
    "clap_t_margin": (True, "CLAP-T margin: CLAP-T לטקסט הרצוי פחות CLAP-T לטקסט של המפריע. חיובי = הפלט 'נשמע' יותר כמו המקור הרצוי מאשר כמו המפריע.",
                      "בערך -0.5 עד 0.5. מעל 0 = המקור הנכון דומיננטי."),
    "clap_a": (True, "CLAP-A: דמיון קוסינוס בין ה-embedding של הפלט לזה של המקור הנקי gt1. סמנטי: האם זה אותו 'סוג' צליל.",
               "בין -1 ל-1; 1 = זהה. במאמר ZeroSep: MUSIC 0.615, AVE 0.44. גבוה = טוב."),
    "lpaps": (False, "LPAPS: מרחק תפיסתי בין הפלט ל-gt1, מחושב על מפות הפיצ'רים של 4 שכבות ה-CLAP (כמו LPIPS בתמונות). רגיש גם לפרטים ולא רק לסמנטיקה.",
              "0 = זהה; במאמר ZeroSep ~4.5–4.7 לשיטות טובות, ~5.5–6 לחלשות. נמוך = טוב."),
    "si_sdr": (True, "SI-SDR (dB): יחס אות לשגיאה ברמת הגל, לא תלוי בעוצמה. מדד קלאסי – לא במאמר, לבדיקת שפיות. מודל דיפוזיה לא משחזר פאזה, לכן צפוי להיות נמוך גם כשהתוצאה נשמעת טוב.",
               "∞ = זהה; >10 טוב מאוד; 0 = אות ושגיאה שווים; שלילי = גרוע. לפלט של ZeroSep צפוי להיות נמוך מאוד (שלילי) כי ה-vocoder משנה פאזה."),
}


def collect(outputs_dir, meta):
    rows = []
    for d in sorted(p for p in outputs_dir.iterdir() if p.is_dir() and p.name in meta.index):
        for w in sorted(d.glob("*.wav")):
            rows.append((d.name, w.stem, w))
    return rows


def score_one(s, wav, mid, m, gt1, gt2):
    t0 = time.perf_counter()
    r = {
        "clap_t": s.clap_t(wav, m.prompt_target),
        "clap_t_interferer": s.clap_t(wav, m.prompt_interferer),
        "clap_a": s.clap_a(wav, gt1, ref_key=f"{mid}/gt1"),
        "clap_a_interferer": s.clap_a(wav, gt2, ref_key=f"{mid}/gt2"),
        "lpaps": s.lpaps(gt1, wav, ref_key=f"{mid}/gt1"),
        "si_sdr": si_sdr(wav, gt1),
    }
    r["clap_t_margin"] = r["clap_t"] - r["clap_t_interferer"]
    r["score_time_s"] = time.perf_counter() - t0
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="folder with <mix_id>/<variant>.wav")
    ap.add_argument("--dataset", default="data/esc50_v1")
    ap.add_argument("--baseline", default=None, help="variant to compare against, e.g. steps50_seed0")
    ap.add_argument("--no-references", action="store_true", help="skip scoring gt1 and mix themselves")
    args = ap.parse_args()

    ds = (ROOT / args.dataset).resolve()
    outputs = (ROOT / args.outputs).resolve()
    meta = pd.read_csv(ds / "metadata.csv").set_index("mix_id")
    items = collect(outputs, meta)
    if not items:
        sys.exit(f"No <mix_id>/*.wav found under {outputs}")

    s = Scorer()
    rows = []
    mix_ids = sorted({i[0] for i in items})
    refs = [] if args.no_references else [(mid, v, ds / "mixtures" / mid / f) for mid in mix_ids
                                           for v, f in (("_ref_gt1", "gt1.wav"), ("_ref_mix", "mix.wav"))]
    todo = refs + items
    for k, (mid, variant, wav) in enumerate(todo, 1):
        m = meta.loc[mid]
        gt1, gt2 = ds / "mixtures" / mid / "gt1.wav", ds / "mixtures" / mid / "gt2.wav"
        r = score_one(s, wav, mid, m, gt1, gt2)
        rows.append({"mix_id": mid, "variant": variant, "file": str(Path(wav).relative_to(ROOT)).replace("\\", "/"),
                     "target": m.target_class, "interferer": m.interferer_class, "tir_db": m.tir_db,
                     "prompt": m.prompt_target, **r})
        print(f"\r[{k}/{len(todo)}] {mid} {variant:<16}", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    synth = outputs / "samples.csv"
    if synth.exists():
        info = pd.read_csv(synth)[["mix_id", "sample", "A_percent", "B_percent"]].rename(columns={"sample": "variant"})
        df = df.merge(info, on=["mix_id", "variant"], how="left")

    keys = list(METRICS)
    summary = (df.groupby("variant")[keys + ["score_time_s"]].agg(["mean", "std"]).round(4))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "n", df.groupby("variant").size())
    if "A_percent" in df:
        order = df.groupby("variant")["A_percent"].first()
        summary = summary.loc[order.fillna(1000).sort_values(ascending=False).index]

    # normalized: 0 = as good as the untouched mixture, 1 = as good as the clean reference
    norm = None
    if not args.no_references:
        ref = df[df.variant.isin(["_ref_gt1", "_ref_mix"])].pivot(index="mix_id", columns="variant", values=keys)
        out = df[~df.variant.str.startswith("_ref")].copy()
        for k in keys:
            if k == "si_sdr":
                continue   # gt1 vs itself is +inf
            top, bottom = ref[(k, "_ref_gt1")], ref[(k, "_ref_mix")]
            span = (out.mix_id.map(top) - out.mix_id.map(bottom))
            out[f"{k}_norm"] = (out[k] - out.mix_id.map(bottom)) / span.where(span.abs() > 1e-9)
        ncols = [c for c in out.columns if c.endswith("_norm")]
        norm = out.groupby("variant")[ncols].mean().round(3)
        if "A_percent" in out:
            norm = norm.loc[out.groupby("variant")["A_percent"].first().sort_values(ascending=False).index]

    # deltas vs a baseline variant (e.g. steps50)
    delta = None
    if args.baseline:
        b = df[df.variant == args.baseline].set_index("mix_id")[keys]
        if b.empty:
            print(f"warning: baseline variant {args.baseline!r} not found")
        else:
            d = df[~df.variant.str.startswith("_ref")].copy()
            for k in keys:
                d[f"d_{k}"] = d[k] - d.mix_id.map(b[k])
            delta = d.groupby("variant")[[f"d_{k}" for k in keys]].agg(["mean", "std"]).round(4)
            delta.columns = [f"{a}_{c}" for a, c in delta.columns]

    # sanity: does each metric rank the synthetic levels in order (per mixture)?
    sanity = None
    if "A_percent" in df:
        out = df.dropna(subset=["A_percent"])
        rec = []
        for k, (hib, _, _) in METRICS.items():
            rho = out.groupby("mix_id").apply(lambda g: g["A_percent"].corr(g[k], method="spearman"), include_groups=False)
            rho = rho if hib else -rho
            rec.append({"metric": k, "mean_spearman_with_A%": round(rho.mean(), 3),
                        "min_spearman": round(rho.min(), 3),
                        "mixtures_perfectly_ordered": f"{int((rho > 0.999).sum())}/{len(rho)}"})
        sanity = pd.DataFrame(rec)

    res_dir = outputs / "metrics"
    res_dir.mkdir(exist_ok=True)
    df.to_csv(res_dir / "results.csv", index=False, encoding="utf-8-sig")
    write_excel(res_dir / "results.xlsx", df, summary, norm, delta, sanity)
    pd.set_option("display.width", 200)
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].to_string())
    if norm is not None:
        print("\nnormalized (0 = mixture, 1 = clean reference):\n" + norm.to_string())
    if sanity is not None:
        print("\nsanity:\n" + sanity.to_string(index=False))
    print(f"\n-> {res_dir / 'results.xlsx'}")


def write_excel(path, df, summary, norm, delta, sanity):
    readme = pd.DataFrame([{"metric": k, "better": "higher" if h else "lower", "explanation": e, "range": r}
                           for k, (h, e, r) in METRICS.items()])
    notes = pd.DataFrame({"note": [
        "_ref_gt1 = ציון של המקור הנקי עצמו (התקרה). _ref_mix = ציון של המיקס בלי שום הפרדה (נקודת ההתחלה).",
        "normalized: 0 = טוב כמו לא לעשות כלום (המיקס), 1 = טוב כמו המקור הנקי. מאפשר להשוות בין מיקסים עם רמת קושי שונה.",
        "clap_t_interferer / clap_a_interferer = אותו מדד מול המפריע (gt2 / prompt_interferer). רוצים שיהיה נמוך.",
        "summary = ממוצע וסטיית תקן לכל variant (לדוגמה a080_b020 או steps20_seed0).",
        "sanity (רק לסט הסינתטי): Spearman בין אחוז המקור הרצוי לבין המדד בכל מיקס. 1 = המדד מדרג את הרמות בדיוק לפי הסדר.",
        "אין בספרות סף מוחלט לאף אחד מהמדדים: את הסף ל-CLAP-T בוחרים על סט הוולידציה (ראו הצעת הפרויקט).",
        "CLAP checkpoint: LAION-CLAP 630k-audioset, ללא fusion, אודיו ב-48kHz – כמו בקוד ההערכה הרשמי של ZeroSep.",
    ]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        notes.to_excel(xw, sheet_name="README", index=False, startrow=len(readme) + 2)
        df.round(4).to_excel(xw, sheet_name="per_file", index=False)
        summary.to_excel(xw, sheet_name="summary")
        if norm is not None:
            norm.to_excel(xw, sheet_name="normalized")
        if delta is not None:
            delta.to_excel(xw, sheet_name="vs_baseline")
        if sanity is not None:
            sanity.to_excel(xw, sheet_name="sanity", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, w + 2), 100)


if __name__ == "__main__":
    main()
