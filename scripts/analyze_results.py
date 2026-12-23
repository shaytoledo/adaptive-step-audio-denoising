"""Analysis of a step-budget study: every budget against 50 steps, by TIR, the controller signals, and the
adaptive controller tested with leave-one-fold-out validation.

Reads <outputs>/metrics/results.csv (evaluation/evaluate.py) and, when they exist,
<outputs>/runs.csv (runtimes), <outputs>/metrics/extra_signals.csv (scripts/extra_signals.py) and
<outputs>/convergence.csv (scripts/run_sep.py --convergence; may sit in another folder: --convergence-from) and the
pipeline baselines (scripts/pipeline_baseline.py, scored with evaluate.py --no-references): --pipeline-from.
Prints the tables and writes them to <outputs>/metrics/analysis.xlsx.

The controller: first pass at B steps; if its reference-free signal is below a threshold, run again at 50.
B and the threshold are chosen on 4 folds and tested on the 5th, five times. Quality = CLAP-A vs gt1.

Usage:
    python scripts/analyze_results.py --outputs outputs/esc50_v1
    python scripts/analyze_results.py --outputs outputs/esc50_v1 --convergence-from outputs/esc50_v1_conv
    python scripts/analyze_results.py --outputs outputs/esc50_v1 --pipeline-from outputs/pipeline_ref
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PILOT_TIMES = {10: 0.86, 20: 1.62, 30: 2.24, 40: 3.22, 50: 3.64}   # RTX 4060 Laptop, mix_001, GPU inference only
METRICS = ["clap_t", "clap_t_margin", "clap_a", "lpaps"]
LOWER_IS_BETTER = {"lpaps"}
# controller signals: name -> (column, sign); sign -1 = lower is better (negated so that "high = accept")
SIGNALS = {"clap_t": ("clap_t", 1), "clap_t_margin": ("clap_t_margin", 1), "d_clap_t": ("d_clap_t", 1),
           "open_margin": ("open_margin", 1), "target_rank": ("target_rank", -1), "sim_to_mix": ("sim_to_mix", -1),
           "conv_d50": ("d50", -1), "conv_d75": ("d75", -1), "conv_d90": ("d90", -1)}


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), h


def fmt(m, h):
    return f"{m:+.4f} ± {h:.4f}"


def load(outputs, dataset, conv_dir=None, pipe_dir=None):
    res = pd.read_csv(outputs / "metrics" / "results.csv")
    if pipe_dir is not None:
        pr = pd.read_csv(Path(pipe_dir) / "metrics" / "results.csv")
        pr = pr[pr.variant.isin(["_ref_pipe_gt1", "_ref_pipe_mix"])]
        res = pd.concat([res[~res.variant.isin(pr.variant.unique())], pr], ignore_index=True)
    meta = pd.read_csv(dataset / "metadata.csv").set_index("mix_id")
    extra = outputs / "metrics" / "extra_signals.csv"
    if extra.exists():
        e = pd.read_csv(extra).drop(columns=["clap_t"], errors="ignore")
        res = res.merge(e, on=["mix_id", "variant"], how="left")
    ref = res[res.variant.str.startswith("_ref")].set_index(["mix_id", "variant"])
    out = res[~res.variant.str.startswith("_ref")].copy()
    out["steps"] = out.variant.str.extract(r"steps(\d+)", expand=False).astype(int)
    out["seed"] = out.variant.str.extract(r"seed(\d+)", expand=False).astype(int)
    out["fold"] = out.mix_id.map(meta.fold)
    out["tir"] = out.mix_id.map(meta.tir_db)
    mix_t = ref.xs("_ref_mix", level="variant")["clap_t"]
    out["d_clap_t"] = out.clap_t - out.mix_id.map(mix_t)
    conv = Path(conv_dir or outputs) / "convergence.csv"
    if conv.exists():
        c = pd.read_csv(conv)[["mix_id", "steps", "seed", "d50", "d75", "d90"]]
        out = out.merge(c, on=["mix_id", "steps", "seed"], how="left")
    times = dict(PILOT_TIMES)
    runs = outputs / "runs.csv"
    if runs.exists():
        r = pd.read_csv(runs)
        r = r[r.status == "ok"]
        times.update(r.groupby("steps").runtime_s.mean().to_dict())
    return out, ref, meta, times, conv.exists(), runs.exists()


def table_vs50(out):
    base = out[out.steps == 50].set_index(["mix_id", "seed"])[METRICS]
    rows = []
    for b in sorted(out.steps.unique()):
        if b == 50:
            continue
        d = (out[out.steps == b].set_index(["mix_id", "seed"])[METRICS] - base).groupby(level=0).mean()
        row = {"steps": b}
        for k in METRICS:
            m, h = ci(d[k])
            p = stats.ttest_1samp(d[k], 0).pvalue
            row[k] = fmt(m, h) + (" *" if p < 0.05 else "")
        rows.append(row)
    return pd.DataFrame(rows)


def table_references(out, ref):
    """Mean score of the references and of the outputs; with the pipeline baselines, the fair comparison."""
    variants = [v for v in ["_ref_mix", "_ref_pipe_mix", "_ref_pipe_gt1", "_ref_gt1"]
                if v in ref.index.get_level_values("variant")]
    names = {"_ref_mix": "mixture (original file)", "_ref_pipe_mix": "mixture after VAE+vocoder",
             "_ref_pipe_gt1": "clean target after VAE+vocoder (ceiling)", "_ref_gt1": "clean target (original file)"}
    rows = [{"what": names[v], **{k: round(ref.xs(v, level="variant")[k].mean(), 4) for k in METRICS}} for v in variants]
    pm = out.groupby(["mix_id", "steps"])[METRICS].mean()
    for b in sorted(out.steps.unique()):
        rows.append({"what": f"ZeroSep {b} steps", **{k: round(pm.xs(b, level="steps")[k].mean(), 4) for k in METRICS}})
    t = pd.DataFrame(rows)
    fair = None
    if {"_ref_pipe_mix", "_ref_pipe_gt1"} <= set(variants):
        lo, hi = ref.xs("_ref_pipe_mix", level="variant"), ref.xs("_ref_pipe_gt1", level="variant")
        fr = []
        for b in sorted(out.steps.unique()):
            ob = out[out.steps == b]
            r = {"steps": b}
            for k in ("clap_a", "lpaps"):
                better = (ob[k].values < ob.mix_id.map(lo[k]).values) if k in LOWER_IS_BETTER else \
                         (ob[k].values > ob.mix_id.map(lo[k]).values)
                span = ob.mix_id.map(hi[k]) - ob.mix_id.map(lo[k])
                pos = (ob[k] - ob.mix_id.map(lo[k])) / span.where(span.abs() > 1e-6)
                r[f"{k}: better than mixture-after-pipeline"] = f"{100 * better.mean():.0f}%"
                r[f"{k}: position 0=mix,1=ceiling (median)"] = round(float(pos.median()), 3)
            fr.append(r)
        fair = pd.DataFrame(fr)
    return t, fair


def table_tir(out, ref):
    pm = out.groupby(["mix_id", "steps"]).agg(tir=("tir", "first"), margin=("clap_t_margin", "mean")).reset_index()
    t = pm.pivot_table(index="tir", columns="steps", values="margin").round(4)
    return t


def discriminability(ref, out):
    from sklearn.metrics import roc_auc_score
    rows = []
    gt1, mix = ref.xs("_ref_gt1", level="variant"), ref.xs("_ref_mix", level="variant")
    for name, (col, sign) in SIGNALS.items():
        if col not in gt1.columns or col in ("d50", "d75", "d90"):
            continue
        a, b = sign * gt1[col].astype(float), sign * mix[col].astype(float)
        if col == "d_clap_t":
            continue
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        rows.append({"signal": name, "clean>mix (% mixtures)": round(100 * float((a.values > b.values).mean()), 1),
                     "AUC clean vs mix": round(roc_auc_score(y, np.r_[a.values, b.values]), 3)})
    return pd.DataFrame(rows)


def seed_noise(out):
    pm = out.groupby(["mix_id", "steps"])[METRICS].mean()
    sd = out.groupby(["mix_id", "steps"])[METRICS].std().mean()
    eff = (pm.xs(50, level="steps") - pm.xs(10, level="steps")).mean() if 10 in out.steps.values else np.nan
    return pd.DataFrame({"seed_std": sd, "effect_10_to_50": eff}).round(4)


def gain_prediction(out, budgets=(10, 20)):
    """Spearman of each signal at the first-pass budget B with the gain of rerunning at 50 (CLAP-A), per run."""
    w50 = out[out.steps == 50].set_index(["mix_id", "seed"])["clap_a"]
    rows = []
    for b in budgets:
        ob = out[out.steps == b].set_index(["mix_id", "seed"])
        if ob.empty:
            continue
        gain = w50.reindex(ob.index) - ob.clap_a
        for name, (col, sign) in SIGNALS.items():
            if col not in ob.columns or ob[col].isna().all():
                continue
            ok = ob[col].notna() & gain.notna()
            rows.append({"B": b, "signal": name,
                         "rho with quality (CLAP-A at B)": round(stats.spearmanr(sign * ob[col][ok], ob.clap_a[ok]).statistic, 3),
                         "rho with gain from 50 (want strongly negative)": round(stats.spearmanr(sign * ob[col][ok], gain[ok]).statistic, 3),
                         "n": int(ok.sum())})
    return pd.DataFrame(rows)


class Controller:
    def __init__(self, out, times, overhead=0.0):
        self.times, self.overhead = times, overhead
        self.W = out.pivot_table(index=["mix_id", "seed"], columns="steps",
                                 values=["clap_a", "lpaps"] + [c for c, _ in SIGNALS.values() if c in out.columns])
        self.fold = self.W.index.get_level_values("mix_id").map(out.groupby("mix_id").fold.first())

    def has(self, col, b):
        return (col, b) in self.W.columns and self.W[(col, b)].notna().all()

    def run(self, idx, b, col, sign, tau):
        s = sign * self.W.loc[idx, (col, b)]
        acc = (s >= tau).values
        a = np.where(acc, self.W.loc[idx, ("clap_a", b)], self.W.loc[idx, ("clap_a", 50)])
        l = np.where(acc, self.W.loc[idx, ("lpaps", b)], self.W.loc[idx, ("lpaps", 50)])
        return a, l, acc

    def cost(self, b, acc):
        return self.times[b] + self.overhead + (1 - acc.mean()) * self.times[50]

    def choose(self, idx, col, sign, budgets, delta):
        base, best = self.W.loc[idx, ("clap_a", 50)].mean(), None
        for b in budgets:
            if not self.has(col, b):
                continue
            s = sign * self.W.loc[idx, (col, b)]
            for q in np.arange(0, 1.0001, 0.05):
                tau = s.quantile(q) if q > 0 else -np.inf
                a, _, acc = self.run(idx, b, col, sign, tau)
                t = self.cost(b, acc)
                if base - a.mean() <= delta and (best is None or t < best[0]):
                    best = (t, b, float(tau))
        return best

    def cross_validate(self, name, delta=0.01):
        col, sign = SIGNALS[name]
        budgets = [b for b in (10, 20, 30, 40) if self.has(col, b)]
        if not budgets:
            return None
        parts = []
        for f in sorted(set(self.fold)):
            tr, te = self.W.index[self.fold != f], self.W.index[self.fold == f]
            pick = self.choose(tr, col, sign, budgets, delta)
            if pick is None:
                continue
            _, b, tau = pick
            a, l, acc = self.run(te, b, col, sign, tau)
            parts.append(pd.DataFrame({"mix_id": te.get_level_values(0), "da": a - self.W.loc[te, ("clap_a", 50)].values,
                                       "dl": l - self.W.loc[te, ("lpaps", 50)].values, "acc": acc,
                                       "t": [self.times[b] + self.overhead + (0 if x else self.times[50]) for x in acc],
                                       "B": b}))
        R = pd.concat(parts)
        per = R.groupby("mix_id")[["da", "dl"]].mean()
        return {"signal": name, "budgets picked": ",".join(map(str, sorted(R.B.unique()))),
                "dCLAP-A vs 50": fmt(*ci(per.da)), "dLPAPS vs 50": fmt(*ci(per.dl)),
                "rerun at 50": f"{100 * (1 - R.acc.mean()):.0f}%", "time vs 50": f"{100 * R.t.mean() / self.times[50]:.0f}%"}

    def frontier(self, name, b, rates=(0, .1, .2, .3, .4, .5)):
        col, sign = SIGNALS[name]
        if not self.has(col, b):
            return []
        rows = []
        for q in rates:
            parts = []
            for f in sorted(set(self.fold)):
                tr, te = self.W.index[self.fold != f], self.W.index[self.fold == f]
                tau = (sign * self.W.loc[tr, (col, b)]).quantile(q) if q > 0 else -np.inf
                a, _, acc = self.run(te, b, col, sign, tau)
                parts.append(pd.DataFrame({"da": a - self.W.loc[te, ("clap_a", 50)].values, "acc": acc}))
            R = pd.concat(parts)
            rows.append({"signal": name, "B": b, "target rerun": f"{int(q * 100)}%", "dCLAP-A vs 50": round(R.da.mean(), 4),
                         "time vs 50": f"{100 * self.cost(b, R.acc.values) / self.times[50]:.0f}%"})
        return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--dataset", default="data/esc50_v1")
    ap.add_argument("--convergence-from", help="folder with convergence.csv, if not --outputs")
    ap.add_argument("--pipeline-from", help="folder of scripts/pipeline_baseline.py, scored by evaluate.py")
    ap.add_argument("--delta", type=float, default=0.01, help="allowed mean CLAP-A drop vs 50 steps when choosing")
    ap.add_argument("--overhead", type=float, default=0.0, help="seconds the controller signal costs per file")
    args = ap.parse_args(argv)
    outputs, dataset = (ROOT / args.outputs).resolve(), (ROOT / args.dataset).resolve()
    conv_dir = (ROOT / args.convergence_from).resolve() if args.convergence_from else None
    pipe_dir = (ROOT / args.pipeline_from).resolve() if args.pipeline_from else None
    out, ref, meta, times, has_conv, has_runs = load(outputs, dataset, conv_dir, pipe_dir)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    sheets = {}
    print(f"{out.mix_id.nunique()} mixtures, budgets {sorted(map(int, out.steps.unique()))}, "
          f"seeds {sorted(map(int, out.seed.unique()))}; "
          f"runtimes from {'runs.csv' if has_runs else 'the pilot (no runs.csv)'}: "
          + ", ".join(f"{b}: {t:.2f}s" for b, t in sorted(times.items())))
    reft, fair = table_references(out, ref)
    print(f"\n== 0. references vs outputs (mean)\n{reft.to_string(index=False)}")
    sheets["0"] = reft
    if fair is not None:
        print(f"\n== 0b. fair comparison: outputs between mixture-after-pipeline (0) and clean-after-pipeline (1)\n"
              f"{fair.to_string(index=False)}")
        sheets["0b"] = fair
    elif pipe_dir is None:
        print("(no pipeline baselines: run scripts/pipeline_baseline.py, then --pipeline-from)")
    for title, df in [("1. each budget vs 50 steps (paired, mean ± 95% CI, * p<0.05)", table_vs50(out)),
                      ("2. CLAP-T margin by TIR", table_tir(out, ref)),
                      ("3. does the signal tell clean from mixture?", discriminability(ref, out)),
                      ("4. seed noise vs step effect", seed_noise(out)),
                      ("5. does the first-pass signal predict quality, and the gain of rerunning at 50?", gain_prediction(out))]:
        print(f"\n== {title}\n{df.to_string()}")
        sheets[title[:3].strip(". ") or title] = df
    ctrl = Controller(out, times, args.overhead)
    cv = [r for r in (ctrl.cross_validate(n, args.delta) for n in SIGNALS) if r]
    fixed = []
    base = out[out.steps == 50].set_index(["mix_id", "seed"]).clap_a
    for b in sorted(out.steps.unique()):
        d = (out[out.steps == b].set_index(["mix_id", "seed"]).clap_a - base).groupby(level=0).mean()
        fixed.append({"signal": f"fixed {b} steps", "dCLAP-A vs 50": fmt(*ci(d)), "time vs 50": f"{100 * times[b] / times[50]:.0f}%"})
    cvdf = pd.DataFrame(fixed + cv).reindex(columns=["signal", "budgets picked", "dCLAP-A vs 50", "dLPAPS vs 50",
                                                      "rerun at 50", "time vs 50"]).fillna("")
    print(f"\n== 6. controller, leave-one-fold-out (choose B and threshold on 4 folds: fastest with CLAP-A drop "
          f"<= {args.delta}; test on the 5th)\n{cvdf.to_string(index=False)}")
    fr = pd.DataFrame([r for n in SIGNALS for b in (10, 20) for r in ctrl.frontier(n, b)])
    print(f"\n== 7. trade-off at fixed rerun rates (out of fold)\n{fr.to_string(index=False)}")
    sheets.update({"6": cvdf, "7": fr})
    xlsx = outputs / "metrics" / "analysis.xlsx"
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            for k, df in sheets.items():
                df.to_excel(xw, sheet_name=f"table_{k}"[:31])
        print(f"\n-> {xlsx}")
    except Exception as e:   # openpyxl missing etc.
        print(f"\n(could not write {xlsx}: {e})")
    if not has_conv:
        print("No convergence.csv: run scripts/run_sep.py --convergence to test the trajectory-convergence signal.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
