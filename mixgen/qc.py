"""Quality checks and an HTML report (with audio players) for a built dataset."""
import collections
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml
from scipy.signal import spectrogram

from .audio import active_mask, active_rms

LSB = 1 / 32768


def read_dataset(dataset_dir):
    d = Path(dataset_dir)
    with open(d / "metadata.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cfg = yaml.safe_load(open(d / "config.yaml", encoding="utf-8")) if (d / "config.yaml").exists() else {}
    return rows, cfg


def spectrogram_png(wav_paths, titles, out_png, height=2.4):
    """One row of spectrograms (e.g. mix / gt1 / gt2) saved as a PNG."""
    fig, ax = plt.subplots(1, len(wav_paths), figsize=(4 * len(wav_paths), height), squeeze=False)
    for j, (p, t) in enumerate(zip(wav_paths, titles)):
        x, sr = sf.read(str(p))
        f, tt, S = spectrogram(x, sr, nperseg=512, noverlap=384)
        ax[0, j].pcolormesh(tt, f / 1000, 10 * np.log10(S + 1e-10), vmin=-100, vmax=-30, shading="auto", cmap="magma")
        ax[0, j].set_title(t, fontsize=9)
        ax[0, j].set_xlabel("s", fontsize=8)
        ax[0, j].set_ylabel("kHz" if j == 0 else "", fontsize=8)
        ax[0, j].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
    return out_png


def run_checks(dataset_dir):
    d = Path(dataset_dir)
    rows, cfg = read_dataset(d)
    thr = cfg.get("active_threshold_db", 35)
    sr_cfg = cfg.get("sample_rate")
    shapes, sums, tir_err, clip_gt, peaks = set(), [], [], [], []
    for r in rows:
        m, sr = sf.read(str(d / "mixtures" / r["mix_id"] / "mix.wav"))
        t, _ = sf.read(str(d / "mixtures" / r["mix_id"] / "gt1.wav"))
        i, _ = sf.read(str(d / "mixtures" / r["mix_id"] / "gt2.wav"))
        shapes.add((len(m), len(t), len(i), sr))
        sums.append(np.abs(m - (t + i)).max())
        peaks.append(np.abs(m).max())
        _, st = active_mask(t, sr, thr)
        _, si = active_mask(i, sr, thr)
        tir_err.append(20 * np.log10(active_rms(t, st) / active_rms(i, si)) - float(r["tir_db"]))
        if max(np.abs(t).max(), np.abs(i).max()) >= 0.999:
            clip_gt.append(r["mix_id"])

    clips = [r["target_clip"] for r in rows] + [r["interferer_clip"] for r in rows]
    src_split = collections.defaultdict(set)
    for r in rows:
        for c in (r["target_clip"], r["interferer_clip"]):
            src_split[c.split("-")[1]].add(r["split"] or f"fold{r['fold']}")
    excl = cfg.get("exclude_pairs") or []
    bad_pairs = [r["mix_id"] for r in rows if any({r["target_class"], r["interferer_class"]} == set(p) for p in excl)]
    one_shape = len(shapes) == 1
    checks = [
        ("all files the same length and sample rate", one_shape and (sr_cfg is None or next(iter(shapes))[3] == sr_cfg),
         f"{next(iter(shapes))[0] / next(iter(shapes))[3]:.2f} s at {next(iter(shapes))[3]} Hz" if one_shape else str(shapes)),
        ("mix = gt1 + gt2", max(sums) <= 2 * LSB, f"max difference {max(sums):.1e} (one 16-bit step = {LSB:.1e})"),
        ("no clipping", max(peaks) <= 0.999 and not clip_gt, f"mix peak {min(peaks):.3f}-{max(peaks):.3f}; clipped gt: {clip_gt or 'none'}"),
        ("TIR as requested", float(np.max(np.abs(tir_err))) <= 0.5, f"largest error {np.max(np.abs(tir_err)):.3f} dB"),
        ("every source clip used once", len(set(clips)) == len(clips), f"{len(clips)} clips, {len(set(clips))} unique"),
        ("target and interferer never the same category", all(r["target_class"] != r["interferer_class"] for r in rows), ""),
        ("excluded pairs respected", not bad_pairs, ", ".join(bad_pairs) or "none mixed"),
        ("no source recording in two splits/folds", all(len(v) == 1 for v in src_split.values()),
         f"{sum(len(v) > 1 for v in src_split.values())} recordings span more than one"),
    ]
    ov = np.array([float(r["overlap_ratio"]) for r in rows])
    stats = {
        "n": len(rows),
        "target_counts": dict(collections.Counter(r["target_class"] for r in rows)),
        "interferer_counts": dict(collections.Counter(r["interferer_class"] for r in rows)),
        "split_counts": dict(collections.Counter(r["split"] or "(blank)" for r in rows)),
        "fold_counts": dict(collections.Counter(r["fold"] for r in rows)),
        "tir_values": [float(r["tir_db"]) for r in rows],
        "overlap": ov.tolist(),
        "low_overlap": [r["mix_id"] for r in rows if float(r["overlap_ratio"]) < 0.2],
    }
    return {"passed": all(c[1] for c in checks), "checks": checks, "stats": stats}


def write_report(dataset_dir, result=None, n_examples=6):
    d = Path(dataset_dir)
    rows, cfg = read_dataset(d)
    result = result or run_checks(d)
    st = result["stats"]
    qdir = d / "qc"
    qdir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
    tv = st["tir_values"]
    if len(set(tv)) <= 12:
        vals = sorted(set(tv))
        ax[0].bar([str(v) for v in vals], [tv.count(v) for v in vals], color="#1d4f9c")
    else:
        ax[0].hist(tv, bins=15, color="#1d4f9c")
    ax[0].set_title("TIR (dB)", fontsize=9)
    ax[1].hist(st["overlap"], bins=10, range=(0, 1), color="#c97c00")
    ax[1].set_title("overlap ratio", fontsize=9)
    fig.tight_layout()
    fig.savefig(qdir / "distributions.png", dpi=90)
    plt.close(fig)

    # pick examples spread over TIR values
    order = sorted(rows, key=lambda r: float(r["tir_db"]))
    picks = [order[int(k)] for k in np.linspace(0, len(order) - 1, min(n_examples, len(order)))]
    ex_html = []
    for r in picks:
        mid = r["mix_id"]
        base = d / "mixtures" / mid
        spectrogram_png([base / "mix.wav", base / "gt1.wav", base / "gt2.wav"],
                        ["mix", f"gt1 target: {r['target_class']}", f"gt2 interferer: {r['interferer_class']}"],
                        qdir / f"{mid}.png")
        players = "".join(f'<div><span>{lab}</span><audio controls preload="none" src="mixtures/{mid}/{f}.wav"></audio></div>'
                          for f, lab in (("mix", "mix"), ("gt1", "gt1 (target)"), ("gt2", "gt2 (interferer)")))
        ex_html.append(f"<section><h3>{mid} · {html.escape(r['target_class'])} + {html.escape(r['interferer_class'])} · "
                       f"TIR {r['tir_db']} dB · overlap {r['overlap_ratio']}</h3>"
                       f"<p class=prompt>prompt: “{html.escape(r['prompt_target'])}”</p>"
                       f"<div class=players>{players}</div><img src='qc/{mid}.png' alt='spectrograms'></section>")

    def table(dct, a, b):
        return "<table><tr><th>" + a + "</th><th>" + b + "</th></tr>" + "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>" for k, v in sorted(dct.items(), key=lambda x: str(x[0]))) + "</table>"

    manifest = json.load(open(d / "manifest.json", encoding="utf-8")) if (d / "manifest.json").exists() else {}
    checks_html = "".join(f"<tr class={'ok' if ok else 'bad'}><td>{'✔' if ok else '✘'}</td><td>{html.escape(n)}</td><td>{html.escape(str(det))}</td></tr>"
                          for n, ok, det in result["checks"])
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>QC – {html.escape(d.name)}</title>
<style>body{{font:14px/1.5 system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#16202c}}
h1{{margin:0}} .sub{{color:#5b6676}} table{{border-collapse:collapse;margin:6px 0 14px}} td,th{{border-bottom:1px solid #e3e7ec;padding:4px 10px;text-align:left}}
th{{background:#eef3fa}} tr.ok td:first-child{{color:#1a7f37;font-weight:700}} tr.bad td{{background:#fff0f0}} tr.bad td:first-child{{color:#c00;font-weight:700}}
.grid{{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start}} section{{border-top:1px solid #e3e7ec;padding:10px 0}} h3{{margin:4px 0;font-size:15px}}
.players{{display:flex;gap:16px;flex-wrap:wrap}} .players span{{display:block;font-size:12px;color:#5b6676}} audio{{width:280px}} img{{max-width:100%}}
.prompt{{margin:0 0 6px;color:#5b6676}} .verdict{{font-size:18px;font-weight:700;color:{'#1a7f37' if result['passed'] else '#c00'}}}</style></head><body>
<h1>{html.escape(d.name)}</h1><p class=sub>{st['n']} mixtures · built {html.escape(str(manifest.get('created_utc','')))} by {html.escape(str(manifest.get('created_by','')))} ·
content hash {html.escape(str(manifest.get('content_sha256',''))[:12])} · config hash {html.escape(str(manifest.get('config_hash','')))}</p>
<p class=verdict>{'All checks passed' if result['passed'] else 'Some checks failed'}</p>
<table><tr><th></th><th>check</th><th>detail</th></tr>{checks_html}</table>
<h2>Balance</h2><div class=grid>{table(st['target_counts'],'target','count')}{table(st['interferer_counts'],'interferer','count')}
{table(st['fold_counts'],'fold','count')}{table(st['split_counts'],'split','count')}</div>
<img src="qc/distributions.png" alt="distributions"><p class=sub>Mixtures with overlap below 0.2 (sources barely overlap in time): {', '.join(st['low_overlap']) or 'none'}</p>
<h2>Listen</h2>{''.join(ex_html)}</body></html>"""
    (d / "qc_report.html").write_text(page, encoding="utf-8")

    if manifest:
        manifest["qc"] = {"passed": result["passed"], "failed": [n for n, ok, _ in result["checks"] if not ok]}
        json.dump(manifest, open(d / "manifest.json", "w", encoding="utf-8"), indent=2)
    return d / "qc_report.html"
