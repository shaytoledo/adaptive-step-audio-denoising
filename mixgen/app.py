"""Browser interface (Gradio) for building and listening to mixture datasets.

Run from the repo root:   python app.py            (opens http://127.0.0.1:7860)
Options:                  --data DIR --esc50 PATH --port N --share
The interface only writes a config and calls the same builder as the command line,
so a dataset built here is identical to one built with `make_dataset.py build`.
"""
import argparse
import csv
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from .builder import BuildError, build, check
from .config import (ESC50_CATEGORIES, ESC50_PROMPTS, ConfigError, default_config, draw_categories, load_config,
                     save_config, validate)
from .esc50 import REPO_ROOT, default_cache_dir, download_esc50, find_esc50
from .qc import run_checks, spectrogram_png, write_report

LEVEL_CHOICES = ["-20", "-15", "-10", "-5", "0", "+5", "+10", "+15", "+20"]
FOLDS = ["1", "2", "3", "4", "5"]
N_PREVIEW = 4
TMP = Path(tempfile.mkdtemp(prefix="mixgen_ui_"))


# ---------- helpers ----------
STEP_NAMES = {"measuring ESC-50 clips (first time only)": "Measuring the ESC-50 clips (first time only, saved for next time)",
              "mixing": "Mixing and writing files"}


def _live(fn, title):
    """Run fn(say) in a thread and yield a status line every half second while it runs:
    what it is doing, a progress bar, the count and the elapsed time. The last item is
    ("done", result); an exception from fn is raised again here."""
    st = {"s": "", "a": 0, "b": 0}
    box = {}

    def say(step, a, b):
        st.update(s=step, a=a, b=b)

    def work():
        try:
            box["r"] = fn(say)
        except Exception as e:  # handed back to the caller below
            box["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t0 = time.time()
    while t.is_alive():
        t.join(0.5)
        el = int(time.time() - t0)
        if st["b"]:
            w = 24
            f = int(w * st["a"] / st["b"])
            pct = int(100 * st["a"] / st["b"])
            step = STEP_NAMES.get(st["s"], st["s"])
            yield ("busy", f"⏳ **{title}** · {step}  \n{'▰' * f}{'▱' * (w - f)} {pct}% "
                           f"({st['a']}/{st['b']}) · {el} s")
        else:
            yield ("busy", f"⏳ **{title}** · getting ready… {el} s")
    if "e" in box:
        raise box["e"]
    yield ("done", box["r"])


def _rows(df):
    """Gradio may hand a Dataframe back as pandas or as a list of lists."""
    if df is None:
        return []
    if hasattr(df, "values"):
        return [list(r) for r in df.values.tolist()]
    return [list(r) for r in df]


def prompt_table(selected, current=None):
    known = {str(r[0]): str(r[1]) for r in _rows(current) if r and r[0]}
    return [[c, known.get(c, ESC50_PROMPTS[c])] for c in selected]


def parse_pairs(text):
    pairs = []
    for chunk in (text or "").replace(";", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            parts = [p.strip() for p in chunk.split("-") if p.strip()]
            if len(parts) != 2:
                raise ConfigError(f"exclude pair '{chunk}' should look like rain-sea_waves")
            pairs.append(parts)
    return pairs


def ui_to_cfg(name, seed, cat_mode, cat_count, cat_seed, cats, prompts, tir_mode, levels, rmin, rmax, mpf, folds,
              vfolds, sr, peak, min_active, thr, min_overlap, excl):
    if cat_mode == "Random":
        cats = draw_categories(int(cat_count), int(cat_seed))
    cfg = default_config()
    table = {str(r[0]): str(r[1]) for r in _rows(prompts) if r and r[0]}
    cfg.update({
        "name": (name or "").strip(),
        "seed": int(seed),
        "sample_rate": int(sr),
        "folds": sorted(int(f) for f in folds),
        "mixtures_per_fold": int(mpf),
        "tir": {"mode": "levels" if tir_mode.startswith("Fixed") else "range",
                "levels": sorted(float(v) if "." in v else int(v) for v in levels),
                "range": [float(rmin), float(rmax)]},
        "peak": float(peak),
        "min_active_s": float(min_active),
        "active_threshold_db": float(thr),
        "min_overlap": float(min_overlap),
        "exclude_pairs": parse_pairs(excl),
        "validation_folds": sorted(int(f) for f in vfolds),
        "category_selection": {"mode": "random" if cat_mode == "Random" else "manual",
                               "count": int(cat_count), "seed": int(cat_seed)},
        "categories": {c: table.get(c, ESC50_PROMPTS[c]) for c in cats},
    })
    if float(thr).is_integer():
        cfg["active_threshold_db"] = int(thr)
    validate(cfg)
    return cfg


def summary(mpf, folds, vfolds, tir_mode, levels, rmin, rmax, cats, cat_mode, cat_seed):
    n = int(mpf) * len(folds)
    nv = int(mpf) * len([f for f in vfolds if f in folds])
    split = f"validation {nv} / test {n - nv}" if nv else "split left blank (choose validation folds to fill it)"
    tir = (f"levels {', '.join(levels) or '—'} dB" if tir_mode.startswith("Fixed")
           else f"random between {rmin:g} and {rmax:g} dB")
    how = f" (random draw #{int(cat_seed)})" if cat_mode == "Random" else ""
    return f"**{n} mixtures** · {len(cats)} categories{how} · TIR {tir} · {split}"


def checks_md(res):
    lines = ["| | check | detail |", "|---|---|---|"]
    for n, ok, det in res["checks"]:
        lines.append(f"| {'✅' if ok else '❌'} | {n} | {det} |")
    return "\n".join(lines)


def list_datasets(data_root):
    root = Path(data_root)
    found = [p for p in root.glob("*") if (p / "metadata.csv").exists()]
    found += [p for p in (root / "_preview").glob("*") if (p / "metadata.csv").exists()]
    return [str(p.relative_to(root)).replace("\\", "/") for p in sorted(found)]


def mix_view(dataset_dir, row):
    base = Path(dataset_dir) / "mixtures" / row["mix_id"]
    png = TMP / f"{Path(dataset_dir).name}_{row['mix_id']}.png"
    spectrogram_png([base / "mix.wav", base / "gt1.wav", base / "gt2.wav"],
                    ["mix", f"gt1 target: {row['target_class']}", f"gt2 interferer: {row['interferer_class']}"], png)
    title = (f"**{row['mix_id']}** · {row['target_class']} + {row['interferer_class']} · TIR {row['tir_db']} dB · "
             f"overlap {row['overlap_ratio']} · fold {row['fold']}{' · ' + row['split'] if row['split'] else ''}  \n"
             f"prompt: *{row['prompt_target']}*")
    return title, str(base / "mix.wav"), str(base / "gt1.wav"), str(base / "gt2.wav"), str(png)


# ---------- the interface ----------
def make_app(data_root="data", esc50=None):
    data_root = Path(data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    d = default_config()
    found = find_esc50(esc50)

    with gr.Blocks(title="Mixture dataset builder") as app:
        gr.Markdown("# Mixture dataset builder\nBuild two-source mixtures from ESC-50, listen to them, and save the "
                    "config to git so the team can rebuild the same dataset.")
        with gr.Tab("Build"):
            with gr.Row():
                name = gr.Textbox(label="Dataset name", value="my_dataset_v1", info="folder name under data/")
                seed = gr.Number(label="Seed", value=d["seed"], precision=0, info="same seed + config = same dataset")
                esc_path = gr.Textbox(label="ESC-50 folder", value=str(found or ""),
                                      placeholder=f"empty = download to {default_cache_dir()}")
            with gr.Row():
                dl_btn = gr.Button("Download ESC-50 (~600 MB)", size="sm")
                load_cfg = gr.UploadButton("📂 Load a config (.yaml)", file_types=[".yaml", ".yml"], size="sm")

            with gr.Row():
                cat_mode = gr.Radio(["Manual", "Random"], value="Manual", label="Choose categories",
                                    info="manual: tick them below; random: draw X of the 50 (same draw # = same categories)")
                cat_count = gr.Slider(2, len(ESC50_CATEGORIES), value=12, step=1, label="How many (X)", visible=False)
                cat_seed = gr.Number(value=0, precision=0, label="Draw #", visible=False)
                redraw = gr.Button("🎲 New draw", visible=False)
            cats = gr.CheckboxGroup(ESC50_CATEGORIES, value=list(d["categories"]), label="Categories",
                                    info="each selected category is used as target and as interferer")
            prompts = gr.Dataframe(value=prompt_table(list(d["categories"])), headers=["category", "prompt"],
                                   interactive=True, label="Text prompt for each category (editable)")

            with gr.Row():
                tir_mode = gr.Radio(["Fixed levels", "Random range"], value="Fixed levels", label="Target-to-interferer ratio (TIR)",
                                    info="fixed: the levels are spread evenly over the mixtures (one level = same for all); range: random per mixture")
                levels = gr.CheckboxGroup(LEVEL_CHOICES, value=["-5", "0", "+5"], label="Levels (dB)")
                rmin = gr.Slider(-20, 20, value=-10, step=0.5, label="Range min (dB)", visible=False)
                rmax = gr.Slider(-20, 20, value=5, step=0.5, label="Range max (dB)", visible=False)
            with gr.Row():
                mpf = gr.Slider(1, 40, value=d["mixtures_per_fold"], step=1, label="Mixtures per fold")
                folds = gr.CheckboxGroup(FOLDS, value=FOLDS, label="ESC-50 folds to use")
                vfolds = gr.CheckboxGroup(FOLDS, value=[], label="Validation folds (others = test)")
            info = gr.Markdown()
            with gr.Accordion("Advanced", open=False):
                with gr.Row():
                    sr = gr.Dropdown([16000, 22050, 24000, 44100], value=16000, label="Sample rate (Hz)", info="AudioLDM uses 16000")
                    peak = gr.Slider(0.5, 1.0, value=d["peak"], step=0.05, label="Mixture peak after normalization")
                    min_active = gr.Slider(0, 3, value=d["min_active_s"], step=0.1, label="Min seconds of sound per clip")
                with gr.Row():
                    thr = gr.Slider(20, 60, value=d["active_threshold_db"], step=1, label="Activity threshold (dB below loudest frame)")
                    min_overlap = gr.Slider(0, 1, value=0, step=0.05, label="Min overlap of target and interferer")
                    excl = gr.Textbox(label="Never mix these pairs", placeholder="rain-sea_waves, siren-clock_alarm")
            with gr.Row():
                check_btn = gr.Button("Check it fits", variant="secondary")
                prev_btn = gr.Button(f"Preview {N_PREVIEW} mixtures", variant="secondary")
                build_btn = gr.Button("Build dataset", variant="primary")
                save_btn = gr.Button("Save config")
            save_file = gr.File(label="Config file (put it in configs/datasets/ and commit)", visible=False)
            status = gr.Markdown()
            slots = []
            for k in range(N_PREVIEW):
                with gr.Group(visible=False) as grp:
                    t = gr.Markdown()
                    with gr.Row():
                        a1 = gr.Audio(label="mix", type="filepath")
                        a2 = gr.Audio(label="gt1 (target)", type="filepath")
                        a3 = gr.Audio(label="gt2 (interferer)", type="filepath")
                    im = gr.Image(type="filepath", show_label=False, height=200)
                slots.append((grp, t, a1, a2, a3, im))

        with gr.Tab("Listen") as listen_tab:
            with gr.Row():
                ds = gr.Dropdown(list_datasets(data_root), label="Dataset", scale=3)
                refresh = gr.Button("Refresh list", scale=1)
                qc_btn = gr.Button("Run quality checks", scale=1)
            table = gr.Dataframe(interactive=False, label="metadata.csv", max_height=260)
            with gr.Row():
                mix_id = gr.Dropdown([], label="Mixture", scale=3)
                prev_mix = gr.Button("◀ Previous", scale=1)
                next_mix = gr.Button("Next ▶", scale=1)
            l_title = gr.Markdown()
            with gr.Row():
                l1 = gr.Audio(label="mix", type="filepath")
                l2 = gr.Audio(label="gt1 (target)", type="filepath")
                l3 = gr.Audio(label="gt2 (interferer)", type="filepath")
            l_img = gr.Image(type="filepath", show_label=False, height=220)
            qc_out = gr.Markdown()

        cfg_inputs = [name, seed, cat_mode, cat_count, cat_seed, cats, prompts, tir_mode, levels, rmin, rmax, mpf, folds, vfolds,
                      sr, peak, min_active, thr, min_overlap, excl]
        sum_inputs = [mpf, folds, vfolds, tir_mode, levels, rmin, rmax, cats, cat_mode, cat_seed]

        # ----- build tab wiring -----
        for comp in sum_inputs:
            comp.change(summary, sum_inputs, info)
        app.load(summary, sum_inputs, info)
        cats.change(prompt_table, [cats, prompts], prompts)

        def apply_cat_mode(mode, count, draw):
            rnd = mode == "Random"
            sel = draw_categories(int(count), int(draw)) if rnd else gr.update()
            return (gr.update(visible=rnd), gr.update(visible=rnd), gr.update(visible=rnd),
                    gr.update(value=sel, interactive=not rnd) if rnd else gr.update(interactive=True))
        cat_mode.change(apply_cat_mode, [cat_mode, cat_count, cat_seed], [cat_count, cat_seed, redraw, cats])
        draw_inputs = [cat_mode, cat_count, cat_seed]
        cat_count.release(lambda m, c, s: draw_categories(int(c), int(s)) if m == "Random" else gr.update(), draw_inputs, cats)
        cat_seed.submit(lambda m, c, s: draw_categories(int(c), int(s)) if m == "Random" else gr.update(), draw_inputs, cats)
        cat_seed.blur(lambda m, c, s: draw_categories(int(c), int(s)) if m == "Random" else gr.update(), draw_inputs, cats)
        redraw.click(lambda c, s: (int(s) + 1, draw_categories(int(c), int(s) + 1)), [cat_count, cat_seed], [cat_seed, cats])
        tir_mode.change(lambda m: (gr.update(visible=m.startswith("Fixed")), gr.update(visible=not m.startswith("Fixed")),
                                   gr.update(visible=not m.startswith("Fixed"))), tir_mode, [levels, rmin, rmax])

        def do_download(progress=gr.Progress()):
            try:
                p = download_esc50(progress=lambda a, b: progress(a / max(b, 1), desc="downloading ESC-50"))
                return str(p), f"ESC-50 ready at `{p}`"
            except Exception as e:
                return "", f"❌ Download failed: {e}. Download it from GitHub manually and paste the folder path."
        dl_btn.click(do_download, None, [esc_path, status])

        def esc_root(path):
            root = find_esc50(path or None)
            if not root:
                raise BuildError("ESC-50 not found. Paste its folder path or press 'Download ESC-50'.")
            return root

        def do_preview(*vals):
            esc = vals[-1]
            hidden = [gr.update(visible=False)] + [gr.update()] * 5
            keep = [gr.update()] * (6 * N_PREVIEW)
            try:
                cfg = ui_to_cfg(*vals[:-1])
                root = esc_root(esc)
                for kind, val in _live(lambda say: build(cfg, root, data_root / "_preview", limit=N_PREVIEW,
                                                         overwrite=True, progress=say), "Building the preview"):
                    if kind == "busy":
                        yield [val] + keep
                    else:
                        out = val
            except (ConfigError, BuildError) as e:
                yield [f"❌ {e}"] + hidden * N_PREVIEW
                return
            with open(out / "metadata.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            outs = [f"✅ Preview of the first {len(rows)} mixtures is ready below. Listen, then press **Build dataset**."]
            for k in range(N_PREVIEW):
                if k < len(rows):
                    t, a1, a2, a3, im = mix_view(out, rows[k])
                    outs += [gr.update(visible=True), t, a1, a2, a3, im]
                else:
                    outs += hidden
            yield outs
        slot_outs = [c for s in slots for c in s]
        busy_btns = [check_btn, prev_btn, build_btn]

        def busy(msg):
            return lambda: [msg] + [gr.update(interactive=False)] * len(busy_btns)

        def idle():
            return [gr.update(interactive=True)] * len(busy_btns)

        prev_btn.click(busy("⏳ **Building the preview** · starting…"), None, [status] + busy_btns) \
            .then(do_preview, cfg_inputs + [esc_path], [status] + slot_outs) \
            .then(idle, None, busy_btns)

        def do_check(*vals):
            esc = vals[-1]
            try:
                cfg = ui_to_cfg(*vals[:-1])
                root = esc_root(esc)
                for kind, val in _live(lambda say: check(cfg, root, progress=say), "Checking"):
                    yield ("✅ " + val) if kind == "done" else val
            except (ConfigError, BuildError) as e:
                yield f"❌ {e}"
        check_btn.click(busy("⏳ **Checking** · starting…"), None, [status] + busy_btns) \
            .then(do_check, cfg_inputs + [esc_path], status) \
            .then(idle, None, busy_btns)

        def do_build(*vals):
            esc = vals[-1]
            try:
                cfg = ui_to_cfg(*vals[:-1])
                root = esc_root(esc)
                for kind, val in _live(lambda say: build(cfg, root, data_root, progress=say), "Building the dataset"):
                    if kind == "busy":
                        yield val, gr.update()
                    else:
                        out = val
            except (ConfigError, BuildError) as e:
                yield f"❌ {e}", gr.update()
                return
            yield "⏳ **Building the dataset** · running the quality checks…", gr.update()
            res = run_checks(out)
            rep = write_report(out, res)
            head = "✅ All checks passed" if res["passed"] else "⚠️ Some checks failed"
            msg = (f"### Built `{out}`\n{head}. Full report with audio: `{rep}`  \n"
                   f"Commit `configs/datasets/{cfg['name']}.yaml` (press **Save config**) so others can rebuild it.\n\n" + checks_md(res))
            yield msg, gr.update(choices=list_datasets(data_root), value=cfg["name"])
        build_btn.click(busy("⏳ **Building the dataset** · starting…"), None, [status] + busy_btns) \
            .then(do_build, cfg_inputs + [esc_path], [status, ds]) \
            .then(idle, None, busy_btns)

        def do_save(*vals):
            try:
                cfg = ui_to_cfg(*vals)
            except ConfigError as e:
                return f"❌ {e}", gr.update(visible=False)
            path = REPO_ROOT / "configs" / "datasets" / f"{cfg['name']}.yaml"
            save_config(cfg, path)
            return f"Saved `{path}`", gr.update(value=str(path), visible=True)
        save_btn.click(do_save, cfg_inputs, [status, save_file])

        def do_load(file):
            if not file:
                return [gr.update()] * len(cfg_inputs) + [""]
            try:
                c = load_config(file if isinstance(file, str) else file.name)
            except Exception as e:
                return [gr.update()] * len(cfg_inputs) + [f"❌ Could not load config: {e}"]
            t = c["tir"]
            fmt = lambda v: ("+" if v > 0 else "") + (str(int(v)) if float(v).is_integer() else str(v))
            sel = c.get("category_selection") or {}
            rnd = sel.get("mode") == "random"
            return [c["name"], c["seed"], "Random" if rnd else "Manual", gr.update(value=sel.get("count", 12), visible=rnd),
                    gr.update(value=sel.get("seed", 0), visible=rnd), gr.update(value=list(c["categories"]), interactive=not rnd),
                    [[k, v] for k, v in c["categories"].items()],
                    "Fixed levels" if t["mode"] == "levels" else "Random range", [fmt(v) for v in t["levels"]],
                    t["range"][0], t["range"][1], c["mixtures_per_fold"], [str(f) for f in c["folds"]],
                    [str(f) for f in c.get("validation_folds") or []], c["sample_rate"], c["peak"], c["min_active_s"],
                    c["active_threshold_db"], c.get("min_overlap", 0),
                    ", ".join("-".join(p) for p in c.get("exclude_pairs") or []), f"Loaded config `{c['name']}`"]
        load_cfg.upload(do_load, load_cfg, cfg_inputs + [status])

        # ----- listen tab wiring -----
        def pick_dataset(name):
            if not name:
                return None, gr.update(choices=[], value=None)
            with open(data_root / name / "metadata.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            ids = [r["mix_id"] for r in rows]
            return pd.DataFrame(rows), gr.update(choices=ids, value=ids[0] if ids else None)
        ds.change(pick_dataset, ds, [table, mix_id])
        # the dropdown starts with the first dataset already selected, which fires no change event,
        # so load it when the page opens
        app.load(pick_dataset, ds, [table, mix_id])
        refresh.click(lambda: gr.update(choices=list_datasets(data_root)), None, ds)

        def show_mix(name, mid):
            if not name or not mid:
                return "", None, None, None, None
            with open(data_root / name / "metadata.csv", newline="", encoding="utf-8") as f:
                row = next(r for r in csv.DictReader(f) if r["mix_id"] == mid)
            return mix_view(data_root / name, row)
        mix_id.change(show_mix, [ds, mix_id], [l_title, l1, l2, l3, l_img])
        # Players filled while the tab was hidden can come up without a waveform in some browsers.
        # Reload them whenever the tab is opened, so the waveform is drawn while it is visible.
        listen_tab.select(lambda: (None, None, None), None, [l1, l2, l3]) \
            .then(show_mix, [ds, mix_id], [l_title, l1, l2, l3, l_img])

        def step(name, mid, delta):
            if not name or not mid:
                return gr.update()
            with open(data_root / name / "metadata.csv", newline="", encoding="utf-8") as f:
                ids = [r["mix_id"] for r in csv.DictReader(f)]
            return ids[(ids.index(mid) + delta) % len(ids)]
        prev_mix.click(lambda n, m: step(n, m, -1), [ds, mix_id], mix_id)
        next_mix.click(lambda n, m: step(n, m, 1), [ds, mix_id], mix_id)

        def do_qc(name):
            if not name:
                return "Choose a dataset first."
            res = run_checks(data_root / name)
            rep = write_report(data_root / name, res)
            return ("✅ All checks passed" if res["passed"] else "⚠️ Some checks failed") + f" · report: `{rep}`\n\n" + checks_md(res)
        qc_btn.click(do_qc, ds, qc_out)

    return app, data_root


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mixture dataset builder (browser interface)")
    ap.add_argument("--data", default=str(REPO_ROOT / "data"), help="datasets folder (default: data/ in the repo)")
    ap.add_argument("--esc50", help="path to ESC-50 (default: find it or download from the interface)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public link (e.g. on Colab/HPC)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    app, data_root = make_app(a.data, a.esc50)
    app.queue().launch(server_port=a.port, share=a.share, inbrowser=not a.no_browser,
                       allowed_paths=[str(data_root), str(TMP)])
