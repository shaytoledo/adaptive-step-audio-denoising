"""Extra reference-free controller signals, computed with the evaluator's CLAP model on files that already exist.

For every separated file (and for gt1.wav / mix.wav as references):
    open_margin  CLAP-T(output, target prompt) minus the highest CLAP-T over the other 49 ESC-50 class prompts.
                 Like clap_t_margin, but it does not need to know which sound is the interferer.
    target_rank  rank of the target prompt among all 50 class prompts (1 = the output matches the target best).
    sim_to_mix   CLAP cosine similarity between the output and its mixture. Close to 1 = the output still
                 sounds like the mixture, i.e. little was separated.
None of them uses gt1/gt2, so a controller may use them. Takes ~3-5 min for 1,700 files on a laptop GPU.

Writes <outputs>/metrics/extra_signals.csv (resumes if interrupted). Then:
    python scripts/analyze_results.py --outputs outputs/esc50_v1

Usage (repo root, ZeroSep environment):
    .venv-zs\\Scripts\\python.exe scripts\\extra_signals.py --outputs outputs\\esc50_v1
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
from mixgen.config import ESC50_PROMPTS  # noqa: E402

FIELDS = ["mix_id", "variant", "clap_t", "open_margin", "best_other_class", "target_rank", "sim_to_mix"]


def collect(outputs, dataset, meta):
    """(mix_id, variant, wav path) for gt1/mix references and every <mix_id>/<variant>.wav output."""
    items = []
    for mid in sorted(meta.index):
        d = Path(outputs) / mid
        if not d.is_dir():
            continue
        items.append((mid, "_ref_gt1", Path(dataset) / "mixtures" / mid / "gt1.wav"))
        items.append((mid, "_ref_mix", Path(dataset) / "mixtures" / mid / "mix.wav"))
        for w in sorted(d.glob("*.wav")):
            if not w.name.endswith(".part.wav"):
                items.append((mid, w.stem, w))
    return items


def signals(audio_emb, text_mat, classes, target_class, target_prompt_emb, mix_emb):
    """Pure numpy: all embeddings L2-normalised. text_mat rows follow `classes`."""
    sims = text_mat @ audio_emb
    t = float(target_prompt_emb @ audio_emb)
    others = [(float(s), c) for s, c in zip(sims, classes) if c != target_class]
    best, best_c = max(others)
    rank = 1 + sum(1 for s, _ in others if s > t)
    return dict(clap_t=t, open_margin=t - best, best_other_class=best_c, target_rank=rank,
                sim_to_mix=float(mix_emb @ audio_emb))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--dataset", default="data/esc50_v1")
    args = ap.parse_args(argv)
    outputs, dataset = (ROOT / args.outputs).resolve(), (ROOT / args.dataset).resolve()
    meta = pd.read_csv(dataset / "metadata.csv").set_index("mix_id")
    items = collect(outputs, dataset, meta)
    if not items:
        sys.exit(f"No <mix_id>/*.wav found under {outputs}")

    out_csv = outputs / "metrics" / "extra_signals.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        done = {(r["mix_id"], r["variant"]) for r in csv.DictReader(open(out_csv, newline="", encoding="utf-8"))}
    todo = [i for i in items if (i[0], i[1]) not in done]
    print(f"{len(items)} files, {len(done)} already scored, {len(todo)} to score -> {out_csv}")
    if not todo:
        return 0

    from metrics import Scorer
    s = Scorer()
    classes = sorted(ESC50_PROMPTS)
    text_mat = np.stack([s.text_emb(ESC50_PROMPTS[c]) for c in classes])
    new = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for k, (mid, variant, wav) in enumerate(todo, 1):
            m = meta.loc[mid]
            mix = dataset / "mixtures" / mid / "mix.wav"
            r = signals(s.audio_emb(wav, cache_key=str(wav) if variant.startswith("_ref") else None), text_mat,
                        classes, m.target_class, s.text_emb(m.prompt_target), s.audio_emb(mix, cache_key=str(mix)))
            w.writerow({"mix_id": mid, "variant": variant, **{key: (round(v, 6) if isinstance(v, float) else v)
                                                              for key, v in r.items()}})
            print(f"\r[{k}/{len(todo)}] {mid} {variant:<16}", end="", flush=True)
    print(f"\nDone -> {out_csv}\nNext: python scripts/analyze_results.py --outputs {args.outputs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
