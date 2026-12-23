"""Pipeline baselines: gt1 and mix.wav passed through AudioLDM's VAE and vocoder, with no separation.

Every ZeroSep output goes through the VAE and the vocoder, so it can never match gt1 exactly. These two files show
what that costs on their own:
    _ref_pipe_gt1.wav   the clean target after the pipeline = the best score a separated output can reach
    _ref_pipe_mix.wav   the mixture after the pipeline      = "did nothing", measured fairly
Written to <outputs>/<mix_id>/ (default outputs/pipeline_ref). Deterministic (VAE mean, no noise). ~2-3 min.

Then score them and add them to the analysis:
    python evaluation/evaluate.py --outputs outputs/pipeline_ref --no-references
    python scripts/analyze_results.py --outputs outputs/esc50_v1 --pipeline-from outputs/pipeline_ref
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_sep as rs  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "esc50_v1"))
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "pipeline_ref"))
    ap.add_argument("--zerosep", default=str(ROOT / "ZeroSep"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    rows = rs.select(rs.read_meta(args.dataset), limit=args.limit)
    jobs = []
    for r in rows:
        d = Path(args.dataset) / "mixtures" / r["mix_id"]
        n = sf.info(str(d / "mix.wav")).frames
        for src, name in (("gt1.wav", "_ref_pipe_gt1"), ("mix.wav", "_ref_pipe_mix")):
            out = Path(args.outputs) / r["mix_id"] / f"{name}.wav"
            if not rs.valid_output(out, n):
                jobs.append((d / src, out, n))
    print(f"{len(rows)} mixtures, {len(jobs)} files to make -> {args.outputs}")
    if not jobs:
        return 0
    zs = rs.ZeroSep(args.zerosep)
    print(f"Model ready on {zs.gpu}")
    for k, (src, out, n) in enumerate(jobs, 1):
        rs.write_wav(out, zs.reconstruct(src), n)
        print(f"\r[{k}/{len(jobs)}] {out.parent.name}/{out.name}", end="", flush=True)
    print(f"\nDone. Next: python evaluation/evaluate.py --outputs {args.outputs} --no-references")
    return 0


if __name__ == "__main__":
    sys.exit(main())
