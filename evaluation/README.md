# evaluation – metrics for the step-budget study

```
make_synthetic_outputs.py   fake "separation outputs" (blends of gt1 and gt2) for testing the metrics
metrics.py                  CLAP-T, CLAP-A, LPAPS (same checkpoint and code as the ZeroSep evaluation) + SI-SDR
evaluate.py                 scores a folder of outputs -> metrics/results.csv + results.xlsx
requirements.txt            extra packages for the metrics (on top of the repo requirements)
```

## Install (once)
```
py -m venv --system-site-packages .venv          # Windows; Mac/Linux/HPC: python3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r evaluation/requirements.txt
pip install --no-deps laion_clap
```
`laion_clap` is installed with `--no-deps` because its pinned versions do not install on Python 3.12+.
The first run downloads the CLAP checkpoint `630k-audioset-best.pt` (1.9 GB) to `~/.cache/clap`
(set `CLAP_CKPT_DIR` to put it elsewhere, e.g. on HPC scratch). It runs on CPU (~1.7 s per file) or GPU.

## Synthetic samples (until ZeroSep outputs exist)
```
python evaluation/make_synthetic_outputs.py            # 20 mixtures (4 per fold) x 7 levels = 140 files
python evaluation/make_synthetic_outputs.py --per-fold 20 --levels 100 90 80 70 60 50 20 0
```
`output = A% * gt1 + B% * gt2`, A = target, B = interferer. File `data/esc50_v1_synthetic/mix_001/a080_b020.wav`
= 80% target + 20% interferer of mix_001. `samples.xlsx` lists every file with the names of A and B
(ESC-50 class, clip, prompt), their percentages, the mixture TIR and the resulting target-to-interferer ratio.

| level | meaning |
|---|---|
| a100_b000 | perfect separation (ceiling) |
| a090_b010 / a080_b020 / a070_b030 | good → medium separation, increasing leakage |
| a050_b050 | the mixture itself at half level: no separation |
| a020_b080 / a000_b100 | failure: mostly / only the wrong source (floor) |

## Scoring
```
python evaluation/evaluate.py --outputs data/esc50_v1_synthetic
python evaluation/evaluate.py --outputs outputs/esc50_v1 --baseline steps50_seed0     # ZeroSep runs
```
Every `<outputs>/<mix_id>/<variant>.wav` is scored against `data/esc50_v1/mixtures/<mix_id>/gt1.wav` and
`prompt_target`. `gt1` and `mix` are scored too (`_ref_gt1`, `_ref_mix`), giving each mixture's ceiling and
starting point. `results.xlsx` sheets: README, per_file, summary (mean/std per variant), normalized
(0 = as good as the mixture, 1 = as good as the clean source), vs_baseline (with `--baseline`: difference
from the 50-step run per mixture), sanity (synthetic only).

## The metrics
No paper gives an absolute "good enough" value for any of them; the proposal picks the step budget and the
CLAP-T threshold on the validation set. The ranges below are anchors: the ZeroSep paper (Table 1, AudioLDM2-L)
and our synthetic run on esc50_v1 (20 mixtures, mean).

| metric | what it measures | better | needs reference? | ZeroSep paper (MUSIC / AVE) | ours: clean gt1 | ours: 80/20 | ours: mixture | ours: wrong source |
|---|---|---|---|---|---|---|---|---|
| **CLAP-T** | cosine similarity between the output's CLAP audio embedding and the CLAP text embedding of `prompt_target` | higher | no (text only) | 0.271 / -0.001 | 0.50 | 0.42 | 0.36 | 0.03 |
| CLAP-T margin | CLAP-T(target prompt) − CLAP-T(interferer prompt) | higher | no | – | 0.44 | 0.14 | -0.02 | -0.43 |
| **CLAP-A** | cosine similarity between CLAP audio embeddings of output and gt1 | higher | yes | 0.615 / 0.442 | 1.00 | 0.72 | 0.58 | 0.17 |
| **LPAPS** | LPIPS-style distance over the 4 CLAP (HTSAT) layer feature maps of output vs gt1 | lower | yes | 4.669 / 4.537 | 0.00 | 2.09 | 3.17 | 5.65 |
| SI-SDR (dB) | waveform-level, scale-invariant signal-to-error ratio | higher | yes | not reported | ≥100 (identical) | 10.9 | -1.1 | -59 |

CLAP checkpoint: LAION-CLAP `630k-audioset`, fusion off, audio resampled to 48 kHz: the setting of the official
ZeroSep evaluation code (`evals/audio_metrics`). LPAPS is a direct port of their `lpaps.py`.

### What the synthetic run shows (sanity sheet)
Spearman correlation between target % and the metric, per mixture (1 = ranks all 7 levels correctly):

| metric | mean | worst mixture | perfectly ordered |
|---|---|---|---|
| LPAPS | 1.000 | 1.000 | 20/20 |
| SI-SDR | 1.000 | 1.000 | 20/20 |
| CLAP-T margin | 0.995 | 0.893 | 19/20 |
| CLAP-A | 0.988 | 0.893 | 17/20 |
| CLAP-T | 0.879 | -0.036 | 8/20 |

- **CLAP-T alone is a weak controller signal.** It often scores the mixture almost as high as the clean source,
  because the mixture still contains the target sound (the concern already noted in the proposal). The
  **CLAP-T margin** (target prompt minus interferer prompt) needs no reference either and ranks the levels
  almost perfectly. Worth considering as the controller score, or reporting next to CLAP-T.
- **Do not compare our LPAPS/CLAP-A to the paper's absolute numbers.** Our blends are exact waveforms; ZeroSep
  output passes through the VAE + vocoder, which changes phase and fine detail. That is why the paper's *good*
  outputs have LPAPS ≈ 4.6, worse than our untouched mixture (3.2), and why SI-SDR of real outputs will be very
  low. Judge real runs relative to the 50-step run (`--baseline`) and to `_ref_mix`, not to these anchors.
- The `normalized` sheet averages per-mixture ratios, so it is unstable when gt1 and mix score almost the
  same (e.g. CLAP-T of `a000_b100`). Use it for the good-separation levels only.
