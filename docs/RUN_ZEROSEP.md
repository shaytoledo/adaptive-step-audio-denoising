# Running ZeroSep on the mixtures (local NVIDIA GPU)

`scripts/run_sep.py` separates every mixture of a dataset with ZeroSep for several step budgets and seeds,
and writes the files `evaluation/evaluate.py` scores. It gives ZeroSep only `mix.wav` and `prompt_target`
(AudioLDM-S full v2, DDPM, empty source prompt, guidance 1.0, ZeroSep commit `edda4ba`).

Tested on: any NVIDIA GPU with 8 GB (RTX 4060/4070 Laptop). About 2–7 s per run.

## Setup (Windows, once, ~5–6 GB download)

Keep this clone in a **short English path**. PyTorch fails to install under long paths (260-character limit):

```
mkdir C:\zs
cd C:\zs
git clone https://github.com/shaytoledo/adaptive-step-audio-denoising.git
cd adaptive-step-audio-denoising
powershell -ExecutionPolicy Bypass -File scripts\setup_zerosep.ps1
```

The script needs Python 3.11 (`winget install Python.Python.3.11` if `py -3.11 --version` fails). It creates
`.venv-zs\`, clones ZeroSep into `ZeroSep\` at the pinned commit, installs PyTorch 2.6 (CUDA 12.4) and the
packages in `requirements-zerosep.txt`, checks that PyTorch sees the GPU and runs the runner's self-test.

Linux/HPC: same steps by hand: `python3.11 -m venv .venv-zs`, then the three `pip install` lines from the script.

## Run

```
.venv-zs\Scripts\python.exe scripts\run_sep.py --dry-run --limit 3                     # what would run
.venv-zs\Scripts\python.exe scripts\run_sep.py --outputs outputs\pilot --ids mix_001 --steps 10 20 30 40 50 --seeds 0
.venv-zs\Scripts\python.exe evaluation\evaluate.py --outputs outputs\pilot --baseline steps50_seed0
```

Full study (100 mixtures × 5 budgets × 3 seeds = 1,500 runs, about 1.5–3 h):
```
.venv-zs\Scripts\python.exe scripts\run_sep.py --outputs outputs\esc50_v1 --steps 10 20 30 40 50 --seeds 0 1 2
.venv-zs\Scripts\python.exe evaluation\evaluate.py --outputs outputs\esc50_v1 --baseline steps50_seed0
```
Stopping (Ctrl+C) is safe: the next run skips finished files. `--split validation` / `--split test` once the
dataset has validation folds.

The first run downloads AudioLDM-S (~1–2 GB, to the Hugging Face cache) and the evaluator downloads the CLAP
checkpoint (~2 GB, to `~/.cache/clap`).

## Output
```
outputs/<name>/mix_001/steps10_seed0.wav   mono, 16 kHz, PCM16, same length as mix.wav
outputs/<name>/runs.csv                    mix_id, steps, seed, runtime_s, gpu, status, error ...
outputs/<name>/run_config.json, zerosep_commit.txt, pip_freeze.txt
```
`runtime_s` is GPU inference only (encode → inversion → separation → decode → vocoder, CUDA-synchronized),
without model loading and file I/O; each step budget is warmed up once first.
`outputs/` is not committed (see `.gitignore`). Share results via Drive.

## Check that your setup matches
With `--ids mix_001 --seeds 0`, the scores should be close to the pilot run on an RTX 4070 Laptop
(small differences between GPUs are normal):

| Steps | CLAP-T | CLAP-A | LPAPS | CLAP-T margin | Runtime (s) |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.4965 | 0.9384 | 2.8713 | 0.2712 | 1.97 |
| 20 | 0.4930 | 0.9273 | 2.8919 | 0.2943 | 2.79 |
| 30 | 0.5150 | 0.9065 | 3.1113 | 0.3013 | 3.58 |
| 40 | 0.4769 | 0.9351 | 3.0010 | 0.2896 | 4.39 |
| 50 | 0.4757 | 0.9265 | 2.9919 | 0.2932 | 5.27 |

## Analysis and controller signals

```
.venv-zs\Scripts\python.exe scripts\extra_signals.py  --outputs outputs\esc50_v1      # ~5 min, CLAP only
.venv-zs\Scripts\python.exe scripts\run_sep.py --outputs outputs\esc50_v1_conv --steps 10 20 --seeds 0 1 2 --convergence   # ~20 min
.venv-zs\Scripts\python.exe scripts\analyze_results.py --outputs outputs\esc50_v1 --convergence-from outputs\esc50_v1_conv
```
- `extra_signals.py` adds reference-free signals to every existing output: `open_margin` (target prompt vs the best of the
  other 49 ESC-50 prompts, no interferer label needed), `target_rank`, `sim_to_mix` (CLAP similarity to the mixture).
- `--convergence` logs how far the model's x0 prediction at 50/75/90 % of the separation trajectory is from the final
  latent (`convergence.csv`). With the same seeds the separated files are identical to the main run.
- `analyze_results.py` prints every budget vs 50 steps, the TIR breakdown, which signals tell clean from mixture, which
  predict the gain of rerunning at 50, and the controller under leave-one-fold-out validation; writes `metrics/analysis.xlsx`.

## Pipeline baselines and listening

```
.venv-zs\Scripts\python.exe scripts\pipeline_baseline.py                                   # ~3 min
.venv-zs\Scripts\python.exe evaluation\evaluate.py --outputs outputs\pipeline_ref --no-references
.venv-zs\Scripts\python.exe scripts\analyze_results.py --outputs outputs\esc50_v1 --pipeline-from outputs\pipeline_ref
.venv-zs\Scripts\python.exe scripts\listening_page.py                                       # then open outputs\listening.html
```
- `pipeline_baseline.py` passes gt1 and mix.wav through the VAE and vocoder with no separation. gt1 after the
  pipeline is the best score any ZeroSep output can reach; the mixture after the pipeline is the fair "did nothing".
- `listening_page.py` builds a page with 3 mixtures per TIR level (the same for everyone), players for the mixture,
  gt1, gt2, the pipeline ceiling and the outputs, and a short form; "Download answers" saves a CSV.
