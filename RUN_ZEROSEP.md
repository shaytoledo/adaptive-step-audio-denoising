# ZeroSep inference runner (local GPU verified)

This branch adds `scripts/run_sep.py` and `tests/test_run_sep.py`. The original dataset, builder and evaluator are unchanged.

## Local setup (Windows PowerShell)

From the repository root, use Python 3.11:

```powershell
python -m venv .venv
git clone https://github.com/WikiChao/ZeroSep.git ZeroSep
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r ZeroSep/requirements.txt "transformers<4.50" "diffusers==0.32.2"
.\.venv\Scripts\python.exe -m pip install -r evaluation/requirements.txt pandas
.\.venv\Scripts\python.exe -m pip install --no-deps laion_clap
```

The first run downloads AudioLDM-S. For the evaluator, if its CLAP checkpoint download fails, pre-download it:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; from pathlib import Path; hf_hub_download(repo_id='lukewys/laion_clap', filename='630k-audioset-best.pt', local_dir=str(Path.home()/'.cache/clap'))"
```

## Verified pilot

```powershell
.\.venv\Scripts\python.exe scripts/run_sep.py --dry-run --limit 1
.\.venv\Scripts\python.exe tests/test_run_sep.py
.\.venv\Scripts\python.exe scripts/run_sep.py --outputs outputs/pilot --ids mix_001 --steps 10 20 30 40 50 --seeds 0
.\.venv\Scripts\python.exe evaluation/evaluate.py --outputs outputs/pilot --baseline steps50_seed0
```

The script reads `metadata.csv` and passes only `mix.wav` and `prompt_target` to ZeroSep (AudioLDM-S, DDPM, default source prompt empty, guidance 1.0). It preserves IDs and audio length, writes mono 16 kHz PCM16 WAVs, checks the format and records synchronized inference runtime in `runs.csv`. It skips valid completed runs on resume and warms up once per step budget. Times exclude the initial model load and WAV serialization.

Verified on RTX 4070 Laptop GPU with 8 GB VRAM. One sample, mix_001, church bells + birds chirping, TIR +5 dB, seed 0.

| Steps | CLAP-T | CLAP-A | LPAPS | CLAP-T margin | Runtime (sec) |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.4965 | 0.9384 | 2.8713 | 0.2712 | 1.972 |
| 20 | 0.4930 | 0.9273 | 2.8919 | 0.2943 | 2.790 |
| 30 | 0.5150 | 0.9065 | 3.1113 | 0.3013 | 3.581 |
| 40 | 0.4769 | 0.9351 | 3.0010 | 0.2896 | 4.395 |
| 50 | 0.4757 | 0.9265 | 2.9919 | 0.2932 | 5.273 |

The pilot confirms execution and evaluation. It is not evidence of dataset-wide performance. The 10-step run preserves target semantics well and is faster, while 50 steps suppress the interferer more according to CLAP. The full dataset and validation/test study have NOT been run.

The accompanying `pilot_results.zip` contains the five real generated WAVs, run metadata, metrics CSV/XLSX and environment versions. Extract into the repo root to recreate the evaluator-compatible `outputs/pilot` directory. Original reference WAVs are already in `data/esc50_v1/mixtures/mix_001`.

The dataset split column is currently blank. Agree on validation/test folds before tuning or reporting held-out results. Use `--split validation` or `--split test` after assignment.
