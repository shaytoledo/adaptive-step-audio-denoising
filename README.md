# adaptive-step-audio-denoising
BGU GenAI course project: adaptive diffusion step count for audio denoising (20 vs 50 steps, metric-based early stop)

## Repository structure
```
mixgen/              dataset builder: core, command line, browser interface, quality checks
evaluation/          metrics (CLAP-T, CLAP-A, LPAPS, SI-SDR) and synthetic test outputs
make_dataset.py      command line entry point
app.py               browser interface entry point
configs/datasets/    one YAML "recipe" per dataset (commit these)
data/                built datasets (see data/README.md)
tests/               test_reproduce.py: checks esc50_v1 is still rebuilt byte for byte
docs/                submitted project proposal, team work plan
```

## Status
- [x] Mixture dataset esc50_v1 – 100 mixtures, 12 categories, TIR -5 / 0 / +5 dB, split column blank (choose validation folds after timing runs)
- [x] mixgen – build more datasets from a config or in the browser, with listening and quality checks
- [ ] ZeroSep runs at 10 / 20 / 30 / 40 / 50 steps on HPC
- [x] Metrics code (LPAPS, CLAP-T, CLAP-A, SI-SDR) tested on synthetic outputs `esc50_v1_synthetic`: see [evaluation/README.md](evaluation/README.md)
- [ ] Quality-vs-runtime analysis on real ZeroSep outputs

## Building datasets with mixgen

### Install (once)
Python 3.9 or newer. From the repo folder:

| | |
|---|---|
| Windows (PowerShell) | `py -m venv .venv` then `.venv\Scripts\activate` then `pip install -r requirements.txt` |
| Mac / Linux / HPC | `python3 -m venv .venv` then `source .venv/bin/activate` then `pip install -r requirements.txt` |

ESC-50 (~600 MB) is downloaded automatically the first time it is needed, to `~/.mixgen/ESC-50`
(on Windows `C:\Users\<you>\.mixgen\ESC-50`). If you already have it, pass `--esc50 PATH` or set `MIXGEN_ESC50`.

### Browser interface
```
python app.py
```
Opens http://127.0.0.1:7860. **Build** tab: choose categories by hand or draw X of them at random (🎲 for another draw), edit prompts, TIR (fixed levels or a random range),
mixtures per fold, folds and validation folds, then **Check it fits** (says what is short and how many mixtures would fit), **Preview** 4 mixtures to listen,
**Build dataset**, and **Save config**. Preview and Build check first, so nothing is written if the request doesn't fit.
The first check measures the ESC-50 clips (~30 s); the result is cached in `~/.mixgen`, so later checks are instant. **Listen** tab: pick a dataset, step through mixtures and hear mix / gt1 / gt2 with spectrograms,
and run the quality checks.

On HPC (no screen): run `python app.py --no-browser` on the node and forward the port from your laptop with
`ssh -L 7860:localhost:7860 <user>@<hpc-host>`, then open http://127.0.0.1:7860 locally.
`--share` creates a temporary public link instead, if the cluster allows outgoing connections.

### Command line
```
python make_dataset.py init my_set                              # starter config in configs/datasets/my_set.yaml
python make_dataset.py check   configs/datasets/my_set.yaml     # enough clips? if not: what is short and how many fit
python make_dataset.py preview configs/datasets/my_set.yaml     # first 4 mixtures -> data/_preview/my_set
python make_dataset.py build   configs/datasets/my_set.yaml     # full dataset -> data/my_set + qc_report.html
python make_dataset.py qc data/my_set                           # re-run the checks
python make_dataset.py categories                               # the 50 ESC-50 categories and default prompts
```

### Config fields
| field | meaning |
|---|---|
| name | dataset folder name under data/ |
| seed | same seed + same config = byte-identical dataset |
| sample_rate | Hz; AudioLDM (ZeroSep) uses 16000 |
| folds | ESC-50 folds to build from (1-5) |
| mixtures_per_fold | mixtures built from each fold (each fold has 8 clips per category) |
| tir.mode | `levels`: the values in tir.levels are spread evenly (one value = the same level for all); `range`: each mixture gets a random TIR in tir.range |
| peak | mixture peak after normalization; gt1/gt2 get the same gain |
| min_active_s | skip clips with less sound than this (seconds) |
| active_threshold_db | frames within this many dB of a clip's loudest frame count as sound |
| min_overlap | minimum share of the target's sound that overlaps the interferer (0 = no constraint) |
| exclude_pairs | category pairs never mixed together, e.g. `[[rain, sea_waves]]` |
| validation_folds | folds marked `validation` in metadata.csv, the rest `test`; empty = blank |
| category_selection.mode | `manual`: use `categories` as listed; `random`: draw `count` of the 50 categories |
| category_selection.count / seed | random mode: how many categories, and which draw (same seed = same categories on any machine) |
| categories | ESC-50 category -> text prompt for ZeroSep. In random mode it is filled with the drawn categories (prompts you give for drawn categories are kept) |

### Team rules
- A dataset is defined by its config: commit `configs/datasets/<name>.yaml` together with (or instead of) `data/<name>/`.
- Never edit files inside `data/<name>/` by hand; change the config and rebuild under a new name (e.g. `_v2`).
- Two people have the same dataset if `content_sha256` in their `manifest.json` matches.
- After changing anything in `mixgen/`, run `python tests/test_reproduce.py` – it must print PASS.
