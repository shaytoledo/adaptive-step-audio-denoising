# Datasets

Each folder is one dataset, built by `mixgen` from a config in `configs/datasets/`:

```
data/<name>/
  mixtures/<mix_id>/mix.wav   the mixture (input to ZeroSep)
                    gt1.wav   target source (reference for the metrics)
                    gt2.wav   interferer source
  metadata.csv      one row per mixture (columns below)
  config.yaml       the exact recipe; rebuild with: python make_dataset.py build configs/datasets/<name>.yaml
  manifest.json     who built it, when, code version, and content_sha256 (same hash = same dataset)
  qc_report.html    quality checks, balance tables and audio players (open in a browser)
```
All files are mono 16-bit PCM WAV, 5 s; `mix = gt1 + gt2`.

## Datasets
| name | mixtures | categories | TIR | notes |
|---|---|---|---|---|
| esc50_v1 | 100 (20 per fold) | 12 | -5 / 0 / +5 dB (35 / 35 / 30) | split column blank: choose validation folds after timing runs |
| esc50_v1_synthetic | 20 of esc50_v1 x 7 levels = 140 files | – | – | not mixtures: fake separation outputs `A%*gt1 + B%*gt2` for testing the metrics; `samples.xlsx` explains every file, `metrics/` has the scores. Built by `evaluation/make_synthetic_outputs.py` |

## metadata.csv columns
| column | meaning |
|---|---|
| mix_id | folder name |
| target_class / interferer_class | ESC-50 categories (never the same) |
| target_clip / interferer_clip | original ESC-50 file names |
| tir_db | target-to-interferer ratio in dB, measured on the parts of each clip that contain sound |
| prompt_target | text prompt for ZeroSep |
| prompt_interferer | prompt of the other source (for a contrastive score) |
| split | validation / test, or blank if not chosen yet |
| fold | ESC-50 fold. Both clips of a mixture come from the same fold, so splitting by fold keeps sources disjoint |
| target_active_s / interferer_active_s | seconds of actual sound in each clip |
| overlap_ratio | share of the target's sound that overlaps the interferer in time |
| norm_gain | gain applied to reach the configured peak (same for mix, gt1, gt2) |

## For the ZeroSep runs
Input `data/<name>/mixtures/<mix_id>/mix.wav` with prompt `prompt_target`. Save outputs as
`outputs/<name>/<mix_id>/steps<N>_seed<S>.wav` (not in git) and log `runs.csv`
(`mix_id, steps, seed, output_path, runtime_s, gpu, timestamp`).

ESC-50 is CC BY-NC 3.0 (K. J. Piczak, 2015); these mixtures are for non-commercial academic use.
