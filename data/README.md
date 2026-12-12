# Adaptive ZeroSep – mixture dataset (v1)

100 two-source mixtures built from ESC-50, for running ZeroSep at different step budgets and scoring the outputs.

## Contents
```
data/
  mixtures/mix_001 … mix_100/
      mix.wav   the mixture (input to ZeroSep)
      gt1.wav   target source (what ZeroSep should extract)  -> reference for the metrics
      gt2.wav   interferer source
  metadata.csv       one row per mixture (columns below)
  build_config.json  exact settings used
scripts/build_mixtures.py   rebuilds this dataset from ESC-50
scripts/qc.py               quality checks (run from the repo root)
docs/qc_spectrograms.png    three example mixtures
```
All files: 16 kHz, mono, 16-bit PCM, 5.0 s. `mix = gt1 + gt2` (to within one 16-bit step).

## How to use with ZeroSep
For each row of `metadata.csv`: input `mixtures/<mix_id>/mix.wav`, text prompt `prompt_target`.
Save outputs as `outputs/<mix_id>/steps<N>_seed<S>.wav` and log the run in `runs.csv`
(`mix_id, steps, seed, output_path, runtime_s, gpu, timestamp`).

## metadata.csv columns
| column | meaning |
|---|---|
| mix_id | folder name |
| target_class / interferer_class | ESC-50 categories (never the same) |
| target_clip / interferer_clip | original ESC-50 file names |
| tir_db | target-to-interferer ratio: -5, 0 or +5 dB (35 / 35 / 30 mixtures) |
| prompt_target | text prompt for ZeroSep |
| prompt_interferer | prompt of the other source (for the contrastive score) |
| split | **empty for now** – set at milestone 2 (see below) |
| fold | ESC-50 fold, 20 mixtures per fold |
| target_active_s / interferer_active_s | seconds of actual sound in each clip |
| overlap_ratio | share of the target's active time that overlaps the interferer (median 0.97; mix_041 and mix_065 are below 0.2) |
| norm_gain | gain applied to reach a 0.9 peak (same for mix, gt1, gt2) |

## How the mixtures were made
- 12 categories: dog, rooster, cat, crying_baby, laughing, church_bells, clock_alarm, siren, car_horn, chirping_birds, rain, engine. Each is the target 8–9 times.
- Target and interferer clips come from the **same fold**, and every clip is used once (200 unique clips). ESC-50 keeps all takes of a source recording in one fold, so **splitting by fold keeps validation and test sources disjoint**.
- Clips with less than 1 s of sound are skipped. Loudness for the TIR is measured on active frames only (ESC-50 clips are often padded with silence). Achieved TIR is within 0.05 dB of the target.
- The mixture is normalized to a 0.9 peak, and the same gain is applied to gt1 and gt2.

## Validation / test split
Not fixed yet (to be decided after timing runs). Choose by fold, for example:
fold 1 → 20 validation / 80 test; folds 1–2 → 40 / 60. Fill the `split` column accordingly.

## Rebuild
```
git clone https://github.com/karolpiczak/ESC-50.git
pip install numpy scipy soundfile
python scripts/build_mixtures.py --esc50 ESC-50 --out data
```
Settings (categories, prompts, TIR levels, seed) are at the top of `build_mixtures.py`.

## License
ESC-50 is released under CC BY-NC 3.0 (K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", 2015). These mixtures are derived from it and are for non-commercial academic use.
