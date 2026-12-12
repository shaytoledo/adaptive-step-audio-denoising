# adaptive-step-audio-denoising
BGU GenAI course project: adaptive diffusion step count for audio denoising (20 vs 50 steps, metric-based early stop)

## Repository structure
```
data/        100 two-source mixtures from ESC-50 + metadata.csv  (see data/README.md)
scripts/     build_mixtures.py (rebuild the dataset), qc.py (quality checks)
docs/        submitted project proposal, team work plan, example spectrograms
```

## Status
- [x] Mixture dataset v1 – 100 mixtures, 12 categories, TIR -5 / 0 / +5 dB, split column left empty (choose validation folds after timing runs)
- [ ] ZeroSep runs at 10 / 20 / 30 / 40 / 50 steps on HPC
- [ ] Metrics (LPAPS, CLAP-T, CLAP-A) and quality-vs-runtime analysis
