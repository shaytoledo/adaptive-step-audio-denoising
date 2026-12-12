"""Audio helpers: loading with resampling, activity detection, loudness."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FRAME, HOP = 0.025, 0.010   # seconds


def load_resampled(path, sr_out):
    x, sr = sf.read(str(path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != sr_out:
        g = gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g)
    return x


def active_mask(x, sr, thr_db):
    """Frames within thr_db of the loudest frame count as 'active'.
    Returns (frame mask, sample mask)."""
    f, h = int(FRAME * sr), int(HOP * sr)
    n = 1 + max(0, (len(x) - f) // h)
    e = np.array([np.mean(x[i * h:i * h + f] ** 2) for i in range(n)]) + 1e-12
    edb = 10 * np.log10(e)
    fm = edb > edb.max() - thr_db
    sm = np.zeros(len(x), bool)
    for i in np.flatnonzero(fm):
        sm[i * h:i * h + f] = True
    return fm, sm


def active_rms(x, sm):
    return float(np.sqrt(np.mean(x[sm] ** 2))) if sm.any() else float(np.sqrt(np.mean(x ** 2)))


def overlap_ratio(fm_target, fm_interf):
    m = min(len(fm_target), len(fm_interf))
    return float((fm_target[:m] & fm_interf[:m]).sum() / max(1, fm_target[:m].sum()))
