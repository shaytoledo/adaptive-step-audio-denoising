"""Audio separation metrics: CLAP-T, CLAP-A, LPAPS (as in the ZeroSep evaluation code) + SI-SDR.

The CLAP model is LAION-CLAP "630k-audioset", fusion disabled, HTSAT-tiny audio tower: the same
checkpoint the official ZeroSep evaluation uses (github.com/WikiChao/ZeroSep, evals/audio_metrics).
LPAPS is a line-by-line port of their evals/audio_metrics/lpaps.py, so numbers are on the same scale
as the paper's tables.

    from evaluation.metrics import Scorer
    s = Scorer()                         # downloads the checkpoint once (~630 MB) to ~/.cache/clap
    s.clap_t("out.wav", "A dog barking")
    s.clap_a("out.wav", "gt1.wav")
    s.lpaps("gt1.wav", "out.wav")
    si_sdr("out.wav", "gt1.wav")
"""
import os
import urllib.request
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

CLAP_SR = 48_000
CKPT_NAME = "630k-audioset-best.pt"
CKPT_URL = f"https://huggingface.co/lukewys/laion_clap/resolve/main/{CKPT_NAME}"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- audio io
def load_mono(path, sr_out=None):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr_out and sr != sr_out:
        g = gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g).astype(np.float32)
        sr = sr_out
    return x, sr


def _as48k(a):
    """path or (np array @48k) -> np.float32 @48k"""
    if isinstance(a, (str, os.PathLike)):
        return load_mono(a, CLAP_SR)[0]
    return np.asarray(a, dtype=np.float32)


# ---------------------------------------------------------------- SI-SDR
def si_sdr(est, ref, sr=None):
    """Scale-invariant SDR in dB (Le Roux et al. 2019). Higher is better.
    est/ref: paths or arrays at the same sample rate."""
    if isinstance(est, (str, os.PathLike)):
        est, _ = load_mono(est)
    if isinstance(ref, (str, os.PathLike)):
        ref, _ = load_mono(ref)
    n = min(len(est), len(ref))
    est, ref = est[:n].astype(np.float64), ref[:n].astype(np.float64)
    est, ref = est - est.mean(), ref - ref.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((np.sum(target ** 2) + 1e-12) / (np.sum(noise ** 2) + 1e-12)))


# ---------------------------------------------------------------- CLAP
def checkpoint_path():
    d = Path(os.environ.get("CLAP_CKPT_DIR", Path.home() / ".cache" / "clap"))
    p = d / CKPT_NAME
    if not p.exists():
        d.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CKPT_NAME} (~630 MB) to {d} ...")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(CKPT_URL, tmp)
        tmp.rename(p)
    return p


def load_clap():
    import laion_clap
    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-tiny", device=DEVICE)
    ckpt = torch.load(checkpoint_path(), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    # newer transformers versions do not keep this buffer in the state dict
    sd.pop("text_branch.embeddings.position_ids", None)
    missing, unexpected = model.model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if "position_ids" not in k]
    if bad or unexpected:
        raise RuntimeError(f"CLAP checkpoint mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
    model.eval()
    return model


class Scorer:
    """Loads CLAP once; caches embeddings of references and prompts."""

    def __init__(self):
        self.clap = load_clap()
        self.branch = self.clap.model.audio_branch
        self._emb_cache, self._feat_cache = {}, {}

    # --- embeddings
    @torch.inference_mode()
    def audio_emb(self, audio, cache_key=None):
        if cache_key is not None and cache_key in self._emb_cache:
            return self._emb_cache[cache_key]
        x = _as48k(audio)[None, :]
        e = self.clap.get_audio_embedding_from_data(x=x, use_tensor=False)[0]
        e = e / (np.linalg.norm(e) + 1e-12)
        if cache_key is not None:
            self._emb_cache[cache_key] = e
        return e

    @lru_cache(maxsize=None)
    def text_emb(self, prompt):
        with torch.inference_mode():
            e = self.clap.get_text_embedding([prompt, ""], use_tensor=False)[0]   # batch of 2: laion_clap squeezes size 1
        return e / (np.linalg.norm(e) + 1e-12)

    # --- CLAP-T: audio vs text prompt (cosine similarity)
    def clap_t(self, audio, prompt):
        return float(np.dot(self.audio_emb(audio), self.text_emb(prompt)))

    # --- CLAP-A: audio vs reference audio (cosine similarity)
    def clap_a(self, audio, ref, ref_key=None):
        return float(np.dot(self.audio_emb(audio), self.audio_emb(ref, cache_key=ref_key or str(ref))))

    # --- LPAPS: port of ZeroSep evals/audio_metrics/lpaps.py
    @torch.inference_mode()
    def _features(self, audio, cache_key=None):
        if cache_key is not None and cache_key in self._feat_cache:
            return self._feat_cache[cache_key]
        b = self.branch
        wav = torch.from_numpy(_as48k(audio))[None, :].to(DEVICE)
        x = b.spectrogram_extractor(wav)
        x = b.logmel_extractor(x)
        x = x.transpose(1, 3)
        x = b.bn0(x)
        x = x.transpose(1, 3)
        x = b.reshape_wav2img(x)
        x = b.patch_embed(x, longer_idx=None)
        if getattr(b, "ape", False):
            x = x + b.absolute_pos_embed
        x = b.pos_drop(x)
        outs = []
        for layer in b.layers:
            x, _ = layer(x)
            outs.append(x)
        if cache_key is not None:
            self._feat_cache[cache_key] = outs
        return outs

    def lpaps(self, ref, audio, ref_key=None):
        fa = self._features(ref, cache_key=ref_key or str(ref))
        fb = self._features(audio)
        val = 0.0
        for a, b in zip(fa, fb):
            na = a / (torch.sqrt(torch.sum(a ** 2, dim=1, keepdim=True)) + 1e-10)
            nb = b / (torch.sqrt(torch.sum(b ** 2, dim=1, keepdim=True)) + 1e-10)
            d = (na - nb) ** 2
            val += d.sum(dim=1, keepdim=True).mean([1, 2]).item()
        return float(val)
