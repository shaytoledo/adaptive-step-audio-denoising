"""Run ZeroSep (AudioLDM-S, DDPM inversion) on a mixture dataset for several step budgets and seeds.

For every mixture it gives ZeroSep only mix.wav and prompt_target (never gt1/gt2), with the
settings of the ZeroSep paper's default: AudioLDM-S full v2, DDPM mode, empty source prompt,
guidance 1.0 for both prompts. The output layout is the one evaluation/evaluate.py reads:

    <outputs>/<mix_id>/steps<N>_seed<S>.wav      mono, 16 kHz, PCM 16-bit, same length as mix.wav
    <outputs>/runs.csv                           one row per run: runtime, GPU, status
    <outputs>/zerosep_commit.txt, pip_freeze.txt, run_config.json

Runtime is GPU inference only (latent encode -> inversion -> separation -> decode -> vocoder),
with torch.cuda.synchronize() around it. It excludes loading the model, reading the WAV and
writing it. Each step budget is warmed up once before it is timed.
A finished, valid output is skipped, so an interrupted run continues where it stopped.

--convergence also logs, for every run, how far the model's prediction of the final latent at
50 %, 75 % and 90 % of the reverse (separation) trajectory still is from the final latent
(relative L2 distance) to <outputs>/convergence.csv. Small = the trajectory had settled, so more
steps are unlikely to change the result: a candidate controller signal that costs no extra steps.
With --convergence a run counts as done only when its convergence row exists too.

Usage (from the repo root, with the ZeroSep environment, see docs/RUN_ZEROSEP.md):
    python scripts/run_sep.py --dry-run --limit 3
    python scripts/run_sep.py --outputs outputs/pilot --ids mix_001 --steps 10 20 30 40 50 --seeds 0
    python scripts/run_sep.py --outputs outputs/esc50_v1 --steps 10 20 30 40 50 --seeds 0 1 2
    python scripts/run_sep.py --outputs outputs/esc50_v1 --split validation
    python scripts/run_sep.py --outputs outputs/esc50_v1_conv --steps 10 20 --seeds 0 1 2 --convergence
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SR = 16000
MODEL = "cvssp/audioldm-s-full-v2"
RUN_FIELDS = ["mix_id", "steps", "seed", "output_path", "runtime_s", "gpu", "timestamp", "model", "mode",
              "prompt_target", "source_prompt", "status", "error"]
CONV_FIELDS = ["mix_id", "steps", "seed", "d50", "d75", "d90", "curve"]
CONV_AT = {"d50": 0.50, "d75": 0.75, "d90": 0.90}


def convergence_from(x0_preds, final):
    """Relative L2 distance of each step's x0 prediction from the final latent (numpy floats).
    Returns dict with d50/d75/d90 (distance at that fraction of the steps) and the whole curve."""
    import numpy as _np
    f = final.reshape(-1).double()
    nf = float(f.norm()) + 1e-12
    curve = [float((p.reshape(-1).double() - f).norm()) / nf for p in x0_preds]
    n = len(curve)
    out = {k: (curve[min(n - 1, max(0, int(round(frac * n)) - 1))] if n else _np.nan) for k, frac in CONV_AT.items()}
    out["curve"] = ";".join(f"{c:.4f}" for c in curve)
    return out


def done_convergence(outputs):
    p = Path(outputs) / "convergence.csv"
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        return {(r["mix_id"], int(r["steps"]), int(r["seed"])) for r in csv.DictReader(f)}


def append_convergence(outputs, row):
    p = Path(outputs) / "convergence.csv"
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CONV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CONV_FIELDS})


# ---------------------------------------------------------------- dataset and files (no torch needed)
def read_meta(dataset):
    with open(Path(dataset) / "metadata.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(rows, ids=None, split=None, limit=None):
    if ids:
        known = {r["mix_id"] for r in rows}
        missing = [i for i in ids if i not in known]
        if missing:
            raise SystemExit(f"Unknown mixture ids: {', '.join(missing)}")
        rows = [r for r in rows if r["mix_id"] in set(ids)]
    if split:
        if not any(r.get("split") for r in rows):
            raise SystemExit("The split column of metadata.csv is empty. Rebuild the dataset with validation folds "
                             "(mixgen: Validation folds) or run without --split.")
        rows = [r for r in rows if r.get("split") == split]
    if limit:
        rows = rows[:limit]
    return rows


def variant(steps, seed):
    return f"steps{steps}_seed{seed}"


def out_file(outputs, mix_id, steps, seed):
    return Path(outputs) / mix_id / f"{variant(steps, seed)}.wav"


def valid_output(path, n_samples):
    """A finished output: mono, 16 kHz, PCM 16-bit, exactly as long as the mixture."""
    try:
        i = sf.info(str(path))
    except Exception:
        return False
    return i.samplerate == SR and i.channels == 1 and i.frames == n_samples and i.subtype == "PCM_16"


def fit_length(y, n_samples):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) >= n_samples:
        return y[:n_samples]
    return np.pad(y, (0, n_samples - len(y)))


def write_wav(path, y, n_samples):
    """Write mono 16 kHz PCM16 of exactly n_samples (trim or zero-pad), atomically.
    Returns True if any sample had to be clipped to [-1, 1]."""
    y = fit_length(y, n_samples)
    clipped = bool(np.any(np.abs(y) > 1.0))
    y = np.clip(y, -1.0, 1.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.wav")
    sf.write(str(tmp), y, SR, subtype="PCM_16")
    os.replace(tmp, path)
    return clipped


def append_run(outputs, row):
    p = Path(outputs) / "runs.csv"
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RUN_FIELDS})


def plan(rows, dataset, outputs, steps_list, seeds, convergence=False):
    """All (steps, row, seed) runs in execution order, and which of them are already done.
    With convergence=True a run is done only if its convergence row exists as well."""
    jobs, done = [], 0
    have_conv = done_convergence(outputs) if convergence else None
    for steps in steps_list:
        for r in rows:
            mix = Path(dataset) / "mixtures" / r["mix_id"] / "mix.wav"
            n = sf.info(str(mix)).frames
            for seed in seeds:
                ok = valid_output(out_file(outputs, r["mix_id"], steps, seed), n)
                if convergence:
                    ok = ok and (r["mix_id"], steps, seed) in have_conv
                done += ok
                jobs.append(dict(steps=steps, row=r, seed=seed, mix=mix, n=n, done=ok))
    return jobs, done


# ---------------------------------------------------------------- ZeroSep
class ZeroSep:
    def __init__(self, zerosep_dir, model=MODEL, device=0, guidance=1.0, source_prompt=""):
        code = Path(zerosep_dir) / "code"
        if not (code / "separate.py").exists():
            raise SystemExit(f"ZeroSep code not found in {code}. Clone it: git clone https://github.com/WikiChao/ZeroSep.git ZeroSep")
        sys.path.insert(0, str(code))
        import torch
        from models import load_model
        from utils import set_reproducability, load_audio
        from ddm_inversion.inversion_utils import inversion_forward_process, inversion_reverse_process
        self.torch = torch
        self._seed, self._load = set_reproducability, load_audio
        self._fwd, self._rev = inversion_forward_process, inversion_reverse_process
        if not torch.cuda.is_available():
            print("WARNING: no CUDA GPU found, running on CPU (very slow). Check: python -c \"import torch; print(torch.cuda.is_available())\"")
            self.device = "cpu"
        else:
            torch.cuda.set_device(device)
            self.device = f"cuda:{device}"
        self.gpu = torch.cuda.get_device_name(device) if torch.cuda.is_available() else platform.processor() or "cpu"
        self.guidance, self.source_prompt = guidance, source_prompt
        self.model_id = model
        self.ldm = load_model(model, self.device, 50)
        self.fn_stft = self.ldm.get_fn_STFT()
        self.steps = 50
        self.track = False
        self._x0 = []

    def enable_convergence(self):
        """Record the model's x0 prediction at every reverse step (wraps ZeroSep's step function,
        mirroring its own formula; the step itself is unchanged)."""
        orig = self.ldm.reverse_step_with_custom_noise
        sched = self.ldm.model.scheduler

        def hooked(model_output, timestep, sample, *a, **kw):
            if self.track:
                ap = sched.alphas_cumprod[timestep].to(sample.device, sample.dtype)
                if sched.config.prediction_type == "v_prediction":
                    x0 = ap ** 0.5 * sample - (1 - ap) ** 0.5 * model_output
                else:
                    x0 = (sample - (1 - ap) ** 0.5 * model_output) / ap ** 0.5
                self._x0.append(x0.detach().float().clone())
            return orig(model_output, timestep, sample, *a, **kw)

        self.ldm.reverse_step_with_custom_noise = hooked
        self.track = True

    def set_steps(self, steps):
        self.ldm.model.scheduler.set_timesteps(steps, device=self.device)
        self.steps = steps

    def _sync(self):
        if self.device != "cpu":
            self.torch.cuda.synchronize()

    def reconstruct(self, wav_path):
        """The same pipeline without any diffusion: VAE encode -> VAE decode -> vocoder.
        Shows how much the pipeline alone changes a sound (the best score a separated output could reach)."""
        torch = self.torch
        x0, _, _ = self._load(str(wav_path), self.fn_stft, device=self.device, stft=True, model_sr=self.ldm.get_sr())
        with torch.inference_mode():
            x_dec = self.ldm.vae_decode(self.ldm.vae_encode(x0))
            if x_dec.dim() < 4:
                x_dec = x_dec[None]
            audio = self.ldm.decode_to_mel(x_dec)
        return audio.detach().float().cpu().numpy().reshape(-1)

    def separate(self, wav_path, prompt, seed):
        """Returns (waveform as float32 numpy, inference seconds, convergence dict or None)."""
        torch = self.torch
        self._seed(seed, extreme=False)
        x0, _, duration = self._load(str(wav_path), self.fn_stft, device=self.device, stft=True, model_sr=self.ldm.get_sr())
        self._x0 = []
        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            w0 = self.ldm.vae_encode(x0)
            _, zs, wts, extra = self._fwd(self.ldm, w0, etas=1.0, prompts=[self.source_prompt],
                                          cfg_scales=[self.guidance], prog_bar=False,
                                          num_inference_steps=self.steps, cutoff_points=None,
                                          numerical_fix=True, duration=duration)
            w0_sep, _ = self._rev(self.ldm, xT=wts, tstart=torch.tensor([self.steps], dtype=torch.int),
                                  fix_alpha=0.1, etas=1.0, prompts=[prompt], neg_prompts=[""],
                                  cfg_scales=[self.guidance], prog_bar=False, zs=zs[:self.steps],
                                  cutoff_points=None, duration=duration, extra_info=extra)
            x_dec = self.ldm.vae_decode(w0_sep)
            if x_dec.dim() < 4:
                x_dec = x_dec[None]
            audio = self.ldm.decode_to_mel(x_dec)
        self._sync()
        dt = time.perf_counter() - t0
        conv = convergence_from(self._x0, w0_sep.detach().float()) if self.track and self._x0 else None
        self._x0 = []
        return audio.detach().float().cpu().numpy().reshape(-1), dt, conv


def write_environment(outputs, zerosep_dir, args):
    out = Path(outputs)
    out.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "-C", str(zerosep_dir), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    (out / "zerosep_commit.txt").write_text(commit + "\n", encoding="utf-8")
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (out / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    except Exception:
        pass
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(python=sys.version.split()[0], platform=platform.platform(), zerosep_commit=commit, model=MODEL,
               mode="ddpm", started=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def fmt_time(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "esc50_v1"), help="dataset folder with metadata.csv and mixtures/")
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "esc50_v1"), help="where to write the separated files")
    ap.add_argument("--steps", type=int, nargs="+", default=[10, 20, 30, 40, 50], help="step budgets")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="random seeds")
    ap.add_argument("--ids", nargs="+", help="only these mixtures, e.g. mix_001 mix_002")
    ap.add_argument("--split", choices=["validation", "test"], help="only mixtures of this split")
    ap.add_argument("--limit", type=int, help="only the first N mixtures (after --ids/--split)")
    ap.add_argument("--zerosep", default=str(ROOT / "ZeroSep"), help="folder of the ZeroSep clone")
    ap.add_argument("--device", type=int, default=0, help="GPU number")
    ap.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance (paper default 1.0)")
    ap.add_argument("--no-warmup", action="store_true", help="do not warm up each step budget before timing")
    ap.add_argument("--convergence", action="store_true",
                    help="also log trajectory convergence (d50/d75/d90) to <outputs>/convergence.csv")
    ap.add_argument("--dry-run", action="store_true", help="only list what would run; does not load the model")
    args = ap.parse_args(argv)

    rows = select(read_meta(args.dataset), args.ids, args.split, args.limit)
    if not rows:
        raise SystemExit("No mixtures selected.")
    jobs, done = plan(rows, args.dataset, args.outputs, args.steps, args.seeds, args.convergence)
    todo = [j for j in jobs if not j["done"]]
    print(f"{len(rows)} mixtures x {len(args.steps)} step budgets x {len(args.seeds)} seeds = {len(jobs)} runs "
          f"({done} already done, {len(todo)} to run) -> {args.outputs}")
    if args.dry_run:
        for j in jobs[:12]:
            print(f"  {'done' if j['done'] else 'todo'}  {j['row']['mix_id']}  {variant(j['steps'], j['seed'])}  "
                  f"prompt: {j['row']['prompt_target']!r}")
        if len(jobs) > 12:
            print(f"  ... {len(jobs) - 12} more")
        return 0
    if not todo:
        print("Nothing to do.")
        return 0

    write_environment(args.outputs, args.zerosep, args)
    print(f"Loading {MODEL} (the first time it downloads ~1-2 GB)...")
    t_load = time.perf_counter()
    zs = ZeroSep(args.zerosep, device=args.device, guidance=args.guidance)
    print(f"Model ready on {zs.gpu} in {time.perf_counter() - t_load:.0f} s")
    if args.convergence:
        zs.enable_convergence()
        print("Logging trajectory convergence to", Path(args.outputs) / "convergence.csv")

    t_start, n_done, n_err, spent = time.perf_counter(), 0, 0, 0.0
    for steps in args.steps:
        batch = [j for j in todo if j["steps"] == steps]
        if not batch:
            continue
        zs.set_steps(steps)
        if not args.no_warmup:
            zs.separate(batch[0]["mix"], batch[0]["row"]["prompt_target"], batch[0]["seed"])
        for j in batch:
            r, seed = j["row"], j["seed"]
            path = out_file(args.outputs, r["mix_id"], steps, seed)
            rec = dict(mix_id=r["mix_id"], steps=steps, seed=seed,
                       output_path=str(path.relative_to(Path(args.outputs))), gpu=zs.gpu, model=MODEL, mode="ddpm",
                       prompt_target=r["prompt_target"], source_prompt=zs.source_prompt)
            t_wall = time.perf_counter()
            try:
                y, dt, conv = zs.separate(j["mix"], r["prompt_target"], seed)
                clipped = write_wav(path, y, j["n"])
                if conv is not None:
                    append_convergence(args.outputs, dict(mix_id=r["mix_id"], steps=steps, seed=seed, **conv))
                if not valid_output(path, j["n"]):
                    raise RuntimeError("written file failed the format check")
                rec.update(runtime_s=f"{dt:.6f}", status="ok", error="clipped" if clipped else "")
            except KeyboardInterrupt:
                raise
            except Exception as e:  # keep going; the row records the error
                n_err += 1
                rec.update(runtime_s="", status="error", error=f"{type(e).__name__}: {e}"[:300])
                dt = float("nan")
            rec["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            append_run(args.outputs, rec)
            n_done += 1
            spent += time.perf_counter() - t_wall
            eta = spent / n_done * (len(todo) - n_done)
            print(f"[{n_done}/{len(todo)}] {r['mix_id']} {variant(steps, seed)}  "
                  f"{'%.2f s' % dt if rec['status'] == 'ok' else 'ERROR ' + rec['error']}  ~{fmt_time(eta)} left", flush=True)

    print(f"\nDone: {n_done - n_err} ok, {n_err} errors, {fmt_time(time.perf_counter() - t_start)}. "
          f"Run log: {Path(args.outputs) / 'runs.csv'}")
    print(f"Score them: python evaluation/evaluate.py --outputs {args.outputs} --baseline steps50_seed{args.seeds[0]}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
