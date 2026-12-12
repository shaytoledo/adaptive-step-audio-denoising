"""Command line: python make_dataset.py <command> ...

  build    CONFIG            build the full dataset into data/<name>/ and write qc_report.html
  check    CONFIG            check the dataset fits (enough clips) without building; says how many would fit
  preview  CONFIG [-n 4]     build only the first N mixtures into data/_preview/<name>/ to listen first
  qc       DATASET_DIR       re-run the quality checks and rewrite the report
  init     NAME              write a starter config to configs/datasets/NAME.yaml
  categories                 list the 50 ESC-50 categories and their default prompts
  download-esc50 [--dest D]  download ESC-50 (~600 MB) to the cache (~/.mixgen/ESC-50) or D
"""
import argparse
import sys
import time
from pathlib import Path

from .builder import BuildError, build, check
from .config import ESC50_PROMPTS, ConfigError, default_config, load_config, save_config
from .esc50 import download_esc50, find_esc50
from .qc import run_checks, write_report


def _bar(stage, done, total, _last=[0.0, ""]):
    now = time.time()
    if done == total or now - _last[0] > 0.3 or stage != _last[1]:
        w = 30
        k = int(w * done / max(total, 1))
        sys.stdout.write(f"\r{stage:<22} [{'#' * k}{'.' * (w - k)}] {done}/{total}")
        sys.stdout.flush()
        _last[0], _last[1] = now, stage
        if done == total:
            sys.stdout.write("\n")


def _esc50(path):
    root = find_esc50(path)
    if root:
        return root
    print("ESC-50 not found. Downloading it now (about 600 MB, once)...")
    try:
        return download_esc50(progress=lambda d, t: _bar("downloading ESC-50", d // (1 << 20), max(1, t // (1 << 20))))
    except Exception as e:
        sys.exit(f"Could not download ESC-50 ({e}).\nDownload https://github.com/karolpiczak/ESC-50 manually "
                 f"and pass its folder with --esc50 PATH.")


def _report(out):
    res = run_checks(out)
    rep = write_report(out, res)
    for name, ok, det in res["checks"]:
        print(f"  {'OK  ' if ok else 'FAIL'} {name}  {det}")
    print(f"\nReport: {rep}")
    return res["passed"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="make_dataset.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "preview"):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.add_argument("--esc50", help="path to an ESC-50 folder (default: find or download)")
        p.add_argument("--out", default="data", help="output root folder (default: data)")
        p.add_argument("--overwrite", action="store_true", help="replace an existing dataset with the same name")
        if name == "preview":
            p.add_argument("-n", type=int, default=4, help="number of mixtures (default 4)")
    c = sub.add_parser("check")
    c.add_argument("config")
    c.add_argument("--esc50")
    q = sub.add_parser("qc")
    q.add_argument("dataset_dir")
    i = sub.add_parser("init")
    i.add_argument("name")
    sub.add_parser("categories")
    d = sub.add_parser("download-esc50")
    d.add_argument("--dest")
    a = ap.parse_args(argv)

    try:
        if a.cmd in ("build", "preview"):
            cfg = load_config(a.config)
            root = _esc50(a.esc50)
            if a.cmd == "build":
                out = build(cfg, root, a.out, overwrite=a.overwrite, progress=_bar)
            else:
                out = build(cfg, root, Path(a.out) / "_preview", limit=a.n, overwrite=True, progress=_bar)
            print(f"\nBuilt {out}")
            ok = _report(out)
            sys.exit(0 if ok else 1)
        elif a.cmd == "check":
            print(check(load_config(a.config), _esc50(a.esc50), progress=_bar))
        elif a.cmd == "qc":
            sys.exit(0 if _report(a.dataset_dir) else 1)
        elif a.cmd == "init":
            cfg = default_config()
            cfg["name"] = a.name
            path = Path("configs/datasets") / f"{a.name}.yaml"
            if path.exists():
                sys.exit(f"{path} already exists")
            save_config(cfg, path)
            print(f"Wrote {path}. Edit it, then run: python make_dataset.py preview {path}")
        elif a.cmd == "categories":
            for c, p in ESC50_PROMPTS.items():
                print(f"{c:<18} {p}")
        elif a.cmd == "download-esc50":
            print(download_esc50(a.dest, progress=lambda d, t: _bar("downloading ESC-50", d // (1 << 20), max(1, t // (1 << 20)))))
    except (ConfigError, BuildError) as e:
        sys.exit(f"\nError: {e}")
