#!/usr/bin/env python
"""Explicitly fetch OCR model files into the gitignored ``models/`` dir, verifying SHA-256.

Sources are pinned to immutable Hugging Face revisions of the official PaddlePaddle repos
(see ``MODELS`` in ``src/visrec/engines/ppocrv5.py``). A file whose hash does not match is
deleted and the script exits non-zero. Weights are never committed.

    python scripts/fetch_models.py                       # all registered PP-OCRv5 models
    python scripts/fetch_models.py --models PP-OCRv5_mobile_det PP-OCRv5_mobile_rec
    python scripts/fetch_models.py --list
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from visrec.engines.ppocrv5 import HF_URL, MODELS, default_models_dir, model_path, sha256_file


def fetch(name: str, models_dir: Path, force: bool) -> bool:
    spec = MODELS[name]
    ok = True
    for file, want in spec["files"].items():
        dst = model_path(name, file, models_dir)
        if dst.is_file() and not force and sha256_file(dst) == want:
            print(f"ok      {dst} (already present, hash verified)")
            continue
        url = HF_URL.format(repo=spec["repo"], revision=spec["revision"], file=file)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"fetch   {url}")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = sha256_file(tmp)
        if got != want:
            tmp.unlink()
            print(f"FAILED  {dst}: sha256 {got} != expected {want}", file=sys.stderr)
            ok = False
            continue
        tmp.replace(dst)
        print(f"ok      {dst} sha256={got}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    ap.add_argument("--dest", type=Path, default=None, help="models dir (default: $VISREC_MODELS_DIR or <repo>/models)")
    ap.add_argument("--force", action="store_true", help="re-download even if a verified copy exists")
    ap.add_argument("--list", action="store_true", help="print the registry (URLs + SHA-256) and exit")
    a = ap.parse_args()
    if a.list:
        for n in sorted(MODELS):
            s = MODELS[n]
            for file, sha in s["files"].items():
                print(f"{n}\t{HF_URL.format(repo=s['repo'], revision=s['revision'], file=file)}\t{sha}")
        return 0
    models_dir = a.dest or default_models_dir()
    return 0 if all([fetch(n, models_dir, a.force) for n in a.models]) else 1


if __name__ == "__main__":
    sys.exit(main())
