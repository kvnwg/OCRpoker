"""Fail if Git tracks datasets, model weights, credentials or oversized files.

    python scripts/check_repo_hygiene.py          # checks `git ls-files` in the repo root

Rules (applied to every tracked path):
- size over MAX_BYTES (5 MB), everywhere, allow-listed paths included;
- a weight/data/credential extension or file name (BLOCKED_SUFFIXES, BLOCKED_NAME_PATTERNS);
- living under a root-level data/, runs/ or models/ directory.
Paths under ALLOWED_PREFIXES (committed synthetic regression fixtures) are exempt from the
name and directory rules, but not from the size limit.
"""
from __future__ import annotations

import fnmatch
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
ALLOWED_PREFIXES = ("tests/regression/frozen/",)
BLOCKED_DIRS = ("data", "runs", "models")
BLOCKED_SUFFIXES = {
    ".onnx", ".pt", ".pth", ".ckpt", ".safetensors", ".pdparams", ".pdmodel", ".bin",
    ".h5", ".tflite", ".mlmodel", ".mlpackage", ".env", ".pem", ".key", ".p12", ".pfx",
}
BLOCKED_NAME_PATTERNS = (
    ".env", ".env.*", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "credentials*.json",
)


def violations(path: str, size: int | None) -> list[str]:
    """Reasons `path` (repo-relative, '/'-separated) must not be tracked. Empty = OK."""
    out = []
    if size is not None and size > MAX_BYTES:
        out.append(f"size {size} B > {MAX_BYTES} B")
    if path.startswith(ALLOWED_PREFIXES):
        return out
    p = PurePosixPath(path)
    if p.parts and p.parts[0] in BLOCKED_DIRS:
        out.append(f"under /{p.parts[0]}/")
    # any component counts, so files inside a .mlpackage/ bundle are caught too
    for part in p.parts:
        suffix = PurePosixPath(part).suffix.lower()
        if suffix in BLOCKED_SUFFIXES:
            out.append(f"blocked extension {suffix}")
            break
    if any(fnmatch.fnmatchcase(p.name.lower(), pat) for pat in BLOCKED_NAME_PATTERNS):
        out.append(f"blocked file name {p.name}")
    return out


def tracked_files(root: Path) -> list[str]:
    res = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True)
    return [f for f in res.stdout.decode().split("\0") if f]


def check(root: Path) -> list[tuple[str, list[str]]]:
    bad = []
    for f in tracked_files(root):
        fp = root / f
        size = os.lstat(fp).st_size if os.path.lexists(fp) else None
        reasons = violations(f, size)
        if reasons:
            bad.append((f, reasons))
    return bad


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]).resolve() if argv else ROOT
    bad = check(root)
    for f, reasons in bad:
        print(f"HYGIENE FAIL {f}: {'; '.join(reasons)}")
    if bad:
        print(f"{len(bad)} tracked file(s) violate repo hygiene; untrack them (git rm --cached) "
              "and extend .gitignore.")
        return 1
    print(f"repo hygiene OK ({len(tracked_files(root))} tracked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
