"""The sealed held-out assignment for physical captures.

``configs/physical/holdout.yaml`` designates, BEFORE any capture:

* one whole capture session (``test_sessions``) -> every sample of it is ``test_id``
  (or ``test_ood`` if its family is held out), never used for development;
* whole interface families (``test_ood_families``) -> ``test_ood`` in every session.

The file is "sealed": its canonical SHA-256 (``seal_sha256``) must equal both the value written in
the file and :data:`SEALED_SHA256` below. Changing the assignment therefore requires editing this
module as well, which is a deliberate, reviewable act; git history shows the seal predates every
capture date, and ``physical split`` refuses camera data captured before ``sealed_on``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

#: canonical SHA-256 of configs/physical/holdout.yaml (all keys except ``seal_sha256``)
SEALED_SHA256 = "efd77eccc1d9e7e70149ddb6920fc1bea37c433982d11af58d7add897438a13d"

REPO_ROOT = Path(__file__).resolve().parents[3]


def default_holdout_path() -> Path:
    for base in (REPO_ROOT, Path.cwd()):
        p = base / "configs" / "physical" / "holdout.yaml"
        if p.exists():
            return p
    return REPO_ROOT / "configs" / "physical" / "holdout.yaml"


def canonical_sha256(d: dict[str, Any]) -> str:
    body = {k: v for k, v in d.items() if k != "seal_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def rank_key(seed: int, family: str) -> str:
    return hashlib.sha256(f"{seed}:holdout:family:{family}".encode()).hexdigest()


def derive_test_families(families: list[str], seed: int, fraction: float) -> list[str]:
    """Public, reproducible draw: the ``fraction`` of families with the smallest SHA-256 rank key."""
    n = max(1, round(len(families) * fraction))
    return sorted(sorted(families, key=lambda f: rank_key(seed, f))[:n])


class SealError(RuntimeError):
    pass


@dataclass(frozen=True)
class Holdout:
    kit_id: str
    sealed_on: dt.date
    families: tuple[str, ...]
    test_ood_families: tuple[str, ...]
    test_sessions: tuple[str, ...]
    dev_sessions: tuple[str, ...]
    seal_sha256: str
    path: str

    @property
    def dev_families(self) -> list[str]:
        return [f for f in self.families if f not in self.test_ood_families]

    def is_heldout(self, capture_session: str, family: str) -> bool:
        return family in self.test_ood_families or capture_session in self.test_sessions

    def split_for(self, capture_session: str, family: str) -> str | None:
        """test_ood / test_id for sealed data, None for development data."""
        if family in self.test_ood_families:
            return "test_ood"
        if capture_session in self.test_sessions:
            return "test_id"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"kit_id": self.kit_id, "sealed_on": self.sealed_on.isoformat(),
                "test_ood_families": list(self.test_ood_families), "test_sessions": list(self.test_sessions),
                "dev_sessions": list(self.dev_sessions), "seal_sha256": self.seal_sha256, "path": self.path}


def load_holdout(path: str | Path | None = None, verify: bool = True) -> Holdout:
    p = Path(path) if path else default_holdout_path()
    d = yaml.safe_load(p.read_text())
    seal = canonical_sha256(d)
    if verify:
        if d.get("seal_sha256") != seal:
            raise SealError(f"{p}: content hash {seal} != seal_sha256 in file {d.get('seal_sha256')} "
                            "(the sealed held-out assignment was edited)")
        if seal != SEALED_SHA256:
            raise SealError(f"{p}: seal {seal} != SEALED_SHA256 pinned in visrec/physical/holdout.py "
                            f"({SEALED_SHA256})")
        draw = d.get("draw") or {}
        if draw:
            expect = derive_test_families(list(d["families"]), int(draw["seed"]), float(draw["fraction"]))
            if expect != sorted(d["test_ood_families"]):
                raise SealError(f"{p}: test_ood_families do not match the documented draw {expect}")
    overlap = set(d["test_sessions"]) & set(d["dev_sessions"])
    if overlap:
        raise SealError(f"{p}: sessions both dev and test: {sorted(overlap)}")
    return Holdout(d["kit_id"], dt.date.fromisoformat(str(d["sealed_on"])), tuple(d["families"]),
                   tuple(d["test_ood_families"]), tuple(d["test_sessions"]), tuple(d["dev_sessions"]),
                   seal, str(p))


def physical_split_config(samples: list[Any], holdout: Holdout, seed: int = 1234, val_fraction: float = 0.25):
    """SplitConfig for a physical dataset: sealed session -> test_id, sealed families -> test_ood,
    development data -> train/val by the usual stable hash (no hash-based test_id)."""
    from ..data.split import SplitConfig
    overrides: dict[str, str] = {}
    for s in samples:
        cs = (s.capture or {}).get("capture_session")
        if cs is None:
            raise ValueError(f"{s.sample_id}: capture.capture_session missing (needed for the sealed split)")
        if cs in holdout.test_sessions:
            overrides[s.session_id] = "test_id"
        elif cs not in holdout.dev_sessions:
            raise ValueError(f"{s.sample_id}: capture session {cs!r} is neither dev nor test in the seal")
    return SplitConfig(seed=seed, ood_families=list(holdout.test_ood_families), val_fraction=val_fraction,
                       test_id_fraction=0.0, session_overrides=overrides)


def guard_generic_use(ds: Any, command: str) -> None:
    """Generic commands (`visrec split/eval/ablate/textdet`) must never re-split or score physical-kit data
    outside the sealed split. Raises SealError for a kit dataset unless its splits.json carries the
    current seal (and refuses `split` outright: use `visrec physical split`)."""
    import json as _json
    kit = any(((s.capture or {}).get("kit") or {}).get("seal_sha256") for s in ds.samples)
    if not kit:
        return
    if command == "split":
        raise SealError("this is a physical-kit dataset: split it with `visrec physical split` (sealed hold-out)")
    p = Path(ds.root) / "splits.json"
    seal = (_json.loads(p.read_text()).get("holdout") or {}).get("seal_sha256") if p.exists() else None
    if seal != load_holdout().seal_sha256:
        raise SealError(f"physical-kit dataset without a sealed split: run `visrec physical split` before `{command}`")
