import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("hygiene", ROOT / "scripts/check_repo_hygiene.py")
hy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hy)

MB = 1024 * 1024


@pytest.mark.parametrize("path", [
    "src/visrec/cli.py", "configs/pipelines/baseline_tesseract.yaml", "README.md",
    "tests/regression/frozen/images/fam00/a.jpg", "src/data_utils.py", "docs/models.md",
    "src/visrec/data/manifest.py", "tests/unit/test_env.py", "keys.txt",
])
def test_clean_paths_pass(path):
    assert hy.violations(path, 1000) == []


@pytest.mark.parametrize("path", [
    "weights/det.onnx", "m.pt", "m.PTH", "a/b.ckpt", "x.safetensors", "ppocr.pdparams",
    "blob.bin", "k.h5", "m.tflite", "m.mlmodel", "M.mlpackage/Data/weights", ".env",
    "config/.env", ".env.local", "prod.env", "server.pem", "tls.key", "id_rsa", "id_rsa.pub",
    "home/id_ed25519", "credentials.json", "credentials_gcp.json",
])
def test_blocked_names(path):
    assert hy.violations(path, 10)


@pytest.mark.parametrize("path", ["data/synth_v1/manifest.jsonl", "runs/index.jsonl",
                                  "models/rec/inference.yml"])
def test_blocked_root_dirs(path):
    assert any("under /" in r for r in hy.violations(path, 10))


def test_blocked_dirs_only_at_root():
    assert hy.violations("src/visrec/data/split.py", 10) == []


def test_size_limit():
    assert hy.violations("big.txt", 5 * MB) == []
    assert hy.violations("big.txt", 5 * MB + 1)


def test_allowlist_exempts_names_not_size():
    assert hy.violations("tests/regression/frozen/x.bin", 10) == []
    assert hy.violations("tests/regression/frozen/x.jpg", 6 * MB)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_check_on_git_repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "ok.py").write_text("x = 1\n")
    (tmp_path / "untracked.onnx").write_bytes(b"\0")
    git("add", "ok.py")
    assert hy.check(tmp_path) == []
    assert hy.main([str(tmp_path)]) == 0
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.jsonl").write_text("{}\n")
    (tmp_path / "big.txt").write_bytes(b"\0" * (5 * MB + 1))
    git("add", "data/x.jsonl", "big.txt", "-f")
    assert sorted(f for f, _ in hy.check(tmp_path)) == ["big.txt", "data/x.jsonl"]
    assert hy.main([str(tmp_path)]) == 1
