"""PP-OCRv5 detector + recogniser, official PaddlePaddle ONNX exports run with onnxruntime (CPU).

No PaddlePaddle runtime and no third-party OCR wrapper: only ``onnxruntime`` and ``pyclipper``.
Pre/post-processing follows the ``inference.yml`` shipped with each model (DBPostProcess for
detection, CTCLabelDecode for recognition) and the PaddleOCR 3.x OCR-pipeline defaults
(det resize ``limit_type=min, limit_side_len=64, max_side_limit=4000``).

``line_mode`` (how a field crop is read):
- ``det_rec`` (default) - PaddleOCR's own pipeline order: the detector finds text lines inside
  the crop, each line is perspective-cropped and recognised, lines are joined left-to-right with a
  space, and the line confidence is the weakest part's. No text detected -> nothing read.
  Reason: the PP-OCRv5 recogniser is trained on detector-tight line crops; a wide field box whose
  text fills a small part of it is misread (seen on the clean synthetic render in
  tests/unit/test_engines_pipeline.py: "Summit" -> "cYumm t" with ``rec_only``).
- ``rec_only`` - the recogniser on the whole crop (what the ``rapidocr`` adapter does).
The textline-orientation classifier is not used (screens are assumed upright).

Models are NOT bundled and NOT downloaded implicitly. Fetch them explicitly, with SHA-256
verification, via ``python scripts/fetch_models.py`` (into the gitignored ``models/`` dir, or
``$VISREC_MODELS_DIR``). Hashes are re-verified whenever the engine loads a model.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import cv2
import numpy as np

from ..types import Candidate
from .base import EngineUnavailable, OCREngine

HF_URL = "https://huggingface.co/PaddlePaddle/{repo}/resolve/{revision}/{file}"

# Official PaddlePaddle ONNX exports on Hugging Face, pinned to an immutable repo revision.
# SHA-256 of every file is verified on download (scripts/fetch_models.py) and on load.
MODELS: dict[str, dict] = {
    "PP-OCRv5_mobile_det": {
        "repo": "PP-OCRv5_mobile_det_onnx",
        "revision": "e6f4fa85f00e168c862bc462aebca69eef9b3d3d",
        "files": {
            "inference.onnx": "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
            "inference.yml": "98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699",
        },
    },
    "PP-OCRv5_mobile_rec": {
        "repo": "PP-OCRv5_mobile_rec_onnx",
        "revision": "ed152b8b495f84de93cda5709d768548a9127622",
        "files": {
            "inference.onnx": "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
            "inference.yml": "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e",
        },
    },
    "en_PP-OCRv5_mobile_rec": {
        "repo": "en_PP-OCRv5_mobile_rec_onnx",
        "revision": "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b",
        "files": {
            "inference.onnx": "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f",
            "inference.yml": "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067",
        },
    },
}
SUBDIR = "ppocrv5"


def default_models_dir() -> Path:
    """``$VISREC_MODELS_DIR`` if set, else ``<repo>/models`` (editable install), else ``./models``."""
    env = os.environ.get("VISREC_MODELS_DIR")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[3]
    if (repo / "pyproject.toml").is_file():
        return repo / "models"
    return Path.cwd() / "models"


def model_path(name: str, file: str, models_dir: str | Path | None = None) -> Path:
    return Path(models_dir or default_models_dir()) / SUBDIR / name / file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def models_present(names=("PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"), models_dir=None) -> bool:
    return all(model_path(n, f, models_dir).is_file() for n in names for f in MODELS[n]["files"])


def _verified(name: str, file: str, models_dir) -> Path:
    if name not in MODELS:
        raise ValueError(f"unknown PP-OCRv5 model {name!r}; known: {sorted(MODELS)}")
    p = model_path(name, file, models_dir)
    if not p.is_file():
        raise EngineUnavailable(f"{p} missing; run: python scripts/fetch_models.py --models {name}")
    want = MODELS[name]["files"][file]
    got = sha256_file(p)
    if got != want:
        raise EngineUnavailable(f"{p}: SHA-256 {got} != expected {want}; re-run scripts/fetch_models.py --force")
    return p


class PPOCRv5Engine(OCREngine):
    name = "ppocrv5"

    def __init__(self, rec_model: str = "PP-OCRv5_mobile_rec", det_model: str = "PP-OCRv5_mobile_det",
                 models_dir: str | None = None, enforce_charset: bool = False,
                 line_mode: str = "det_rec", det_limit_side_len: int = 64, det_limit_type: str = "min",
                 det_max_side_limit: int = 4000, intra_op_threads: int | None = None):
        if line_mode not in ("det_rec", "rec_only"):
            raise ValueError(f"line_mode must be 'det_rec' or 'rec_only', not {line_mode!r}")
        if det_limit_type not in ("min", "max"):
            raise ValueError(f"det_limit_type must be 'min' or 'max', not {det_limit_type!r}")
        try:
            import onnxruntime as ort
            import yaml
        except ImportError as e:
            raise EngineUnavailable("pip install -e '.[ppocrv5]'") from e
        self._ort = ort
        self.models_dir = models_dir
        self.rec_model, self.det_model = rec_model, det_model
        self.enforce_charset = enforce_charset
        self.line_mode = line_mode
        self.det_limit_side_len, self.det_limit_type = det_limit_side_len, det_limit_type
        self.det_max_side_limit = det_max_side_limit
        self.intra_op_threads = intra_op_threads

        rec_onnx = _verified(rec_model, "inference.onnx", models_dir)
        rec_yml = yaml.safe_load(_verified(rec_model, "inference.yml", models_dir).read_text(encoding="utf-8"))
        # CTCLabelDecode: index 0 = blank, then the dictionary, then a trailing space (use_space_char).
        self._chars = ["<blank>"] + [str(c) for c in rec_yml["PostProcess"]["character_dict"]] + [" "]
        shape = next(op["RecResizeImg"]["image_shape"] for op in rec_yml["PreProcess"]["transform_ops"]
                     if isinstance(op, dict) and "RecResizeImg" in op)
        self._rec_c, self._rec_h, self._rec_w = (int(v) for v in shape)
        self._rec = self._session(rec_onnx)
        n_out = self._rec.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self._chars):
            raise EngineUnavailable(f"{rec_model}: model has {n_out} classes, dictionary {len(self._chars)}")
        self._rec_sha = MODELS[rec_model]["files"]["inference.onnx"][:8]
        self._det = None  # loaded lazily (not needed for line_mode=rec_only)

    def _session(self, path: Path):
        so = self._ort.SessionOptions()
        so.log_severity_level = 3  # the paddle2onnx exports carry unused initializers -> noisy warnings
        if self.intra_op_threads:
            so.intra_op_num_threads = int(self.intra_op_threads)
        return self._ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    def version(self) -> str:
        det = f"{self.det_model}@{MODELS[self.det_model]['files']['inference.onnx'][:8]}+" \
            if self.line_mode == "det_rec" else ""
        return f"ppocrv5-onnx/{det}{self.rec_model}@{self._rec_sha}/{self.line_mode}/onnxruntime-{self._ort.__version__}"

    # ------------------------------------------------------------------ recognition
    def _rec_input(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ratio = w / max(h, 1)
        img_w = max(self._rec_w, int(math.ceil(self._rec_h * ratio)))
        resized_w = min(img_w, max(1, int(math.ceil(self._rec_h * ratio))))
        x = cv2.resize(img, (resized_w, self._rec_h)).astype(np.float32)
        x = (x / 255.0 - 0.5) / 0.5
        out = np.zeros((self._rec_h, img_w, 3), np.float32)
        out[:, :resized_w] = x
        return out.transpose(2, 0, 1)[None]

    def _ctc_decode(self, probs: np.ndarray) -> tuple[str, float]:
        idx = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        keep = idx != 0
        keep[1:] &= idx[1:] != idx[:-1]
        if not keep.any():
            return "", 0.0
        text = "".join(self._chars[i] for i in idx[keep])
        return text, float(np.clip(conf[keep].mean(), 0.0, 1.0))

    def _rec_one(self, img: np.ndarray) -> tuple[str, float]:
        probs = self._rec.run(None, {self._rec.get_inputs()[0].name: self._rec_input(img)})[0][0]
        text, score = self._ctc_decode(probs)
        return text.strip(), score

    def recognize_line(self, crop: np.ndarray, charset: str = "") -> list[Candidate]:
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 2:
            return []
        img = _bgr(crop)
        if self.line_mode == "rec_only":
            text, score = self._rec_one(img)
        else:
            parts = [self._rec_one(_quad_crop(img, q)) for q in sorted(self.detect_text(img), key=lambda q: q[:, 0].min())]
            parts = [(t, s) for t, s in parts if t]
            if not parts:
                return []
            # a line is only as reliable as its weakest part
            text, score = " ".join(t for t, _ in parts), min(s for _, s in parts)
        if self.enforce_charset and charset:
            # Explicit, recorded filtering (not silent correction): dropped chars lower confidence.
            kept = "".join(ch for ch in text if ch in charset or ch == " ")
            if kept != text:
                score = score * (len(kept) / max(len(text), 1))
                text = kept
        if not text:
            return []
        return [Candidate(text, score)]

    # ------------------------------------------------------------------ detection
    @property
    def supports_detection(self) -> bool:
        return True

    def detect_text(self, img: np.ndarray) -> list[np.ndarray]:
        if self._det is None:
            self._det = self._session(_verified(self.det_model, "inference.onnx", self.models_dir))
        img3 = _bgr(img)
        src_h, src_w = img3.shape[:2]
        # DetResizeForTest (PaddleOCR 3.x): min -> upscale so the short side >= limit; max -> cap the
        # long side; then cap the long side at max_side_limit; round both sides to multiples of 32
        if self.det_limit_type == "min":
            r = max(1.0, self.det_limit_side_len / min(src_h, src_w))
        else:
            r = min(1.0, self.det_limit_side_len / max(src_h, src_w))
        r = min(r, self.det_max_side_limit / max(src_h * r, src_w * r) * r)
        rh = max(32, int(round(src_h * r / 32) * 32)); rw = max(32, int(round(src_w * r / 32) * 32))
        x = cv2.resize(img3, (rw, rh)).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        pred = self._det.run(None, {self._det.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        return _db_postprocess(pred, src_h, src_w)


def _bgr(img: np.ndarray) -> np.ndarray:
    """3-channel BGR view (the Paddle models are trained on BGR input)."""
    return img[:, :, :3] if img.ndim == 3 else np.repeat(img[:, :, None], 3, axis=2)


def _quad_crop(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """PaddleOCR get_rotate_crop_image: perspective-crop a TL,TR,BR,BL quad; rotate tall crops."""
    q = quad.astype(np.float32)
    w = max(1, int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3]))))
    h = max(1, int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))))
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(out) if h / w >= 1.5 else out


# DBPostProcess with the values from PP-OCRv5_mobile_det/inference.yml
_DB_THRESH, _DB_BOX_THRESH, _DB_UNCLIP, _DB_MAX_CAND, _DB_MIN_SIZE = 0.3, 0.6, 1.5, 1000, 3


def _mini_box(contour) -> tuple[np.ndarray, float]:
    rect = cv2.minAreaRect(contour)
    pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
    (l0, l1), (r0, r1) = sorted(pts[:2], key=lambda p: p[1]), sorted(pts[2:], key=lambda p: p[1])
    return np.array([l0, r0, r1, l1], np.float32), min(rect[1])  # TL, TR, BR, BL


def _box_score(pred: np.ndarray, box: np.ndarray) -> float:
    h, w = pred.shape
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1)); xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1)); ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
    cv2.fillPoly(mask, [(box - [xmin, ymin]).astype(np.int32)], 1)
    return float(cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def _unclip(box: np.ndarray, ratio: float) -> np.ndarray | None:
    import pyclipper
    area = abs(cv2.contourArea(box)); length = cv2.arcLength(box, True)
    if length <= 0:
        return None
    off = pyclipper.PyclipperOffset()
    off.AddPath([tuple(map(float, p)) for p in box], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = off.Execute(area * ratio / length)
    return np.array(out[0], np.float32).reshape(-1, 1, 2) if out else None


def _db_postprocess(pred: np.ndarray, src_h: int, src_w: int) -> list[np.ndarray]:
    h, w = pred.shape
    bitmap = (pred > _DB_THRESH).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in contours[:_DB_MAX_CAND]:
        box, side = _mini_box(c)
        if side < _DB_MIN_SIZE or _box_score(pred, box) < _DB_BOX_THRESH:
            continue
        exp = _unclip(box, _DB_UNCLIP)
        if exp is None:
            continue
        box, side = _mini_box(exp)
        if side < _DB_MIN_SIZE + 2:
            continue
        box[:, 0] = np.clip(np.round(box[:, 0] * src_w / w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] * src_h / h), 0, src_h)
        if np.linalg.norm(box[0] - box[1]) <= 3 or np.linalg.norm(box[0] - box[3]) <= 3:
            continue
        quads.append(box.astype(np.float32))
    quads.sort(key=lambda q: (round(float(q[0, 1]) / 10), float(q[0, 0])))
    return quads
