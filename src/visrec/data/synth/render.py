"""Procedural interface renderer for synthetic training / stress-test data.

Generates *generic* dashboard-style interfaces ("families"): a grid of panels,
each with a static caption and a value slot. A family fixes the theme, fonts,
canvas size, panel geometry and value formats; frames of a family differ only in
the displayed values. Nothing here models a specific real application.

Synthetic data is used to exercise and stress the pipeline and to train
augmentation-heavy components. It is NOT a substitute for held-out real
camera captures when making promotion decisions on real-world accuracy.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...layout import FieldSpec, LayoutSpec

FONT_DIRS = [
    "/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/Library/Fonts",
    "/Library/Fonts", "/System/Library/Fonts", "/System/Library/Fonts/Supplemental",
]

CAPTIONS = ["Total", "Balance", "Rate", "Count", "Elapsed", "Status", "Level", "Queue", "Ref", "Score",
            "Speed", "Load", "Volume", "Limit", "Index", "Value", "Pending", "Delta", "Output", "Input"]
WORDS = ["READY", "Active", "Paused", "Online", "Idle", "Syncing", "Complete", "Waiting", "North", "Delta",
         "Amber", "Cobalt", "Matrix", "Vector", "Orion", "Lumen", "Kestrel", "Harbor", "Summit", "Quartz"]

THEMES = {
    "dark":      {"bg": (24, 26, 31), "panel": (38, 41, 49), "caption": (150, 156, 170), "value": (236, 238, 242)},
    "light":     {"bg": (238, 240, 243), "panel": (255, 255, 255), "caption": (110, 116, 128), "value": (20, 22, 28)},
    "navy":      {"bg": (12, 24, 52), "panel": (22, 40, 80), "caption": (140, 170, 220), "value": (250, 210, 90)},
    "green":     {"bg": (10, 60, 36), "panel": (16, 84, 50), "caption": (170, 220, 190), "value": (255, 255, 255)},
    "contrast":  {"bg": (0, 0, 0), "panel": (0, 0, 0), "caption": (0, 200, 255), "value": (255, 255, 0)},
    "paper":     {"bg": (245, 236, 215), "panel": (250, 244, 228), "caption": (120, 90, 60), "value": (60, 40, 20)},
    "slate":     {"bg": (55, 63, 75), "panel": (70, 80, 95), "caption": (190, 200, 210), "value": (120, 230, 140)},
    "magenta":   {"bg": (40, 10, 40), "panel": (60, 20, 62), "caption": (220, 160, 220), "value": (255, 240, 255)},
}

FONT_CANDIDATES = [
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSerif.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationMono-Regular.ttf",
    "LiberationSerif-Regular.ttf", "FreeSans.ttf", "FreeSansBold.ttf", "FreeMono.ttf",
    "JetBrainsMono-Regular.ttf", "JetBrainsMono-Light.ttf", "JetBrainsMono-Bold.ttf",
    # macOS fallbacks
    "Helvetica.ttc", "Arial.ttf", "Menlo.ttc", "Courier New.ttf", "Georgia.ttf",
]

KINDS = ["integer", "decimal", "currency", "percent", "time", "text"]


REPO_ROOT = Path(__file__).resolve().parents[4]


def resolve_font_dirs(font_dirs: list[str]) -> list[Path]:
    """Resolve configured font dirs: absolute, else relative to CWD, else relative to the repo root.

    A missing directory is an error (never fall back to system fonts silently)."""
    out = []
    for d in font_dirs:
        p = Path(d).expanduser()
        if not p.is_absolute() and not p.is_dir():
            p = REPO_ROOT / p
        if not p.is_dir():
            raise FileNotFoundError(f"font_dirs entry not found: {d}")
        out.append(p.resolve())
    return out


def find_fonts(candidates: list[str] = FONT_CANDIDATES, font_dirs: list[str] | None = None) -> dict[str, Path]:
    """Locate candidate fonts. With ``font_dirs`` set, ONLY those dirs are searched (portable,
    platform-independent datasets); otherwise the system ``FONT_DIRS`` are searched."""
    found: dict[str, Path] = {}
    wanted = set(candidates)
    dirs = resolve_font_dirs(font_dirs) if font_dirs else [Path(d).expanduser() for d in FONT_DIRS]
    for p in dirs:
        if not p.exists():
            continue
        files = p.rglob("*")
        for f in (sorted(files) if font_dirs else files):  # system-dir order kept as before (v1 compat)
            if f.name in wanted and f.name not in found:
                found[f.name] = f
    return {k: found[k] for k in candidates if k in found}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@dataclass
class FieldStyle:
    name: str
    kind: str
    caption: str
    slot: tuple[int, int, int, int]  # pixel box on canvas for the value
    font_px: int
    align: str  # left | right
    fmt: dict[str, Any]


@dataclass
class InterfaceFamily:
    family_id: str
    canvas: tuple[int, int]
    theme: dict[str, tuple[int, int, int]]
    theme_name: str
    caption_font: Path
    value_font: Path
    fields: list[FieldStyle]
    panels: list[tuple[int, int, int, int]]
    font_hashes: dict[str, str] = field(default_factory=dict)

    def layout(self) -> LayoutSpec:
        W, H = self.canvas
        specs = []
        for f in self.fields:
            x0, y0, x1, y1 = f.slot
            charset = None
            if f.kind == "currency":
                charset = "0123456789,.-" + f.fmt.get("symbol", "")
            specs.append(FieldSpec(f.name, (x0 / W, y0 / H, x1 / W, y1 / H), kind=f.kind, charset=charset))
        return LayoutSpec(self.family_id, W, H, tuple(specs))

    def describe(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id, "canvas": list(self.canvas), "theme": self.theme_name,
            "caption_font": self.caption_font.name, "value_font": self.value_font.name,
            "font_sha": self.font_hashes,
            "fields": [{"name": f.name, "kind": f.kind, "font_px": f.font_px, "align": f.align, "fmt": f.fmt}
                       for f in self.fields],
        }


def make_family(family_id: str, rng: np.random.Generator, fonts: dict[str, Path],
                font_px_range: tuple[int, int] = (16, 44), theme: str | None = None) -> InterfaceFamily:
    if not fonts:
        raise RuntimeError("no usable fonts found; see FONT_CANDIDATES / FONT_DIRS")
    W, H = [(1280, 800), (1440, 900), (1920, 1080), (1024, 768), (1366, 768), (1600, 1000)][rng.integers(6)]
    theme_name = theme or list(THEMES)[rng.integers(len(THEMES))]
    font_names = list(fonts)
    value_font = fonts[font_names[rng.integers(len(font_names))]]
    caption_font = fonts[font_names[rng.integers(len(font_names))]]
    rows, cols = int(rng.integers(2, 4)), int(rng.integers(2, 5))
    margin = int(0.04 * W)
    header_h = int(0.10 * H)
    gap = int(0.015 * W)
    pw = (W - 2 * margin - (cols - 1) * gap) // cols
    ph = (H - header_h - margin - (rows - 1) * gap) // rows
    base_px = int(rng.integers(*font_px_range))
    sep = bool(rng.random() < 0.8)
    symbol = ["$", "€", "£", ""][rng.integers(4)]
    panels, fields = [], []
    k = 0
    for r in range(rows):
        for c in range(cols):
            x0 = margin + c * (pw + gap)
            y0 = header_h + r * (ph + gap)
            panels.append((x0, y0, x0 + pw, y0 + ph))
            if rng.random() < 0.15:  # some panels are decorative only
                continue
            kind = KINDS[rng.integers(len(KINDS))]
            font_px = int(np.clip(base_px * rng.uniform(0.7, 1.3), 12, ph * 0.45))
            pad = int(0.08 * pw)
            # slot: a band in the lower half of the panel, sized to the font
            sy0 = y0 + int(ph * 0.42)
            sh = int(font_px * 1.5)
            slot = (x0 + pad, sy0, x0 + pw - pad, min(sy0 + sh, y0 + ph - 2))
            fmt = {"sep": sep, "symbol": symbol, "decimals": int(rng.integers(1, 3)),
                   "seconds": bool(rng.random() < 0.5), "max_digits": int(rng.integers(3, 9))}
            fields.append(FieldStyle(f"f{k:02d}_{kind}", kind, CAPTIONS[rng.integers(len(CAPTIONS))], slot,
                                     font_px, "right" if rng.random() < 0.5 else "left", fmt))
            k += 1
    if not fields:  # guarantee at least one field
        return make_family(family_id, rng, fonts, font_px_range, theme)
    fam = InterfaceFamily(family_id, (W, H), THEMES[theme_name], theme_name, caption_font, value_font, fields, panels)
    fam.font_hashes = {caption_font.name: _sha(caption_font), value_font.name: _sha(value_font)}
    return fam


def sample_value(kind: str, fmt: dict[str, Any], rng: np.random.Generator) -> str:
    def group(n: int) -> str:
        return f"{n:,}" if fmt.get("sep", True) else str(n)
    nd = int(rng.integers(1, fmt.get("max_digits", 6) + 1))
    n = int(rng.integers(10 ** (nd - 1) if nd > 1 else 0, 10 ** nd))
    if kind == "integer":
        return ("-" if rng.random() < 0.1 else "") + group(n)
    if kind == "decimal":
        d = fmt.get("decimals", 2)
        return group(n) + "." + "".join(str(x) for x in rng.integers(0, 10, d))
    if kind == "currency":
        return fmt.get("symbol", "$") + group(n) + "." + "".join(str(x) for x in rng.integers(0, 10, 2))
    if kind == "percent":
        return f"{rng.uniform(0, 100):.{int(rng.integers(0, 3))}f}%"
    if kind == "time":
        h, m, s = int(rng.integers(0, 24)), int(rng.integers(0, 60)), int(rng.integers(0, 60))
        return f"{h:02d}:{m:02d}:{s:02d}" if fmt.get("seconds") else f"{h:d}:{m:02d}"
    if kind == "text":
        return WORDS[rng.integers(len(WORDS))]
    raise ValueError(kind)


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(path: Path, px: int) -> ImageFont.FreeTypeFont:
    key = (str(path), px)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(str(path), px)
    return _FONT_CACHE[key]


@dataclass
class RenderedScreen:
    image: np.ndarray                         # BGR uint8, canvas size
    values: dict[str, str]
    ink_boxes: dict[str, tuple[int, int, int, int]]  # tight text boxes on the canvas


def render(fam: InterfaceFamily, rng: np.random.Generator, values: dict[str, str] | None = None) -> RenderedScreen:
    W, H = fam.canvas
    th = fam.theme
    im = Image.new("RGB", (W, H), th["bg"])
    dr = ImageDraw.Draw(im)
    # header bar with a title and decoys (non-field text must not confuse field crops)
    hdr_font = _font(fam.caption_font, max(14, int(H * 0.035)))
    dr.rectangle([0, 0, W, int(0.08 * H)], fill=th["panel"])
    dr.text((int(0.04 * W), int(0.02 * H)), "Monitor  ·  Overview", font=hdr_font, fill=th["caption"])
    for p in fam.panels:
        dr.rounded_rectangle(p, radius=int(0.01 * W), fill=th["panel"])
    values = dict(values or {f.name: sample_value(f.kind, f.fmt, rng) for f in fam.fields})
    boxes = {}
    for f in fam.fields:
        x0, y0, x1, y1 = f.slot
        cap_font = _font(fam.caption_font, max(11, int(f.font_px * 0.55)))
        dr.text((x0, y0 - int(f.font_px * 1.1)), f.caption.upper(), font=cap_font, fill=th["caption"])
        vf = _font(fam.value_font, f.font_px)
        txt = values[f.name]
        l, t, r, b = dr.textbbox((0, 0), txt, font=vf)
        tw = r - l
        # shrink font if the value does not fit the slot
        px = f.font_px
        while tw > (x1 - x0) and px > 8:
            px -= 1
            vf = _font(fam.value_font, px)
            l, t, r, b = dr.textbbox((0, 0), txt, font=vf)
            tw = r - l
        tx = x0 - l if f.align == "left" else x1 - r
        ty = y0 + ((y1 - y0) - (b - t)) // 2 - t
        dr.text((tx, ty), txt, font=vf, fill=th["value"])
        boxes[f.name] = tuple(int(v) for v in dr.textbbox((tx, ty), txt, font=vf))
    arr = np.asarray(im)[:, :, ::-1].copy()
    return RenderedScreen(arr, values, boxes)
