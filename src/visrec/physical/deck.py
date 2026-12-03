"""Kit config -> per-session decks of the project's own synthetic interface screens.

A deck directory (self-contained, offline)::

    deck.json            manifest: geometry, families, blocks, every slide's code/values/ink boxes
    index.html           slideshow (open in a browser, full screen); no network access
    slides/<code>.png    what the monitor shows (display resolution)
    content/<code>.png   the clean content render (= upper-bound "clean" input, NCC checks)
    layouts/*.yaml       one layout per family at this display size (layout_id "<family>_<W>x<H>")
    checklist.md         printable checklist with exact shot counts for this deck

Slide kinds: ``marker`` (ring + tags, content inset), ``twin`` (the same slide values rendered
FULL-BLEED: content fills the display like a full-screen interface, no ring, no tags; shown right after
its marker slide in still blocks, so the marker photo's homography gives its quad: the unbiased natural
detection path), ``title`` / ``end`` cards (tags with a reserved code; never part of the dataset).
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from ..data.synth.render import FieldStyle, InterfaceFamily, _font, find_fonts, make_family, render, sample_value
from ..io.images import save_image
from ..layout import save_layout
from .holdout import Holdout, load_holdout
from .markers import MAX_CODE, RingGeometry, draw_ring, fit_content, ring_geometry

CODES_PER_DECK = 5000
CARD_BASE = 4500            # slide numbers >= CARD_BASE are title / end cards
NOMINAL_KEYS = ("distance", "angle", "lighting", "support", "motion")
KIT_DEFAULT = Path(__file__).resolve().parents[3] / "configs" / "physical" / "kit.yaml"


def slide_code(deck_no: int, slide_no: int) -> int:
    code = deck_no * CODES_PER_DECK + slide_no
    if not 0 <= slide_no < CODES_PER_DECK or code > MAX_CODE:
        raise ValueError(f"slide code out of range: deck {deck_no} slide {slide_no}")
    return code


# --------------------------------------------------------------------------- config
@dataclass
class BlockPlan:
    name: str
    mode: str                                   # still | timed
    slides_per_family: int
    twins: bool = False
    nominal: dict[str, str] = field(default_factory=dict)
    instructions: str = ""
    min_duration_min: float | None = None
    max_slides: int | None = None          # cap on content slides (rounds stop early, families stay interleaved)

    def n_slides(self, n_families: int) -> int:
        n = self.slides_per_family * n_families
        return min(n, self.max_slides) if self.max_slides else n

    def __post_init__(self) -> None:
        if self.mode not in ("still", "timed"):
            raise ValueError(f"block {self.name}: mode must be still|timed")
        if self.twins and self.mode != "still":
            raise ValueError(f"block {self.name}: twins need a still block (tripod pose transfer)")
        unknown = set(self.nominal) - set(NOMINAL_KEYS)
        if unknown:
            raise ValueError(f"block {self.name}: unknown nominal keys {sorted(unknown)}")


@dataclass
class SessionPlan:
    session: str
    deck_no: int
    title: str
    families: str                               # all | dev
    blocks: list[BlockPlan]


@dataclass
class KitConfig:
    raw: dict[str, Any]
    path: str

    @classmethod
    def load(cls, path: str | Path | None = None) -> "KitConfig":
        p = Path(path) if path else KIT_DEFAULT
        return cls(yaml.safe_load(p.read_text()), str(p))

    def __getattr__(self, k: str) -> Any:
        try:
            return self.raw[k]
        except KeyError as e:
            raise AttributeError(k) from e

    @property
    def family_ids(self) -> list[str]:
        return [f"{self.raw['family_prefix']}{i:02d}" for i in range(self.raw["n_families"])]

    def session(self, name: str, overrides: dict[str, Any] | None = None) -> SessionPlan:
        s = self.raw["sessions"][name]
        o = overrides or {}
        blocks = []
        for bname in s["blocks"]:
            if o.get("blocks") and bname not in o["blocks"]:
                continue
            b = dict(self.raw["blocks"][bname])
            if o.get("slides_per_family") is not None:
                b["slides_per_family"] = min(int(b["slides_per_family"]), int(o["slides_per_family"]))
            if o.get("min_duration_min") is not None and b.get("min_duration_min"):
                b["min_duration_min"] = float(o["min_duration_min"])
            blocks.append(BlockPlan(name=bname, **b))
        if not blocks:
            raise ValueError(f"session {name}: no blocks selected")
        return SessionPlan(name, int(s["deck_no"]), s["title"], s.get("families", "all"), blocks)


def session_families(kit: KitConfig, plan: SessionPlan, holdout: Holdout, subset: list[str] | None = None) -> list[str]:
    fams = kit.family_ids if plan.families == "all" else [f for f in kit.family_ids if f not in holdout.test_ood_families]
    if subset:
        unknown = set(subset) - set(kit.family_ids)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}")
        fams = [f for f in fams if f in subset]
    return fams


def block_steps(kit: KitConfig, b: BlockPlan, n_slides: int, interval_s: float) -> tuple[int, int]:
    """(cycles, total steps) of a timed block."""
    if b.mode != "timed":
        return 1, n_slides
    cycles = 1
    if b.min_duration_min:
        cycles = max(1, math.ceil(b.min_duration_min * 60.0 / (n_slides * interval_s)))
    return cycles, cycles * n_slides


# --------------------------------------------------------------------------- families
def kit_families(kit: KitConfig, ids: list[str] | None = None) -> dict[str, InterfaceFamily]:
    fonts = find_fonts()
    out = {}
    for i, fid in enumerate(kit.family_ids):
        if ids is not None and fid not in ids:
            continue
        out[fid] = make_family(fid, np.random.default_rng([int(kit.seed), i]), fonts, tuple(kit.font_px_range))
    return out


def scale_family(fam: InterfaceFamily, size: tuple[int, int]) -> InterfaceFamily:
    """Re-render geometry of a family at ``size`` (fonts scale too, so text stays crisp on the monitor)."""
    W, H = fam.canvas
    CW, CH = size
    sx, sy = CW / W, CH / H
    s = min(sx, sy)

    def box(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (int(round(b[0] * sx)), int(round(b[1] * sy)), int(round(b[2] * sx)), int(round(b[3] * sy)))

    fields = [replace(f, slot=box(f.slot), font_px=max(8, int(round(f.font_px * s)))) for f in fam.fields]
    panels = [box(p) for p in fam.panels]
    return InterfaceFamily(fam.family_id, (CW, CH), fam.theme, fam.theme_name, fam.caption_font, fam.value_font,
                           fields, panels, dict(fam.font_hashes))


def families_fingerprint(fams: dict[str, InterfaceFamily]) -> str:
    desc = [fams[k].describe() for k in sorted(fams)]
    return hashlib.sha256(json.dumps(desc, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- rendering
_LABEL_FONT: list[Any] = []


def _label_font_path() -> Any:
    if not _LABEL_FONT:
        fonts = find_fonts()
        pref = [f for f in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc", "Arial.ttf") if f in fonts]
        _LABEL_FONT.append(fonts[pref[0]] if pref else (next(iter(fonts.values())) if fonts else None))
    return _LABEL_FONT[0]


def _label(slide: np.ndarray, geom: RingGeometry, text: str) -> None:
    """Small human-readable ID in the bottom ring, centred between the two bottom data tags."""
    X0, Y0, X1, Y1 = geom.ring_rect
    b = geom.ring_px
    im = Image.fromarray(slide[:, :, ::-1])
    dr = ImageDraw.Draw(im)
    fp = _label_font_path()
    fnt = _font(fp, max(10, int(b * 0.32))) if fp is not None else None
    cx, cy = (X0 + X1) / 2, Y1 - b / 2
    l, t, r, bb = dr.textbbox((0, 0), text, font=fnt)
    dr.text((cx - (r - l) / 2 - l, cy - (bb - t) / 2 - t), text, font=fnt, fill=(70, 70, 70))
    slide[:] = np.asarray(im)[:, :, ::-1]


def compose_slide(content: np.ndarray | None, geom: RingGeometry, code: int | None, label: str = "") -> np.ndarray:
    """Marker slide (code given) or twin (code None): black display, ring (or none), content."""
    W, H = geom.display
    slide = np.zeros((H, W, 3), np.uint8)
    if code is not None:
        draw_ring(slide, geom, code)
        if label:
            _label(slide, geom, label)
    if content is not None:
        x0, y0, x1, y1 = geom.content_rect
        slide[y0:y1, x0:x1] = content
    return slide


def full_bleed_geometry(display: tuple[int, int], content_size: tuple[int, int]) -> RingGeometry:
    """Content scaled to fill the display (aspect kept, black letterbox), no ring and no tags."""
    W, H = display
    cw, ch = content_size
    s = min(W / cw, H / ch)
    CW, CH = int(cw * s), int(ch * s)
    x0, y0 = (W - CW) // 2, (H - CH) // 2
    rect = (x0, y0, x0 + CW, y0 + CH)
    return RingGeometry((W, H), rect, rect, 0, 0, ())


def _png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))


# --------------------------------------------------------------------------- build
def build_deck(kit: KitConfig, session: str, display: tuple[int, int], out: str | Path,
               holdout: Holdout | None = None, families_subset: list[str] | None = None,
               overrides: dict[str, Any] | None = None, interval_s: float | None = None) -> dict[str, Any]:
    out = Path(out)
    if (out / "deck.json").exists():
        raise FileExistsError(f"{out} already contains a deck (decks are immutable once used)")
    holdout = holdout or load_holdout()
    if holdout.kit_id != kit.kit_id:
        raise ValueError(f"holdout is for kit {holdout.kit_id}, kit config is {kit.kit_id}")
    plan = kit.session(session, overrides)
    fam_ids = session_families(kit, plan, holdout, families_subset)
    fams = kit_families(kit, fam_ids)
    interval = float(interval_s or kit.interval_s)
    W, H = display

    # one geometry per family (content scaled to the display, crisp re-render)
    geoms: dict[str, RingGeometry] = {}
    twin_geoms: dict[str, RingGeometry] = {}
    scaled: dict[str, InterfaceFamily] = {}
    scaled_full: dict[str, InterfaceFamily] = {}
    layout_ids: dict[str, str] = {}
    layout_ids_full: dict[str, str] = {}
    for fid, fam in fams.items():
        cw, ch, b = fit_content(display, fam.canvas, float(kit.ring_frac))
        geoms[fid] = ring_geometry(display, (cw, ch), b, float(kit.tag_frac))
        scaled[fid] = scale_family(fam, (cw, ch))
        twin_geoms[fid] = full_bleed_geometry(display, fam.canvas)
        scaled_full[fid] = scale_family(fam, twin_geoms[fid].content_size)
        for sf, ids, suffix in ((scaled[fid], layout_ids, ""), (scaled_full[fid], layout_ids_full, "_full")):
            lay = sf.layout()
            lay = type(lay)(f"{fid}_{W}x{H}{suffix}", lay.canvas_width, lay.canvas_height, lay.fields)
            ids[fid] = lay.layout_id
            save_layout(lay, out / "layouts" / f"{lay.layout_id}.yaml")
    # cards share one geometry: a 16:9 content area
    ccw, cch, cb = fit_content(display, (1600, 900), float(kit.ring_frac))
    card_geom = ring_geometry(display, (ccw, cch), cb, float(kit.tag_frac))

    slides: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    slide_no = 0
    deck_id = f"{kit.kit_id}-{session}"
    order_rng = np.random.default_rng([int(kit.seed), plan.deck_no, 99])
    for bi, b in enumerate(plan.blocks):
        items: list[int] = []
        n_target = b.n_slides(len(fam_ids))
        n_made = 0
        for r in range(b.slides_per_family):
            for fid in [fam_ids[i] for i in order_rng.permutation(len(fam_ids))]:
                if n_made >= n_target:
                    break
                n_made += 1
                code = slide_code(plan.deck_no, slide_no)
                vrng = np.random.default_rng([int(kit.seed), plan.deck_no, slide_no])
                fam = scaled[fid]
                values = {f.name: sample_value(f.kind, f.fmt, vrng) for f in fam.fields}
                rs = render(fam, vrng, values)
                geom = geoms[fid]
                img = compose_slide(rs.image, geom, code, f"{deck_id} #{slide_no:04d} {fid}")
                _png(out / "slides" / f"{code}.png", img)
                _png(out / "content" / f"{code}.png", rs.image)
                entry = {"slide_no": slide_no, "code": code, "kind": "marker", "block": b.name, "family": fid,
                         "layout_id": layout_ids[fid], "values": rs.values,
                         "ink_boxes": {k: list(v) for k, v in rs.ink_boxes.items()},
                         "image": f"slides/{code}.png", "content_image": f"content/{code}.png"}
                slides.append(entry); items.append(code); slide_no += 1
                if b.twins:
                    tcode = slide_code(plan.deck_no, slide_no)
                    rf = render(scaled_full[fid], vrng, values)
                    _png(out / "slides" / f"{tcode}.png", compose_slide(rf.image, twin_geoms[fid], None))
                    _png(out / "content" / f"{tcode}.png", rf.image)
                    slides.append({**entry, "slide_no": slide_no, "code": tcode, "kind": "twin", "twin_of": code,
                                   "layout_id": layout_ids_full[fid], "ink_boxes": {k: list(v) for k, v in rf.ink_boxes.items()},
                                   "image": f"slides/{tcode}.png", "content_image": f"content/{tcode}.png"})
                    items.append(tcode); slide_no += 1
        if slide_no >= CARD_BASE:
            raise ValueError("too many slides for one deck")
        title_code, end_code = slide_code(plan.deck_no, CARD_BASE + 2 * bi), slide_code(plan.deck_no, CARD_BASE + 2 * bi + 1)
        for c, kind in ((title_code, "title"), (end_code, "end")):
            _png(out / "slides" / f"{c}.png", compose_slide(None, card_geom, c, f"{deck_id} {b.name} {kind}"))
            slides.append({"slide_no": c - plan.deck_no * CODES_PER_DECK, "code": c, "kind": kind, "block": b.name,
                           "image": f"slides/{c}.png"})
        cycles, steps = block_steps(kit, b, len(items), interval)
        blocks.append({"name": b.name, "index": bi, "mode": b.mode, "nominal": b.nominal, "twins": b.twins,
                       "instructions": b.instructions, "items": items, "title_code": title_code,
                       "end_code": end_code, "interval_s": interval if b.mode == "timed" else None,
                       "cycles": cycles, "steps": steps,
                       "duration_s": round(steps * interval, 1) if b.mode == "timed" else None,
                       "photos": (len(items) if b.mode == "still" else 0)})

    manifest = {
        "format": "visrec-physical-deck/1", "kit_id": kit.kit_id, "deck_id": deck_id, "session": session,
        "deck_no": plan.deck_no, "title": plan.title, "display": [W, H],
        "seal_sha256": holdout.seal_sha256, "heldout_session": session in holdout.test_sessions,
        "families": {fid: {"layout_id": layout_ids[fid], "geometry": geoms[fid].to_dict(),
                           "layout_id_full": layout_ids_full[fid], "twin_geometry": twin_geoms[fid].to_dict(),
                           "heldout": fid in holdout.test_ood_families, "describe": fams[fid].describe()}
                     for fid in fam_ids},
        "families_fingerprint": families_fingerprint(fams), "card_geometry": card_geom.to_dict(),
        "timing": {"interval_s": interval, "countdown_s": float(kit.countdown_s),
                   "autoplay_interval_s": float(kit.autoplay_interval_s), "guard_s": float(kit.guard_s),
                   "frames_per_display": int(kit.frames_per_display)},
        "blocks": blocks, "slides": slides,
        "reduced": bool(families_subset or overrides or interval_s),
        "overrides": {"families": families_subset, **(overrides or {}), "interval_s": interval_s},
        "kit_config_sha256": hashlib.sha256(json.dumps(kit.raw, sort_keys=True).encode()).hexdigest()[:16],
    }
    (out / "deck.json").write_text(json.dumps(manifest, indent=1))
    (out / "index.html").write_text(slideshow_html(manifest))
    (out / "checklist.md").write_text(checklist_markdown(kit, session, holdout, manifest=manifest))
    (out / "session_template.yaml").write_text(session_template_yaml(session))
    (out / "README.txt").write_text(
        f"Deck {deck_id} for a {W}x{H} display. Open index.html in a browser (offline), press F for full "
        "screen, H for help. See checklist.md and docs/PHYSICAL_TESTING.md.\n")
    return {"deck": str(out), "deck_id": deck_id, "slides": len(slides),
            "photos": sum(b["photos"] for b in blocks),
            "video_s": sum(b["duration_s"] or 0 for b in blocks), "families": fam_ids}


def load_deck(deck_dir: str | Path) -> dict[str, Any]:
    d = json.loads((Path(deck_dir) / "deck.json").read_text())
    d["_dir"] = str(Path(deck_dir).resolve())
    d["_by_code"] = {s["code"]: s for s in d["slides"]}
    d["_geom"] = {fid: RingGeometry.from_dict(f["geometry"]) for fid, f in d["families"].items()}
    d["_twin_geom"] = {fid: RingGeometry.from_dict(f["twin_geometry"]) for fid, f in d["families"].items()}
    d["_card_geom"] = RingGeometry.from_dict(d["card_geometry"])
    return d


def deck_sha256(deck_dir: str | Path) -> str:
    return hashlib.sha256((Path(deck_dir) / "deck.json").read_bytes()).hexdigest()


# --------------------------------------------------------------------------- checklist
def session_counts(kit: KitConfig, session: str, holdout: Holdout, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Exact shot counts and an owner-time ESTIMATE (kit time_model assumptions) for one session."""
    plan = kit.session(session)
    tm = kit.time_model
    rows = []
    if manifest is not None:
        for b in manifest["blocks"]:
            rows.append((b["name"], b["mode"], b["nominal"], len([c for c in b["items"]]),
                         b["photos"], b["duration_s"] or 0.0, b["twins"], b.get("instructions", "")))
    else:
        nf = len(session_families(kit, plan, holdout))
        for b in plan.blocks:
            n = b.n_slides(nf) * (2 if b.twins else 1)
            cycles, steps = block_steps(kit, b, b.n_slides(nf), float(kit.interval_s))
            dur = steps * float(kit.interval_s) if b.mode == "timed" else 0.0
            rows.append((b.name, b.mode, b.nominal, n, n if b.mode == "still" else 0, dur, b.twins, b.instructions))
    blocks, total_min = [], float(tm["session_overhead_min"])
    attended_video = 0.0
    for name, mode, nominal, n, photos, dur, twins, instr in rows:
        if mode == "still":
            est = photos * float(tm["seconds_per_photo"]) / 60.0 + float(tm["block_setup_min"])
        else:
            unattended = (nominal or {}).get("support") == "tripod" and (nominal or {}).get("motion") == "static"
            est = float(tm["video_setup_min"]) + (0.0 if unattended else dur / 60.0)
            attended_video += 0.0 if unattended else dur / 60.0
        total_min += est
        blocks.append({"block": name, "mode": mode, "nominal": nominal, "slides": n, "photos": photos,
                       "video_min": round(dur / 60.0, 1), "twins": twins, "est_min": round(est, 1),
                       "instructions": instr})
    unattended_min = sum(b["video_min"] for b in blocks if b["mode"] == "timed"
                         and (b["nominal"] or {}).get("support") == "tripod" and (b["nominal"] or {}).get("motion") == "static")
    return {"session": session, "blocks": blocks, "photos": sum(b["photos"] for b in blocks),
            "twin_photos": sum(b["photos"] // 2 for b in blocks if b["twins"]),
            "video_min": round(sum(b["video_min"] for b in blocks), 1),
            "unattended_video_min": round(unattended_min, 1),
            "owner_min_est": int(round(total_min)), "heldout": session in holdout.test_sessions}


def checklist_markdown(kit: KitConfig, session: str, holdout: Holdout, manifest: dict[str, Any] | None = None) -> str:
    c = session_counts(kit, session, holdout, manifest)
    plan = kit.session(session)
    tm = kit.time_model
    role = ("**HELD-OUT (sealed test session)** — capture exactly like the others; its data is never used "
            "for development" if c["heldout"] else "development session")
    L = [f"# Session {session} — {plan.title}", "",
         f"Kit `{kit.kit_id}` · seal `{holdout.seal_sha256[:12]}` · {role}.", "",
         f"**Totals:** {c['photos']} photos ({c['twin_photos']} of them marker-free twins), "
         f"{c['video_min']} min of video ({c['unattended_video_min']} min unattended). "
         f"**Estimated owner time: ~{c['owner_min_est']} min** (ESTIMATE from the kit time_model: "
         f"{tm['seconds_per_photo']} s/photo, {tm['block_setup_min']} min per block change, "
         f"{tm['video_setup_min']} min per video segment, {tm['session_overhead_min']} min set-up + import; "
         "unattended recording not counted).", "",
         "## Before you start", "",
         "- [ ] Deck for this session built once for your monitor (`visrec physical deck`, see docs/PHYSICAL_TESTING.md); same deck for every retake.",
         "- [ ] Flat monitor at its native resolution; scaling 100%; Night Shift / True Tone / auto-brightness off; screen wiped.",
         "- [ ] iPhone: Settings > Camera > Formats > **Most Compatible** (JPEG + H.264); Live Photo off; flash off; 1x lens; HDR video off; 1080p at 30 fps.",
         "- [ ] Open `index.html` in Safari/Chrome on the monitor, press **F** (full screen). The title card shows the display check: scale should read 1.000.",
         "- [ ] Copy `session_template.yaml` to the session folder as `session.yaml` and fill it in (date, phone model, monitor model).",
         "", "## Blocks (in this order)", "",
         "| # | block | mode | distance | angle | lighting | support | slides | photos | video min | est. min |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, b in enumerate(c["blocks"], 1):
        n = b["nominal"] or {}
        L.append(f"| {i} | {b['block']} | {b['mode']} | {n.get('distance', '')} | {n.get('angle', '')} | "
                 f"{n.get('lighting', '')} | {n.get('support', '')}{'/' + n['motion'] if n.get('motion') else ''} | "
                 f"{b['slides']} | {b['photos']} | {b['video_min'] or ''} | {b['est_min']} |")
    L += ["", "## Per block", ""]
    for i, b in enumerate(c["blocks"], 1):
        n = b["nominal"] or {}
        what = (f"take **{b['photos']} photos**: one per slide (press → after each)" if b["mode"] == "still" else
                f"record **one video** of the whole block ({b['video_min']} min): start recording, press Space on the "
                "title card, stop after the END card")
        L.append(f"- [ ] **{i}. {b['block']}** — {what}. Conditions: "
                 + ", ".join(f"{k} {v}" for k, v in n.items()) + ("." if not b["instructions"] else f". {b['instructions']}"))
    L += ["", "## Rules", "",
          "- Keep the whole white ring in view for every photo/frame (the markers are the labels).",
          "- Do not photograph title / END cards (they are ignored if you do). One video per timed block.",
          "- If something goes wrong, re-take the block; extra photos of a slide are fine (each becomes a sample).",
          "- Never delete or edit photos after import; never mix sessions in one folder.",
          "", "## Optional clean digital baseline (~5 min, on the Mac, no camera)", "",
          ("- [ ] Still blocks: start a screen recording (QuickTime > File > New Screen Recording, whole screen), open the "
           "first still block's title card, press **A** (autoplay of the marker slides), stop after END; save it into "
           "`screen_recordings/`. Or take a few full-screen screenshots (Cmd-Shift-3) of slides into `screenshots/`."
           if any(b["mode"] == "still" for b in c["blocks"]) else
           "- [ ] Screen-record one timed block (QuickTime > File > New Screen Recording, Space on its title card, stop "
           "after END) into `screen_recordings/`."),
          "", "## After the session", "",
          "- [ ] Import everything to the Mac: photos -> `<session>/photos/`, videos -> `<session>/videos/` "
          "(clean baseline: screenshots -> `screenshots/`, screen recordings -> `screen_recordings/`).",
          f"- [ ] Run `scripts/device_session.sh <session folder>` and keep the printed `reports/physical/<id>/summary.md`.",
          ""]
    return "\n".join(L)


def session_template_yaml(session: str) -> str:
    return f"""# Session descriptor — fill in, save as session.yaml next to photos/ and videos/.
session: {session}                 # planned session (S1..S4); decides the sealed split
deck: ../kit/{session}               # deck directory used for this capture (relative to this file)
capture_date: 2026-12-31           # YYYY-MM-DD (must be on/after the seal date)
device_model: iPhone ??            # as in Settings > General > About (EXIF is cross-checked)
monitor_model: ??                  # make and model of the monitor shown in the photos
monitor_width_mm: null             # active-area width in mm (optional; enables metric distance)
lighting: room_on                  # default if a block does not say (room_on | dark | glare)
operator: owner
content_owner: "visrec project (synthetic renderer output shown on screen)"
authorization: "self-generated synthetic content on the owner's own equipment"
license: "proprietary, project internal"
camera: {{focal_35mm: null}}         # optional fallback when photos/videos carry no EXIF focal length
simulated: false
notes: ""
"""


# --------------------------------------------------------------------------- slideshow
def slideshow_html(manifest: dict[str, Any]) -> str:
    """Self-contained offline slideshow (no network, no external scripts or fonts)."""
    player = {
        "deck_id": manifest["deck_id"], "display": manifest["display"], "timing": manifest["timing"],
        "heldout": manifest["heldout_session"], "title": manifest["title"],
        "card_geometry": {"content_rect": manifest["card_geometry"]["content_rect"],
                          "ring_rect": manifest["card_geometry"]["ring_rect"],
                          "ring_px": manifest["card_geometry"]["ring_px"]},
        "slides": {str(s["code"]): {"src": s["image"], "kind": s["kind"], "family": s.get("family")}
                   for s in manifest["slides"]},
        "geom": {fid: {"ring_rect": f["geometry"]["ring_rect"], "ring_px": f["geometry"]["ring_px"],
                       "tag_px": f["geometry"]["tag_px"]} for fid, f in manifest["families"].items()},
        "blocks": [{k: b[k] for k in ("name", "mode", "nominal", "twins", "instructions", "items", "title_code",
                                      "end_code", "interval_s", "cycles", "steps", "photos")} for b in manifest["blocks"]],
    }
    data = json.dumps(player, separators=(",", ":")).replace("</", "<\\/")
    return _HTML.replace("__TITLE__", html.escape(manifest["deck_id"])).replace("__DECK__", data)


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ slideshow</title>
<style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;font-family:-apple-system,"Helvetica Neue",Helvetica,Arial,sans-serif}
body.hidecursor{cursor:none}
#stage img{position:fixed;left:0;top:0;width:100vw;height:100vh;object-fit:contain;visibility:hidden}
#stage img.on{visibility:visible}
#card{position:fixed;color:#eee;overflow:hidden;display:none;box-sizing:border-box;padding:2%}
#card h1{margin:0 0 .4em 0;font-size:2.2vw} #card p{margin:.3em 0;font-size:1.25vw;line-height:1.35}
#card .big{font-size:9vw;font-weight:700;text-align:center;margin-top:8%}
#card .warn{color:#ffb347} #card table{font-size:1.1vw;border-collapse:collapse} #card td{padding:.1em .8em .1em 0}
#hud{position:fixed;color:#444;white-space:nowrap;display:none;font-variant-numeric:tabular-nums}
#help{position:fixed;right:1vw;bottom:1vw;background:rgba(30,30,30,.92);color:#ddd;padding:1em 1.4em;
 font-size:14px;line-height:1.5;border-radius:6px;display:none;max-width:40vw}
</style></head>
<body class="hidecursor">
<div id="stage"><img id="imgA" alt=""><img id="imgB" alt=""></div>
<div id="card"></div><div id="hud"></div>
<div id="help"><b>__TITLE__</b><br>
F full screen · H this help · → / Space / PageDown next · ← / PageUp previous<br>
N / P next / previous block · R restart this block · Space on a timed title card: start the countdown<br>
A (still block): autoplay for a screen recording (clean baseline) · Esc: stop playback<br>
L download the playback log (JSON) · Photograph every slide, including the marker-free twins.</div>
<script>
"use strict";
const D = __DECK__;
const $ = id => document.getElementById(id);
const imgs = [$("imgA"), $("imgB")]; let front = 0;
const cache = new Map();
const log = {deck_id: D.deck_id, user_agent: navigator.userAgent, events: []};
let bi = 0, pos = -1, timer = null, play = null;   // pos -1 = title card of block bi

function ev(o){ o.t = performance.now(); o.wall = Date.now(); log.events.push(o); }
function src(code){ return D.slides[String(code)].src; }
function preload(code){
  if (code == null || cache.has(code)) return cache.get(code);
  const im = new Image(); im.src = src(code);
  const p = (im.decode ? im.decode() : Promise.resolve()).catch(() => {}).then(() => im);
  cache.set(code, p); return p;
}
function show(code, info){
  const back = imgs[1 - front];
  back.src = src(code);
  const swap = () => { back.classList.add("on"); imgs[front].classList.remove("on"); front = 1 - front;
    requestAnimationFrame(() => ev(Object.assign({type: "shown", code: code}, info || {}))); };
  if (back.decode) back.decode().then(swap, swap); else swap();
}
function displayRect(){
  const W = D.display[0], H = D.display[1], s = Math.min(innerWidth / W, innerHeight / H);
  return {s: s, ox: (innerWidth - W * s) / 2, oy: (innerHeight - H * s) / 2};
}
function placeIn(el, rect){ const r = displayRect();
  el.style.left = (r.ox + rect[0] * r.s) + "px"; el.style.top = (r.oy + rect[1] * r.s) + "px";
  el.style.width = ((rect[2] - rect[0]) * r.s) + "px"; el.style.height = ((rect[3] - rect[1]) * r.s) + "px"; }
function scaleInfo(){
  const dpr = window.devicePixelRatio || 1, r = displayRect();
  const sc = (r.s * dpr).toFixed(3);
  const ok = Math.abs(r.s * dpr - 1) < 0.01;
  return `<p class="${ok ? "" : "warn"}">Display check: deck ${D.display[0]}×${D.display[1]} px, window ` +
    `${Math.round(innerWidth * dpr)}×${Math.round(innerHeight * dpr)} device px (DPR ${dpr}) → scale ${sc}` +
    (ok ? " ✓" : " — not 1:1: rebuild the deck for this display or check full screen / scaling") + `</p>`;
}
function card(html){ const c = $("card"); c.innerHTML = html; placeIn(c, D.card_geometry.content_rect); c.style.display = "block"; }
function hideCard(){ $("card").style.display = "none"; }
function nominal(b){ return Object.entries(b.nominal || {}).map(([k, v]) => `<td>${k}</td><td><b>${v}</b></td>`).join(""); }
function titleCard(){
  const b = D.blocks[bi]; pos = -1; stopPlay();
  show(b.title_code, {block: b.name, kind: "title"});
  const what = b.mode === "still" ? `${b.items.length} slides → <b>${b.photos} photos</b>` +
      (b.twins ? " (every slide is followed by its marker-free twin: photograph both, do not move the phone)" : "") +
      ". Press → to start."
    : `<b>timed video</b>: ${b.steps} slides × ${b.interval_s} s = ${(b.steps * b.interval_s / 60).toFixed(1)} min` +
      (b.cycles > 1 ? ` (${b.cycles} cycles)` : "") + `. Start recording, then press <b>Space</b>. Stop after the END card.`;
  card(`<h1>${D.heldout ? "<span class=warn>HELD-OUT</span> · " : ""}${D.deck_id} · block ${bi + 1}/${D.blocks.length}: ${b.name}</h1>` +
       `<table><tr>${nominal(b)}</tr></table><p>${what}</p><p>${b.instructions || ""}</p>${scaleInfo()}` +
       `<p style="color:#888">H help · F full screen · N/P change block</p>`);
  b.items.slice(0, 3).forEach(preload);
}
function endCard(){ const b = D.blocks[bi]; stopPlay(); pos = b.mode === "still" ? b.items.length : b.steps;
  show(b.end_code, {block: b.name, kind: "end"});
  card(`<div class="big">END</div><p style="text-align:center">block ${b.name} finished — stop recording · N for the next block</p>`); }
function showStill(){
  const b = D.blocks[bi]; hideCard();
  const code = b.items[pos]; show(code, {block: b.name, pos: pos});
  for (let k = 1; k <= 3; k++) preload(b.items[pos + k]);
}
function next(){ const b = D.blocks[bi];
  if (b.mode !== "still" || play) return;
  if (pos + 1 >= b.items.length) { endCard(); return; }
  pos += 1; showStill(); }
function prev(){ const b = D.blocks[bi]; if (b.mode !== "still" || play) return;
  if (pos <= 0) { titleCard(); return; } if (pos >= b.items.length) pos = b.items.length;
  pos -= 1; showStill(); }
function hud(text, code){
  const h = $("hud"); if (!text) { h.style.display = "none"; return; }
  const fam = D.slides[String(code)].family, g = D.geom[fam];
  const r = displayRect(), X0 = g.ring_rect[0], X1 = g.ring_rect[2], Y0 = g.ring_rect[1], bpx = g.ring_px;
  // the HUD must stay between the two top data tags (at 1/3 and 2/3) and out of their quiet zone
  const gap = ((X1 - X0) / 3 - g.tag_px - (bpx - g.tag_px)) * r.s, fs = bpx * 0.3 * r.s;
  h.style.fontSize = fs + "px"; h.textContent = text; h.style.display = "block";
  if (h.offsetWidth > gap) h.style.fontSize = (fs * gap / h.offsetWidth) + "px";
  h.style.left = (r.ox + ((X0 + X1) / 2) * r.s - h.offsetWidth / 2) + "px";
  h.style.top = (r.oy + (Y0 + bpx / 2) * r.s - h.offsetHeight / 2) + "px";
}
function stopPlay(){ if (play) { cancelAnimationFrame(play.raf); ev({type: "stop", block: D.blocks[bi].name, step: play.step}); }
  play = null; hud(""); }
function startTimed(autoplay){
  const b = D.blocks[bi]; hideCard();
  const interval = (autoplay ? D.timing.autoplay_interval_s : b.interval_s) * 1000;
  const items = autoplay ? b.items.filter(c => D.slides[String(c)].kind === "marker") : b.items;
  const steps = autoplay ? items.length : b.steps;
  const countdown = autoplay ? 1000 : D.timing.countdown_s * 1000;
  const t0 = performance.now() + countdown;
  play = {step: -1, raf: 0, t0: t0, autoplay: autoplay};
  ev({type: "block_start", block: b.name, autoplay: autoplay, t0: t0, interval_ms: interval, steps: steps});
  items.slice(0, 4).forEach(preload);
  const tick = () => {
    const now = performance.now();
    if (now < t0) { card(`<div class="big">${Math.ceil((t0 - now) / 1000)}</div><p style="text-align:center">recording?</p>`); }
    else {
      const j = Math.floor((now - t0) / interval);
      if (j >= steps) { ev({type: "block_end", block: b.name}); endCard(); return; }
      if (j !== play.step) {
        hideCard(); play.step = j; const code = items[j % items.length];
        show(code, {block: b.name, step: j, t_sched: t0 + j * interval});
        for (let k = 1; k <= 4; k++) preload(items[(j + k) % items.length]);
      }
      const el = (now - t0) / 1000;
      hud(`${D.deck_id} · ${b.name} · step ${j + 1}/${steps} · ${Math.floor(el / 60)}:${(el % 60).toFixed(1).padStart(4, "0")}`, items[j % items.length]);
    }
    play.raf = requestAnimationFrame(tick);
  };
  play.raf = requestAnimationFrame(tick);
}
function downloadLog(){
  const blob = new Blob([JSON.stringify(log, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `playback_${D.deck_id}_${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
  document.body.appendChild(a); a.click(); a.remove();
}
document.addEventListener("keydown", e => {
  const b = D.blocks[bi], k = e.key;
  if (k === "f" || k === "F") { (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {}); }
  else if (k === "h" || k === "H") { const h = $("help"); h.style.display = h.style.display === "block" ? "none" : "block"; }
  else if (k === "l" || k === "L") downloadLog();
  else if (k === "Escape") { if (play) endCard(); }
  else if (k === "n" || k === "N") { stopPlay(); bi = Math.min(D.blocks.length - 1, bi + 1); titleCard(); }
  else if (k === "p" || k === "P") { stopPlay(); bi = Math.max(0, bi - 1); titleCard(); }
  else if (k === "r" || k === "R") { stopPlay(); titleCard(); }
  else if ((k === "a" || k === "A") && b.mode === "still" && !play) startTimed(true);
  else if (k === " " && b.mode === "timed" && pos === -1 && !play) startTimed(false);
  else if (k === "ArrowRight" || k === " " || k === "PageDown") next();
  else if (k === "ArrowLeft" || k === "PageUp") prev();
  else return;
  e.preventDefault();
});
addEventListener("resize", () => { if (pos === -1 && !play) titleCard();
  else if ($("card").style.display === "block") placeIn($("card"), D.card_geometry.content_rect); });
ev({type: "load", display: D.display, dpr: window.devicePixelRatio || 1, inner: [innerWidth, innerHeight]});
titleCard();
</script></body></html>
"""
