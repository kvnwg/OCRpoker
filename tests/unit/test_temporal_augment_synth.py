import numpy as np

from visrec.augment.pipeline import AugmentationPipeline
from visrec.data.synth.camera import CaptureParams, capture
from visrec.data.synth.render import find_fonts, make_family, render
from visrec.temporal import fuse_records, segment_static_windows
from visrec.types import FieldResult, FieldStatus, RecordResult


def _rec(i, value, status=FieldStatus.ACCEPTED):
    return RecordResult(str(i), "t", {"a": FieldResult("a", status, value if status == FieldStatus.ACCEPTED else None,
                                                       value, 0.9, 0.9)}, None)


def test_fusion_consensus():
    r = fuse_records([_rec(0, "12"), _rec(1, "12"), _rec(2, "17")])
    assert r.fields["a"].status == FieldStatus.ACCEPTED and r.fields["a"].value == "12"


def test_fusion_refuses_on_disagreement():
    r = fuse_records([_rec(0, "12"), _rec(1, "17")])
    assert r.fields["a"].status == FieldStatus.LOW_CONFIDENCE and r.fields["a"].value is None


def test_fusion_ignores_rejected_reads():
    r = fuse_records([_rec(0, "12", FieldStatus.LOW_CONFIDENCE), _rec(1, "12", FieldStatus.LOW_CONFIDENCE)])
    assert r.fields["a"].value is None


def test_segment_static_windows():
    a = np.zeros((48, 64, 3), np.uint8); b = np.full((48, 64, 3), 200, np.uint8)
    assert segment_static_windows([a, a, b, b, b]) == [[0, 1], [2, 3, 4]]


def test_augmentation_seeded_and_recorded():
    aug = AugmentationPipeline.from_config([{"op": "noise", "p": 1.0, "sigma": [1, 5]},
                                            {"op": "jpeg", "p": 1.0, "quality": [40, 60]}])
    img = np.full((32, 64, 3), 128, np.uint8)
    a, la = aug(img, np.random.default_rng(1))
    b, lb = aug(img, np.random.default_rng(1))
    assert np.array_equal(a, b) and la == lb and len(la) == 2


def test_synthetic_render_and_capture_deterministic():
    fonts = find_fonts()
    fam = make_family("famT", np.random.default_rng(0), fonts)
    r1 = render(fam, np.random.default_rng(5)); r2 = render(fam, np.random.default_rng(5))
    assert r1.values == r2.values and np.array_equal(r1.image, r2.image)
    p = CaptureParams(out_size=(800, 600), yaw=20, pitch=-10, screen_frac=0.95, lens_k1=0.1, moire=0.5)
    cap = capture(r1.image, r1.ink_boxes, p, np.random.default_rng(0))
    q = cap.quad
    assert (q[:, 0] >= 0).all() and (q[:, 0] < 800).all() and (q[:, 1] >= 0).all() and (q[:, 1] < 600).all()
    assert set(cap.visible_frac) == set(r1.values)
    assert all(0 <= v <= 1 for v in cap.visible_frac.values())


def test_family_layout_matches_rendered_slots():
    fonts = find_fonts()
    fam = make_family("famT", np.random.default_rng(2), fonts)
    lay = fam.layout()
    r = render(fam, np.random.default_rng(0))
    W, H = fam.canvas
    for f in lay.fields:  # rendered ink must lie inside the layout slot (small tolerance)
        x0, y0, x1, y1 = f.pixel_box(W, H)
        bx0, by0, bx1, by1 = r.ink_boxes[f.name]
        assert bx0 >= x0 - 3 and bx1 <= x1 + 3 and by0 >= y0 - 6 and by1 <= y1 + 6
