import cv2
import numpy as np
import pytest

from visrec.data.synth.camera import CaptureParams, capture
from visrec.physical.deck import compose_slide, full_bleed_geometry
from visrec.physical.markers import (CORNER_IDS, DIGIT_BASE, HI_OFFSET, LO_OFFSET, MAX_CODE, TagDetector, content_quad,
                                     encode_code, fit_content, get_dictionary, locate_markers,
                                     polygon_visible_fraction, project, ring_geometry, tag_role)

DISPLAY = (1280, 720)


def _geom(content=(1440, 900)):
    cw, ch, b = fit_content(DISPLAY, content, 0.07)
    return ring_geometry(DISPLAY, (cw, ch), b)


def _slide(code, geom, content_value=60):
    W, H = geom.display
    x0, y0, x1, y1 = geom.content_rect
    return compose_slide(np.full((y1 - y0, x1 - x0, 3), content_value, np.uint8), geom, code)


def test_code_encoding_roundtrip_and_disjoint_ranges():
    for code in (0, 1, DIGIT_BASE - 1, DIGIT_BASE, 5011, MAX_CODE):
        hi, lo = encode_code(code)
        assert tag_role(hi) == "hi" and tag_role(lo) == "lo"
        assert (hi - HI_OFFSET) * DIGIT_BASE + (lo - LO_OFFSET) == code
    assert all(tag_role(i) == "corner" for i in CORNER_IDS)
    assert LO_OFFSET + DIGIT_BASE <= len(get_dictionary().bytesList)
    with pytest.raises(ValueError):
        encode_code(MAX_CODE + 1)


def test_ring_geometry_tags_inside_ring_outside_content():
    g = _geom()
    assert len(g.slots) == 10
    X0, Y0, X1, Y1 = g.ring_rect
    x0, y0, x1, y1 = g.content_rect
    for s in g.slots:
        assert X0 <= s.x and s.x + s.size <= X1 and Y0 <= s.y and s.y + s.size <= Y1
        overlap_x = min(s.x + s.size, x1) - max(s.x, x0)
        overlap_y = min(s.y + s.size, y1) - max(s.y, y0)
        assert overlap_x <= 0 or overlap_y <= 0, "a tag covers content"


def test_identity_slide_reads_code_and_exact_quad():
    g = _geom()
    img = _slide(5011, g)
    fix = locate_markers(img, g, TagDetector())
    assert fix.ok and fix.code == 5011 and fix.n_tags == 10
    assert np.abs(content_quad(fix.H, g) - g.content_corners()).max() < 0.3


def test_torn_frame_is_a_conflict():
    g = _geom()
    a, b = _slide(5011, g), _slide(5012, g)
    torn = a.copy(); torn[DISPLAY[1] // 2:] = b[DISPLAY[1] // 2:]   # rolling-shutter tear mid-frame
    fix = locate_markers(torn, g, TagDetector())
    assert fix.code_status == "conflict" and fix.code is None


def test_stray_tag_in_content_is_ignored():
    g = _geom()
    img = _slide(5011, g, content_value=255)
    stray = cv2.aruco.generateImageMarker(get_dictionary(), HI_OFFSET + 3, 40)
    x0, y0 = g.content_rect[:2]
    img[y0 + 200:y0 + 240, x0 + 300:x0 + 340] = stray[:, :, None]
    fix = locate_markers(img, g, TagDetector())
    assert fix.ok and fix.code == 5011 and fix.n_stray >= 1


@pytest.mark.parametrize("kw", [dict(yaw=0), dict(yaw=35, pitch=8), dict(yaw=-25, moire=0.5), dict(yaw=10, motion_len=5),
                                dict(yaw=5, glare=[{"u": 0.2, "v": 0.15, "sigma": 0.1, "intensity": 0.7}])])
def test_marker_quad_matches_simulated_camera(kw):
    g = _geom()
    slide = _slide(7777, g)
    p = CaptureParams(out_size=(1600, 1200), screen_frac=0.75, noise_sigma=3, **kw)
    cap = capture(slide, {}, p, np.random.default_rng(1))
    Ht = cv2.getPerspectiveTransform(np.array([[0, 0], [1280, 0], [1280, 720], [0, 720]], np.float32), cap.quad)
    fix = locate_markers(cap.image, g, TagDetector())
    assert fix.ok and fix.code == 7777
    err = np.linalg.norm(content_quad(fix.H, g) - project(Ht, g.content_corners()), axis=1).max()
    assert err < 1.5, err


def test_visible_fraction():
    poly = np.array([[-50, 10], [50, 10], [50, 30], [-50, 30]], float)
    assert abs(polygon_visible_fraction(poly, (100, 100)) - 0.505) < 0.02
    assert polygon_visible_fraction(poly + 100, (100, 100)) == 1.0 or polygon_visible_fraction(poly + 100, (400, 400)) == 1.0


def test_full_bleed_twin_geometry_fills_display():
    g = full_bleed_geometry(DISPLAY, (1440, 900))
    x0, y0, x1, y1 = g.content_rect
    assert y0 == 0 and y1 == 720 and x1 - x0 == 1152 and g.ring_px == 0 and not g.slots
