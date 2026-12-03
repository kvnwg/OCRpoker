import cv2
import numpy as np
import pytest

from visrec.data.synth.camera import lens_distort, lens_distort_points
from visrec.geometry.screen import ContourScreenDetector, corner_error, order_quad, quad_iou, rectify
from visrec.preprocess.ops import OPS
from visrec.preprocess.pipeline import OpPipeline


def test_order_quad_any_permutation():
    q = np.array([[10, 10], [100, 12], [98, 80], [12, 78]], np.float32)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        np.testing.assert_array_equal(order_quad(q[perm]), q)


def test_rectify_inverts_homography():
    canvas = np.zeros((200, 300, 3), np.uint8)
    cv2.putText(canvas, "42", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    dst = np.float32([[50, 40], [420, 70], [400, 330], [70, 300]])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [300, 0], [300, 200], [0, 200]]), dst)
    photo = cv2.warpPerspective(canvas, H, (500, 400))
    back = rectify(photo, dst, 300, 200)
    diff = np.abs(back.astype(int) - canvas.astype(int)).mean()
    assert diff < 8


def test_detector_finds_screen():
    img = np.full((600, 800, 3), (90, 120, 150), np.uint8)
    quad = np.float32([[150, 120], [640, 150], [620, 470], [170, 450]])
    cv2.fillConvexPoly(img, quad.astype(np.int32), (240, 240, 240))
    loc = ContourScreenDetector(expected_aspect=1.55).detect(img)
    assert loc.quad is not None
    assert quad_iou(loc.quad, quad) > 0.95
    assert corner_error(loc.quad, quad) < 0.01


def test_detector_reports_failure_on_blank():
    loc = ContourScreenDetector().detect(np.full((300, 400, 3), 128, np.uint8))
    assert loc.quad is None and loc.score == 0.0


def test_lens_point_mapping_consistent_with_image_warp():
    img = np.zeros((480, 640), np.uint8)
    p = np.array([[100.0, 80.0]])
    cv2.circle(img, (100, 80), 3, 255, -1)
    k1 = 0.1
    d = lens_distort(img, k1)
    q = lens_distort_points(p, (640, 480), k1)[0]
    ys, xs = np.nonzero(d > 128)
    assert abs(xs.mean() - q[0]) < 1.5 and abs(ys.mean() - q[1]) < 1.5


@pytest.mark.parametrize("name", sorted(OPS))
def test_every_op_keeps_uint8_and_accepts_gray_and_color(name):
    rng = np.random.default_rng(0)
    for img in (rng.integers(0, 255, (40, 120, 3), dtype=np.uint8), rng.integers(0, 255, (40, 120), dtype=np.uint8)):
        out = OPS[name](img)
        assert out.dtype == np.uint8 and out.size > 0


def test_normalize_polarity_inverts_light_on_dark():
    img = np.zeros((40, 120), np.uint8)
    cv2.putText(img, "88", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    out = OPS["normalize_polarity"](img)
    assert out.mean() > 128  # now a light background


def test_pipeline_rejects_unknown_op():
    with pytest.raises(ValueError):
        OpPipeline.from_config([{"op": "does_not_exist"}])


def test_pipeline_applies_in_order():
    p = OpPipeline.from_config(["to_gray", {"op": "rescale_height", "height": 80}])
    out = p(np.zeros((40, 100, 3), np.uint8))
    assert out.shape == (80, 200)
