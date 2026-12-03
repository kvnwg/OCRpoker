import pytest

from visrec.layout import FieldSpec, LayoutSpec
from visrec.types import Candidate, FieldStatus
from visrec.validate.normalize import normalize
from visrec.validate.validators import validate_field


def test_layout_roundtrip(layout):
    assert LayoutSpec.from_dict(layout.to_dict()) == layout


def test_bad_bbox_rejected():
    with pytest.raises(ValueError):
        FieldSpec("x", (0.5, 0.1, 0.4, 0.2))


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        FieldSpec("x", (0.1, 0.1, 0.4, 0.2), kind="money")


def test_duplicate_field_names_rejected(layout):
    d = layout.to_dict()
    d["fields"].append(dict(d["fields"][0]))
    with pytest.raises(ValueError):
        LayoutSpec.from_dict(d)


def test_pixel_box_clamped(layout):
    assert layout.field("amount").pixel_box(400, 200, pad=10) == (0, 0, 400, 200)


def test_normalize_never_changes_characters():
    # O and 0, l and 1 must remain distinct: no guessing
    assert normalize("1O,0l", "integer") == "1O,0l"
    assert normalize(" 1 234 ", "integer") == "1234"
    assert normalize("−5", "integer") == "-5"
    assert normalize("  Hello   World ", "text") == "Hello World"


@pytest.mark.parametrize("cands,thr,status", [
    ([], 0.5, FieldStatus.NOT_DETECTED),
    ([Candidate("12.50", 0.9)], 0.5, FieldStatus.ACCEPTED),
    ([Candidate("12.50", 0.3)], 0.5, FieldStatus.LOW_CONFIDENCE),
    ([Candidate("12a50", 0.99)], 0.5, FieldStatus.INVALID_FORMAT),
    ([Candidate("   ", 0.99)], 0.5, FieldStatus.NOT_DETECTED),
])
def test_validate_status(layout, cands, thr, status):
    r = validate_field(layout.field("amount"), cands, thr)
    assert r.status == status
    # value is populated if and only if accepted
    assert (r.value is not None) == (status == FieldStatus.ACCEPTED)


def test_rejected_keeps_raw_text_for_diagnostics(layout):
    r = validate_field(layout.field("amount"), [Candidate("12.50", 0.1)], 0.5)
    assert r.value is None and r.raw_text == "12.50"
