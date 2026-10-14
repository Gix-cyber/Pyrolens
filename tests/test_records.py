import pytest

from src.records import coco_to_xyxy, hash_split, xyxy_to_yolo, yolo_to_xyxy


def test_coco_to_yolo_known_values():
    x1, y1, x2, y2 = coco_to_xyxy([100, 50, 200, 100])
    assert (x1, y1, x2, y2) == (100, 50, 300, 150)
    assert xyxy_to_yolo(x1, y1, x2, y2, 400, 200) == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_yolo_roundtrip():
    box = (12.5, 40.0, 900.25, 1000.0)
    assert yolo_to_xyxy(*xyxy_to_yolo(*box, 1920, 1080), 1920, 1080) == pytest.approx(box)


def test_hash_split_is_deterministic_and_proportional():
    stems = [f"img_{i}" for i in range(20000)]
    splits = [hash_split(s, 0.15, 0.15) for s in stems]
    assert splits == [hash_split(s, 0.15, 0.15) for s in stems]
    for name, frac in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
        assert splits.count(name) / len(stems) == pytest.approx(frac, abs=0.02)
