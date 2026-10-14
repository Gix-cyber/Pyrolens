from collections import Counter, defaultdict

from src.build_dataset import clip_box, dedupe_across_splits
from src.records import Obj, Record


def rec(stem, split):
    return Record("s", split, None, stem, 100, 100)


def test_dedupe_keeps_most_protected_split():
    stats = defaultdict(Counter)
    kept = {r.stem: r.split for r in dedupe_across_splits(
        [rec("a", "train"), rec("a", "test"), rec("b", "val"), rec("b", "train"), rec("c", "train")], stats)}
    assert kept == {"a": "test", "b": "val", "c": "train"}
    assert stats["train"]["cross_split_duplicates_removed"] == 2


def test_clip_box_clips_and_drops_slivers():
    assert clip_box(Obj("x", -5, 10, 50, 120), 100, 100) == (0.0, 10.0, 50.0, 100.0)
    assert clip_box(Obj("x", 98.5, 10, 130, 50), 100, 100) is None
