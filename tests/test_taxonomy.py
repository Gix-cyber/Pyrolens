import pytest

from src.records import Obj, Record
from src.taxonomy import Taxonomy, UnmappedClassError

CFG = {
    "mode": "multiclass",
    "binary_name": "contaminant",
    "classes": ["paper_cardboard", "rigid_plastic", "soft_plastic", "metal"],
    "sources": {"s": {"map": {"box": "paper_cardboard", "can": "metal", "glass": "background", "mystery": "drop_image"}}},
}


def rec(*classes):
    return Record("s", "train", None, "x", 100, 100, [Obj(c, 0, 0, 10, 10) for c in classes])


def test_multiclass_ids_follow_class_order():
    assert [cid for cid, _ in Taxonomy(CFG).apply(rec("box", "can"))] == [0, 3]


def test_background_removes_object_keeps_image():
    assert [cid for cid, _ in Taxonomy(CFG).apply(rec("glass", "can"))] == [3]


def test_drop_image_removes_whole_image():
    assert Taxonomy(CFG).apply(rec("can", "mystery")) is None


def test_unmapped_class_raises():
    with pytest.raises(UnmappedClassError):
        Taxonomy(CFG).apply(rec("can", "banana"))


def test_binary_collapses_to_one_class():
    tax = Taxonomy(CFG, mode="binary")
    assert tax.names == ["contaminant"]
    assert [cid for cid, _ in tax.apply(rec("box", "can", "glass"))] == [0, 0]


def test_invalid_target_rejected():
    bad = {**CFG, "sources": {"s": {"map": {"box": "cardboard_typo"}}}}
    with pytest.raises(ValueError):
        Taxonomy(bad)


def test_real_taxonomy_loads():
    tax = Taxonomy.load()
    assert tax.names == ["paper_cardboard", "rigid_plastic", "soft_plastic", "metal"]
