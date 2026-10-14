"""Confere os adaptadores contra os dados reais em data/raw. Pula a fonte que não estiver baixada."""

from pathlib import Path

import pytest
import yaml

from src.sources import ADAPTERS
from src.taxonomy import Taxonomy

CFGS = yaml.safe_load(Path("configs/sources.yaml").read_text())
TAX = Taxonomy.load()


@pytest.fixture(scope="module", params=sorted(ADAPTERS))
def records(request):
    name = request.param
    if not Path(CFGS[name]["root"]).exists():
        pytest.skip(f"{name} não baixado")
    return name, list(ADAPTERS[name](CFGS[name]))


def test_every_source_class_is_mapped(records):
    name, recs = records
    seen = {o.cls for r in recs for o in r.objects}
    missing = seen - set(TAX.maps[name])
    assert not missing, f"{name}: classes sem decisão em taxonomy.yaml: {missing}"


def test_images_exist_and_stems_unique_within_split(records):
    # Entre splits pode repetir (WaRP e ZeroWaste repetem); build_dataset resolve isso.
    name, recs = records
    assert all(r.image.is_file() for r in recs)
    keys = [(r.split, r.stem) for r in recs]
    assert len(keys) == len(set(keys))


def test_has_train_val_test(records):
    name, recs = records
    assert {r.split for r in recs} == {"train", "val", "test"}


def test_boxes_are_inside_image_with_tolerance(records):
    name, recs = records
    bad = [(r.stem, o) for r in recs for o in r.objects
           if o.x1 < -2 or o.y1 < -2 or o.x2 > r.width + 2 or o.y2 > r.height + 2 or o.x2 <= o.x1 or o.y2 <= o.y1]
    assert len(bad) <= 0.001 * sum(len(r.objects) for r in recs), bad[:5]
