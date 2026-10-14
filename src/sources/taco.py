"""TACO: um único annotations.json (COCO), imagens em batch_*/.

As caixas e o width/height do json estão na orientação JÁ ROTACIONADA pelo EXIF
(conferido nas 1500 imagens). O build regrava as fotos com a rotação aplicada.
Sem split oficial: 70/15/15 por hash do nome.
"""

import json
from pathlib import Path

from src.records import Obj, Record, coco_to_xyxy, hash_split

VAL_FRAC, TEST_FRAC = 0.15, 0.15


def load(cfg):
    root = Path(cfg["root"])
    coco = json.loads((root / "annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        path = root / im["file_name"]
        stem = im["file_name"].rsplit(".", 1)[0].replace("/", "_")  # batch_1/000006 -> batch_1_000006
        objs = [Obj(cats[a["category_id"]], *coco_to_xyxy(a["bbox"])) for a in by_image.get(im["id"], [])]
        yield Record("taco", hash_split(stem, VAL_FRAC, TEST_FRAC), path, stem, im["width"], im["height"], objs)
