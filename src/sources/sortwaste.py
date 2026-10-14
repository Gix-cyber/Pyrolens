"""SortWaste: COCO por split em <split>/annotations/<split>_coco.json, imagens em <split>/images/.

Os frames vêm de só dois vídeos (0008, 0019), em blocos consecutivos de ~195 frames por split.
"""

import json
from pathlib import Path

from src.records import Obj, Record, coco_to_xyxy


def load(cfg):
    root = Path(cfg["root"])
    for split, folder in cfg["splits"].items():
        coco = json.loads((root / folder / "annotations" / f"{folder}_coco.json").read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by_image = {}
        for a in coco["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            path = root / folder / "images" / im["file_name"]
            objs = [Obj(cats[a["category_id"]], *coco_to_xyxy(a["bbox"])) for a in by_image.get(im["id"], [])]
            yield Record("sortwaste", split, path, path.stem, im["width"], im["height"], objs)
