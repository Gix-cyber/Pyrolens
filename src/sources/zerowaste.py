"""ZeroWaste-f: COCO por split, imagens em <split>/data/.

<split>/sem_seg/ tem os MESMOS nomes de arquivo, mas são mapas de rótulo. O treino
anterior leu sem_seg por engano e deu mAP 0.98 falso. Aqui o caminho é fixo em data/
e a primeira imagem de cada split é conferida.
"""

import json
from pathlib import Path

from PIL import Image

from src.records import Obj, Record, coco_to_xyxy


def load(cfg):
    root = Path(cfg["root"])
    for split, folder in cfg["splits"].items():
        coco = json.loads((root / folder / "labels.json").read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by_image = {}
        for a in coco["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)
        for i, im in enumerate(coco["images"]):
            path = root / folder / "data" / im["file_name"]
            if i == 0:
                check_rgb(path)
            objs = [Obj(cats[a["category_id"]], *coco_to_xyxy(a["bbox"])) for a in by_image.get(im["id"], [])]
            yield Record("zerowaste", split, path, path.stem, im["width"], im["height"], objs)


def check_rgb(path):
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise RuntimeError(f"{path} está em modo {im.mode}, não RGB: isso é mapa de rótulo?")
