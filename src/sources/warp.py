"""WaRP-D: já vem em YOLO (<split>/images, <split>/labels, classes.txt).

Não há val oficial: 10% do train vira val por hash do nome.
"""

from pathlib import Path

from PIL import Image

from src.records import Obj, Record, hash_split, yolo_to_xyxy

VAL_FRAC = 0.1


def load(cfg):
    root = Path(cfg["root"])
    names = (root / "classes.txt").read_text().split()
    for folder in ("train", "test"):
        for path in sorted((root / folder / "images").iterdir()):
            with Image.open(path) as im:
                w, h = im.size
            objs = []
            label = root / folder / "labels" / f"{path.stem}.txt"
            for line in label.read_text().splitlines() if label.exists() else []:
                if line.strip():
                    c, *box = line.split()
                    objs.append(Obj(names[int(c)], *yolo_to_xyxy(*map(float, box), w, h)))
            split = "test" if folder == "test" else hash_split(path.stem, VAL_FRAC)
            yield Record("warp", split, path, path.stem, w, h, objs)
