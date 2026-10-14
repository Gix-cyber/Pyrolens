"""Formato comum que todo adaptador de fonte produz, e conversões de caixa."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Obj:
    cls: str  # classe original da fonte, antes do mapeamento
    x1: float  # pixels absolutos, na orientação em que a imagem é exibida
    y1: float
    x2: float
    y2: float


@dataclass
class Record:
    source: str
    split: str  # train | val | test
    image: Path
    stem: str  # nome único dentro da fonte, sem extensão
    width: int
    height: int
    objects: list[Obj] = field(default_factory=list)

#to revendo o uso de bbox de maneira geral mas por ora segue assim (e treina os moedlos como esta, ainda to pensando sobre isso)
def coco_to_xyxy(bbox):
    x, y, w, h = bbox
    return x, y, x + w, y + h


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    return (
        (cx - w / 2) * img_w,
        (cy - h / 2) * img_h,
        (cx + w / 2) * img_w,
        (cy + h / 2) * img_h,
    )


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    return (
        (x1 + x2) / 2 / img_w,
        (y1 + y2) / 2 / img_h,
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    )


def hash_split(stem, val_frac, test_frac=0.0):
    """Split determinístico pelo nome: não depende da ordem dos arquivos nem de seed global."""
    u = int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"
