"""Fontes brutas + taxonomia -> um dataset YOLO por fonte.

Saída: data/built/<mode>/<fonte>/{images,labels}/{train,val,test}/<fonte>__<stem>.<ext>
       + data.yaml (só essa fonte) + stats.json

Cada fonte fica em pasta própria e com test próprio: os experimentos combinam fontes
listando várias pastas de train, e o test de cada fonte é avaliado separado.

Uso: python -m src.build_dataset [--sources zerowaste warp taco] [--mode binary]
"""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from src.records import xyxy_to_yolo
from src.sources import ADAPTERS
from src.taxonomy import Taxonomy

MIN_BOX_PX = 2  # caixas menores que isso (após o clip) são ruído de anotação


def clip_box(obj, w, h):
    x1, y1 = max(0.0, obj.x1), max(0.0, obj.y1)
    x2, y2 = min(float(w), obj.x2), min(float(h), obj.y2)
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None
    return x1, y1, x2, y2


def reencode(src, dst, expected_size, max_side):
    """Aplica a rotação EXIF, reduz e salva como JPEG sem EXIF. Devolve o fator de escala."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != tuple(expected_size):
            raise RuntimeError(f"{src}: tamanho {im.size} após EXIF difere da anotação {expected_size}")
        scale = min(1.0, max_side / max(im.size))
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        im.save(dst, quality=95)
    return scale


def dedupe_across_splits(records, stats):
    """Mesmo nome em mais de um split = mesma imagem (conferido no WaRP e no ZeroWaste).

    Fica só no split mais protegido (test > val > train), para o test não vazar no treino.
    Duplicatas com nomes diferentes não são pegas aqui; o audit procura por dHash.
    """
    priority = {"test": 0, "val": 1, "train": 2}
    best = {}
    for rec in records:
        cur = best.get(rec.stem)
        if cur is None or priority[rec.split] < priority[cur.split]:
            if cur is not None:
                stats[cur.split]["cross_split_duplicates_removed"] += 1
            best[rec.stem] = rec
        else:
            stats[rec.split]["cross_split_duplicates_removed"] += 1
    return best.values()


def _reencode_job(args):
    return reencode(*args)


def build_source(name, cfg, tax, out_root):
    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    max_side = cfg.get("max_side")

    stats = defaultdict(Counter)
    items = []  # (record, [(class_id, box)], destino da imagem)
    for rec in dedupe_across_splits(ADAPTERS[name](cfg), stats):
        s = stats[rec.split]
        mapped = tax.apply(rec)
        if mapped is None:
            s["dropped_images"] += 1
            continue
        s["background_objects"] += len(rec.objects) - len(mapped)
        boxes = []
        for cid, obj in mapped:
            box = clip_box(obj, rec.width, rec.height)
            if box is None:
                s["tiny_boxes_dropped"] += 1
            else:
                boxes.append((cid, box))
                s[f"n_{tax.names[cid]}"] += 1
        s["images"] += 1
        s["empty_images"] += not boxes
        ext = ".jpg" if max_side else rec.image.suffix
        items.append((rec, boxes, out / "images" / rec.split / f"{name}__{rec.stem}{ext}"))

    for split in {r.split for r, _, _ in items}:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    if max_side:
        jobs = [(r.image, dst, (r.width, r.height), max_side) for r, _, dst in items]
        with ProcessPoolExecutor() as pool:
            list(pool.map(_reencode_job, jobs, chunksize=8))
    else:
        for r, _, dst in items:
            dst.symlink_to(r.image.resolve())

    # O YOLO normaliza pelo tamanho da imagem, então reduzir a imagem não muda o rótulo.
    for r, boxes, dst in items:
        lines = [f"{cid} " + " ".join(f"{v:.6f}" for v in xyxy_to_yolo(*box, r.width, r.height)) for cid, box in boxes]
        (out / "labels" / r.split / f"{dst.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    splits = sorted(stats, key=["train", "val", "test"].index)
    data = {"path": str(out.resolve()), **{s: f"images/{s}" for s in splits}, "names": dict(enumerate(tax.names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (out / "stats.json").write_text(json.dumps({s: dict(stats[s]) for s in splits}, indent=2))
    return {s: dict(stats[s]) for s in splits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(ADAPTERS))
    ap.add_argument("--mode", choices=["multiclass", "binary"], help="sobrepõe o mode do taxonomy.yaml")
    ap.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    ap.add_argument("--sources-config", default="configs/sources.yaml")
    ap.add_argument("--out", default="data/built")
    args = ap.parse_args()

    tax = Taxonomy.load(args.taxonomy, args.mode)
    cfgs = yaml.safe_load(Path(args.sources_config).read_text())
    out_root = Path(args.out) / tax.mode
    for name in args.sources:
        stats = build_source(name, cfgs[name], tax, out_root)
        print(f"\n== {name} -> {out_root / name}")
        for split, s in stats.items():
            print(f"  {split:5s} {s}")


if __name__ == "__main__":
    main()
