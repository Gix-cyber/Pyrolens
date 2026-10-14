"""Auditoria de um dataset construído por build_dataset.

Para cada fonte:
  - instâncias por classe x split e lacunas de cobertura (classe alvo sem nenhum exemplo)
  - objetos por imagem e tamanho das caixas (escala COCO, com o lado maior em 640 px)
  - overlays aleatórios para conferência visual (a única checagem que pega caixa no lugar errado)
  - quase-duplicatas entre splits por dHash de 256 bits (vazamento train -> test)

Saída: outputs/audit/<mode>/<fonte>/{audit.json, overlays/*.jpg}
Uso:   python -m src.audit [--sources zerowaste warp taco] [--mode multiclass]
"""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

# dHash 16x16 = 256 bits. Calibrado em pares conhecidos: a mesma imagem recodificada difere
# em <= 1 bit; cenas diferentes sobre a mesma esteira, em >= 31 bits. Com 64 bits essas
# cenas diferentes caíam em 3-6 bits e viravam falso positivo (o fundo domina o hash).
HASH_SIDE = 16
NEAR_DUP_BITS = 12
COLORS = [(0, 165, 255), (255, 0, 0), (0, 200, 0), (180, 0, 180), (0, 220, 220)]


def dhash(path):
    with Image.open(path) as im:
        size = im.size  # antes do draft, que reduz o tamanho reportado
        im.draft("L", (64, 64))  # decodificação reduzida para JPEG; PNG ignora
        px = np.asarray(im.convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.BILINEAR), dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64), size


def read_labels(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [(int(r[0]), *map(float, r[1:])) for r in rows]


def near_duplicates(hashes_a, hashes_b, same=False):
    a, b = np.stack(hashes_a), np.stack(hashes_b)  # (n, 4) palavras de 64 bits
    dist = sum(np.bitwise_count(a[:, None, k] ^ b[None, :, k]).astype(np.int32) for k in range(a.shape[1]))
    if same:
        dist[np.triu_indices(len(a), 0)] = 99  # dentro do mesmo split, cada par uma vez
    return np.argwhere(dist <= NEAR_DUP_BITS), dist


def draw_overlay(img_path, labels, names, dst, max_w=1280):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    for cid, cx, cy, bw, bh in labels:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        color = COLORS[cid % len(COLORS)]
        thick = max(2, w // 600)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        cv2.putText(img, names[cid], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, w / 1600, color, thick)
    if w > max_w:
        img = cv2.resize(img, (max_w, round(h * max_w / w)))
    cv2.imwrite(str(dst), img)


def audit_source(src_dir, out_dir, n_overlays):
    data = yaml.safe_load((src_dir / "data.yaml").read_text())
    names = data["names"]
    splits = [s for s in ("train", "val", "test") if s in data]
    report = {"classes": names, "splits": {}}
    imgs_by_split = {s: sorted((src_dir / data[s]).iterdir()) for s in splits}

    all_imgs = [p for s in splits for p in imgs_by_split[s]]
    with ProcessPoolExecutor() as pool:
        hashed = dict(zip(all_imgs, pool.map(dhash, all_imgs, chunksize=16)))

    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for s in splits:
        per_class, sizes, per_img = Counter(), Counter(), []
        for p in imgs_by_split[s]:
            labels = read_labels(src_dir / "labels" / s / f"{p.stem}.txt")
            per_img.append(len(labels))
            w, h = hashed[p][1]
            k = 640 / max(w, h)
            for cid, _, _, bw, bh in labels:
                per_class[names[cid]] += 1
                area = bw * w * k * bh * h * k
                sizes["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
        for p in rng.sample(imgs_by_split[s], min(n_overlays, len(imgs_by_split[s]))):
            draw_overlay(p, read_labels(src_dir / "labels" / s / f"{p.stem}.txt"), names,
                         out_dir / "overlays" / f"{s}__{p.stem}.jpg")
        report["splits"][s] = {
            "images": len(per_img),
            "objects": sum(per_img),
            "objects_per_image": {"mean": round(float(np.mean(per_img)), 2), "max": int(max(per_img)),
                                  "empty": per_img.count(0)},
            "per_class": {n: per_class[n] for n in names.values()},
            "box_size_640": dict(sizes),
        }

    train = report["splits"].get("train", {}).get("per_class", {})
    report["coverage_gaps"] = [n for n, c in train.items() if c == 0]

    dups = {}
    for s in splits:  # dentro do split: só informativo (frames consecutivos de vídeo)
        pairs, _ = near_duplicates([hashed[p][0] for p in imgs_by_split[s]], [hashed[p][0] for p in imgs_by_split[s]], same=True)
        dups[f"{s}~{s}"] = {"pairs": len(pairs)}
    for a, b in combinations(splits, 2):  # entre splits: vazamento
        ia, ib = imgs_by_split[a], imgs_by_split[b]
        pairs, dist = near_duplicates([hashed[p][0] for p in ia], [hashed[p][0] for p in ib])
        dups[f"{a}~{b}"] = {
            "pairs": len(pairs),
            f"{b}_images_affected": len({j for _, j in pairs}),
            "exact": int((dist == 0).sum()),
            "examples": [[ia[i].name, ib[j].name, int(dist[i, j])] for i, j in pairs[:5]],
        }
    report["near_duplicates"] = dups
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--mode", default="multiclass")
    ap.add_argument("--built", default="data/built")
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--overlays", type=int, default=8, help="overlays por split")
    args = ap.parse_args()

    root = Path(args.built) / args.mode
    sources = args.sources or sorted(p.name for p in root.iterdir() if (p / "data.yaml").exists())
    for name in sources:
        r = audit_source(root / name, Path(args.out) / args.mode / name, args.overlays)
        print(f"\n== {name}")
        for s, v in r["splits"].items():
            print(f"  {s:5s} imgs={v['images']:5d} objs={v['objects']:6d} "
                  f"obj/img={v['objects_per_image']['mean']:5.2f} empty={v['objects_per_image']['empty']:4d} "
                  f"classes={v['per_class']} sizes={v['box_size_640']}")
        if r["coverage_gaps"]:
            print(f"  LACUNA DE COBERTURA (sem exemplo no train): {r['coverage_gaps']}")
        for k, v in r["near_duplicates"].items():
            print(f"  dup {k:11s} {v}")


if __name__ == "__main__":
    main()
