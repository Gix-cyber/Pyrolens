"""Treino de detecção combinando fontes de data/built + avaliação no test de cada fonte.

O train é a união das fontes em --train; o val é a união das fontes em --val (por padrão
só as core, para que runs com fontes extras sejam comparáveis). Depois do treino, o
best.pt é avaliado no test de cada fonte em --test, em multiclasse e em single_cls
(contaminante vs. fundo, que é o que importa para o orgânico por complemento).

Saída: outputs/runs/<nome>/ (do ultralytics) + test_metrics.json

Treino em partes (--chunk N): o processo sai com código 3 depois de N épocas, logo após
salvar o last.pt; rodar de novo com --resume continua dali. Criar outputs/STOP faz o
mesmo ao fim da época atual. Workers poucos e cache em RAM reduzem a abertura de
arquivos, que é o que dispara o travamento do kernel nesta máquina.

Uso: python -m src.train --nome core --train zerowaste sortwaste
     python -m src.train --nome all --train zerowaste sortwaste warp taco
     python -m src.train --nome smoke --train zerowaste --epochs 1 --fraction 0.05
"""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
CORE = ["zerowaste", "sortwaste"]
ALL = ["zerowaste", "sortwaste", "warp", "taco"]
PAUSED = 3  # código de saída: parou entre partes, falta treino
STOP_FILE = ROOT / "outputs" / "STOP"


def pause_after(chunk):
    """Callback on_model_save: sai depois de `chunk` épocas nesta sessão ou se STOP_FILE existir.

    Sai com os._exit logo após o last.pt ser salvo: deixar o ultralytics terminar a run
    tiraria o otimizador do checkpoint e ela não poderia mais ser retomada.
    """
    first = {}

    def callback(trainer):
        first.setdefault("epoch", trainer.epoch)
        done = trainer.epoch - first["epoch"] + 1
        if trainer.stop or trainer.epoch + 1 >= trainer.epochs:
            return  # última época: deixa terminar e avaliar
        if (chunk and done >= chunk) or STOP_FILE.exists():
            print(f"\npausa depois da época {trainer.epoch + 1}/{trainer.epochs}; continuar com --resume", flush=True)
            os._exit(PAUSED)

    return callback


def combined_data_yaml(name, built, train, val):
    cfgs = {s: yaml.safe_load((built / s / "data.yaml").read_text()) for s in {*train, *val}}
    names = {tuple(c["names"].values()) for c in cfgs.values()}
    if len(names) != 1:
        raise SystemExit(f"fontes com classes diferentes: {names}")
    data = {
        "train": [str(built / s / "images" / "train") for s in train],
        "val": [str(built / s / "images" / "val") for s in val],
        "names": next(iter(cfgs.values()))["names"],
    }
    path = ROOT / "outputs" / "data" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def metrics(res, single_cls):
    box = res.box
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        # em single_cls o ultralytics ainda rotula a classe 0 com o nome original
        per_class["contaminant" if single_cls else res.names[int(c)]] = {"P": p, "R": r, "mAP50": ap50, "mAP50-95": ap}
    return {"P": box.mp, "R": box.mr, "mAP50": box.map50, "mAP50-95": box.map, "per_class": per_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nome", required=True)
    ap.add_argument("--train", nargs="+", default=CORE)
    ap.add_argument("--val", nargs="+", default=CORE)
    ap.add_argument("--test", nargs="+", default=ALL)
    ap.add_argument("--mode", default="multiclass")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=960)  # itens pequenos na esteira; 640 derruba o recall
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true", help="continua do last.pt da run, se existir")
    ap.add_argument("--chunk", type=int, default=0, help="épocas por sessão (0 = até o fim)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="ram", help="ram, disk ou none")
    args = ap.parse_args()
    cache = False if args.cache == "none" else args.cache
    load = {"workers": args.workers, "cache": cache}

    built = ROOT / "data" / "built" / args.mode
    data = combined_data_yaml(args.nome, built, args.train, args.val)
    project = ROOT / "outputs" / "runs"
    run = project / args.nome
    print(f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "AVISO: sem CUDA")

    last = run / "weights" / "last.pt"
    if args.resume and last.exists():
        # run terminada: o ultralytics tira o otimizador do last.pt, e o resume nesse caso
        # começa um treino NOVO com os padrões (coco8). Aí só falta a avaliação.
        if torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is not None:
            model = YOLO(last)
            model.add_callback("on_model_save", pause_after(args.chunk))
            model.train(resume=True, **load)
        else:
            print(f"{last} já terminou, indo direto para a avaliação")
    else:
        model = YOLO(args.model)
        model.add_callback("on_model_save", pause_after(args.chunk))
        model.train(
            data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
            patience=args.patience, fraction=args.fraction, device=0 if torch.cuda.is_available() else "cpu",
            project=str(project), name=args.nome, exist_ok=True, seed=42, plots=True, **load,
        )

    best = YOLO(run / "weights" / "best.pt")
    out = {"args": vars(args), "test": {}}
    for src in args.test:
        out["test"][src] = {}
        for label, single in (("multiclass", False), ("single_cls", True)):
            res = best.val(
                data=str(built / src / "data.yaml"), split="test", imgsz=args.imgsz, batch=args.batch,
                single_cls=single, workers=args.workers, project=str(run / "test"), name=f"{src}_{label}", exist_ok=True, plots=True,
            )
            out["test"][src][label] = metrics(res, single)
    (run / "test_metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\n-> {run / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
