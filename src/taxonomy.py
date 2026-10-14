"""Mapeia as classes de cada fonte para a taxonomia unificada (configs/taxonomy.yaml)."""

from pathlib import Path

import yaml

BACKGROUND = "background"
DROP_IMAGE = "drop_image"


class UnmappedClassError(KeyError):
    pass


class Taxonomy:
    def __init__(self, cfg, mode=None):
        self.mode = mode or cfg["mode"]
        if self.mode not in ("multiclass", "binary"):
            raise ValueError(f"mode inválido: {self.mode}")
        self.classes = list(cfg["classes"])
        self.maps = {src: s["map"] for src, s in cfg["sources"].items()}
        valid = set(self.classes) | {BACKGROUND, DROP_IMAGE}
        for src, m in self.maps.items():
            bad = {k: v for k, v in m.items() if v not in valid}
            if bad:
                raise ValueError(f"{src}: destino inválido em {bad}")
        self.names = [cfg["binary_name"]] if self.mode == "binary" else self.classes

    @classmethod
    def load(cls, path="configs/taxonomy.yaml", mode=None):
        return cls(yaml.safe_load(Path(path).read_text()), mode)

    def target(self, source, source_class):
        """Classe alvo, BACKGROUND ou DROP_IMAGE. Classe não declarada é erro, nunca fundo."""
        try:
            return self.maps[source][source_class]
        except KeyError:
            raise UnmappedClassError(
                f"classe '{source_class}' da fonte '{source}' não está em taxonomy.yaml"
            ) from None

    def class_id(self, target):
        return 0 if self.mode == "binary" else self.classes.index(target)

    def apply(self, record):
        """Lista de (class_id, obj) da imagem, ou None se a imagem deve sair do dataset."""
        out = []
        for obj in record.objects:
            t = self.target(record.source, obj.cls)
            if t == DROP_IMAGE:
                return None
            if t != BACKGROUND:
                out.append((self.class_id(t), obj))
        return out
