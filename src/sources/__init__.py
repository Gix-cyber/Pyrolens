"""Um adaptador por fonte. Cada um expõe load(cfg) -> iterável de Record."""

from src.sources import sortwaste, taco, warp, zerowaste

ADAPTERS = {
    "zerowaste": zerowaste.load,
    "sortwaste": sortwaste.load,
    "warp": warp.load,
    "taco": taco.load,
}
