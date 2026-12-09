import sys

from ilc.sweeps import recipe
from ilc.sweeps import tokepoch as te

DROPOUTS = (0.05, 0.1)
REFERENCE = "sp4096"


def dataset(tok, ep):
    return tok if ep == 1 or tok == REFERENCE else f"{tok}-rep32"


def extra(ds, ep):
    return dict(segmentation_epochs=32) if ds.endswith("-rep32") else {}


recipe.bind(sys.modules[__name__], recipe.Recipe(
    "tokdropout", [f"sp4096-drop{p:g}" for p in DROPOUTS] + [REFERENCE], dataset=dataset, extra=extra,
    seed_only=(REFERENCE,), cell_filter=lambda tok, ep, d: tok != REFERENCE or ep == 1))

if __name__ == "__main__":
    te.cli(sys.modules[__name__])
