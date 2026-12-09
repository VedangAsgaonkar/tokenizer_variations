import sys

from ilc.sweeps import recipe
from ilc.sweeps import tokepoch as te

CAPS = (3, 4, 6, 8, 16)
recipe.bind(sys.modules[__name__], recipe.Recipe("tokmaxlen", [f"bpe4096-L{c}" for c in CAPS]))

if __name__ == "__main__":
    te.cli(sys.modules[__name__])
