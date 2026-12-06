import sys
from longdoc.paths import DATA

FORCE = "--force" in sys.argv


def out(name):
    # path in data/processed; None if it already exists (rerun with --force to rebuild)
    p = DATA / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not FORCE:
        print("exists, skipping:", p)
        return None
    return p
