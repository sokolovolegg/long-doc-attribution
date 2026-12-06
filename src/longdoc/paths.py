from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def res(name):
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p