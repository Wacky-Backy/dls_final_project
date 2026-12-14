from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
ART = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
EVAL = ROOT / "evaluation"
LOGS = ROOT / "logs"
CONFIGS = ROOT / "configs"


def corpus_db():
    preferred = DATA / "corpus" / "books.sqlite"
    if preferred.exists():
        return preferred
    return DATA / "catalog.sqlite"


def ensure_dirs():
    for path in (
        DATA,
        RAW,
        ART,
        ART / "indexes",
        ART / "smoke",
        RESULTS,
        FIGURES,
        EVAL,
        EVAL / "queries",
        EVAL / "annotations",
        LOGS,
        CONFIGS,
    ):
        path.mkdir(parents=True, exist_ok=True)
