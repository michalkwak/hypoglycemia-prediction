"""Where data and results live. Set CGM_DATA_DIR or CGM_RESULTS_DIR to use other folders."""
import os
from pathlib import Path

from . import settings

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CGM_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("CGM_RESULTS_DIR", REPO_ROOT / "results"))

CITY_TABLES = DATA_DIR / "CITY" / "Data Tables"
PROCESSED_DIR = DATA_DIR / "processed" / "city"
REPLACE_BG_TABLES = DATA_DIR / "REPLACE-BG" / "Data Tables"
REPLACE_BG_PROCESSED_DIR = DATA_DIR / "processed" / "replace_bg"


def results_dir(experiment, smoke=False):
    """Output folder of an experiment for the run's seed, `<experiment>_seed<N>` (with `_smoke` for smoke tests).

    The folder records its seed in run_settings.csv and refuses to be used with another seed, so results of
    different splits can never be mixed.
    """
    path = RESULTS_DIR / f"{experiment}_seed{settings.SEED}{'_smoke' if smoke else ''}"
    path.mkdir(parents=True, exist_ok=True)
    record = path / "run_settings.csv"
    if record.exists():
        saved = int(record.read_text().split("seed,")[1].split()[0])
        if saved != settings.SEED:
            raise SystemExit(f"{path} holds results of seed {saved}, not {settings.SEED}.")
    else:
        record.write_text(f"setting,value\nseed,{settings.SEED}\n")
    return path
