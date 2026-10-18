"""Where data and results live. Set CGM_DATA_DIR or CGM_RESULTS_DIR to use other folders."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CGM_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("CGM_RESULTS_DIR", REPO_ROOT / "results"))

CITY_TABLES = DATA_DIR / "CITY" / "Data Tables"
PROCESSED_DIR = DATA_DIR / "processed" / "city"


def results_dir(experiment, smoke=False):
    """Output folder of an experiment; smoke tests write to a separate folder."""
    path = RESULTS_DIR / (f"{experiment}_smoke" if smoke else experiment)
    path.mkdir(parents=True, exist_ok=True)
    return path
