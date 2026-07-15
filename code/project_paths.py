from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REFERENCE_FIGURES_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DATA_DIR = OUTPUT_DIR / "data"
FIGURE_OUTPUT_DIR = OUTPUT_DIR / "figures"
RESULTS_FILE = OUTPUT_DIR / "results.json"


def ensure_output_dirs():
    for directory in OUTPUT_DIR, OUTPUT_DATA_DIR, FIGURE_OUTPUT_DIR:
        directory.mkdir(parents=True, exist_ok=True)
