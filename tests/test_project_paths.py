from project_paths import (
    DATA_DIR,
    FIGURE_OUTPUT_DIR,
    OUTPUT_DATA_DIR,
    OUTPUT_DIR,
    REFERENCE_FIGURES_DIR,
    RESULTS_FILE,
    ROOT,
    ensure_output_dirs,
)


def test_paths_are_rooted_in_repository():
    assert DATA_DIR == ROOT / "data"
    assert REFERENCE_FIGURES_DIR == ROOT / "figures"
    assert OUTPUT_DIR == ROOT / "outputs"
    assert RESULTS_FILE == OUTPUT_DIR / "results.json"


def test_ensure_output_dirs_creates_generated_tree():
    ensure_output_dirs()

    assert OUTPUT_DIR.is_dir()
    assert OUTPUT_DATA_DIR.is_dir()
    assert FIGURE_OUTPUT_DIR.is_dir()
