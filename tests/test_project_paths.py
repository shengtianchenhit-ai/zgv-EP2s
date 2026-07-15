import project_paths

from project_paths import (
    DATA_DIR,
    FIGURE_OUTPUT_DIR,
    OUTPUT_DATA_DIR,
    OUTPUT_DIR,
    REFERENCE_FIGURES_DIR,
    RESULTS_FILE,
    ROOT,
)


def test_paths_are_rooted_in_repository():
    assert DATA_DIR == ROOT / "data"
    assert REFERENCE_FIGURES_DIR == ROOT / "figures"
    assert OUTPUT_DIR == ROOT / "outputs"
    assert OUTPUT_DATA_DIR == OUTPUT_DIR / "data"
    assert FIGURE_OUTPUT_DIR == OUTPUT_DIR / "figures"
    assert RESULTS_FILE == OUTPUT_DIR / "results.json"


def test_ensure_output_dirs_creates_generated_tree(tmp_path, monkeypatch):
    output_dir = tmp_path / "outputs"
    output_data_dir = output_dir / "data"
    figure_output_dir = output_dir / "figures"

    monkeypatch.setattr(project_paths, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(project_paths, "OUTPUT_DATA_DIR", output_data_dir)
    monkeypatch.setattr(project_paths, "FIGURE_OUTPUT_DIR", figure_output_dir)

    assert not output_dir.exists()
    assert not output_data_dir.exists()
    assert not figure_output_dir.exists()

    project_paths.ensure_output_dirs()

    assert output_dir.is_dir()
    assert output_data_dir.is_dir()
    assert figure_output_dir.is_dir()
