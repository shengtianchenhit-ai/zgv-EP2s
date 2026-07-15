from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_approved_release_scope():
    assert (ROOT / "code" / "lamb_core.py").is_file()
    assert (ROOT / "code" / "aniso_core.py").is_file()
    assert len(list((ROOT / "data").glob("*.csv"))) == 12
    assert (ROOT / "data" / "galerkin.json").is_file()
    assert {path.name for path in (ROOT / "figures").glob("*.pdf")} == {
        f"Figure{number}.pdf" for number in range(1, 7)
    }
    assert not (ROOT / "manuscript").exists()
    assert not list(ROOT.glob("*.html"))


def test_legacy_figure_script_is_isolated():
    assert (ROOT / "code" / "legacy" / "figs_paper1_new.py").is_file()
    assert not (ROOT / "code" / "figs_paper1_new.py").exists()


def test_release_metadata_exists():
    assert "MIT License" in (ROOT / "LICENSE").read_text()
    assert (ROOT / "requirements.txt").is_file()
