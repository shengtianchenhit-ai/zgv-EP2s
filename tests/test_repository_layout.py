import subprocess
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]

ACTIVE_CODE_FILES = {
    "aniso_core.py",
    "gen_figures_r2.py",
    "lamb_core.py",
    "project_paths.py",
    "run01_locate_zgv.py",
    "run02_monodromy.py",
    "run03_krein_flux.py",
    "run04_decay.py",
    "run05_safe_check.py",
    "run06_jordan.py",
    "run07_silicon.py",
    "run08_verify.py",
    "run09_silicon_cert.py",
    "run10_convergence.py",
    "run11_galerkin.py",
}

LEGACY_CODE_FILES = {"figs_paper1_new.py"}

DATA_FILES = {
    "Figure1a_sqrt_collision.csv",
    "Figure1b_monodromy_loop.csv",
    "Figure2_krein_signature_branch.csv",
    "Figure3a_ZGV_mode_shape.csv",
    "Figure3b_linearly_growing_mode.csv",
    "Figure4_silicon_two_axes.csv",
    "Figure5_spectral_convergence.csv",
    "Figure6_EP_trajectory_vs_cLcT.csv",
    "Figure7a_puiseux_two_branches.csv",
    "Figure7b_puiseux_split_sqrt.csv",
    "Figure8a_krein_phase_diagram.csv",
    "Figure8b_real_branch_separation.csv",
    "galerkin.json",
}

FIGURE_FILES = {f"Figure{number}.pdf" for number in range(1, 7)}

REQUIREMENTS = [
    "numpy>=1.24,<3",
    "scipy>=1.10,<2",
    "matplotlib>=3.7,<4",
    "mpmath>=1.2,<2",
    "pandas>=2.0,<3",
    "pytest>=7,<9",
]

GITIGNORE_LINES = [
    ".venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".coverage",
    "htmlcov/",
    "outputs/",
    ".DS_Store",
    ".idea/",
    ".vscode/",
]

MIT_LICENSE = """MIT License

Copyright (c) 2026 shengtianchenhit-ai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def tracked_paths():
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [PurePosixPath(path) for path in result.stdout.splitlines()]


def test_approved_release_scope():
    assert {path.name for path in (ROOT / "code").glob("*.py")} == ACTIVE_CODE_FILES
    assert {
        path.name for path in (ROOT / "code" / "legacy").glob("*.py")
    } == LEGACY_CODE_FILES
    assert {path.name for path in (ROOT / "data").iterdir()} == DATA_FILES
    assert {path.name for path in (ROOT / "figures").iterdir()} == FIGURE_FILES


def test_tracked_release_excludes_private_sources():
    paths = tracked_paths()
    assert not any(
        "manuscript" in {part.casefold() for part in path.parts[:-1]}
        for path in paths
    )
    assert not any(path.name.casefold().endswith(".html") for path in paths)


def test_release_metadata_is_exact():
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.strip()
    ]
    assert requirements == REQUIREMENTS
    assert (ROOT / ".gitignore").read_text().splitlines() == GITIGNORE_LINES
    license_text = (ROOT / "LICENSE").read_bytes().decode("utf-8")
    assert license_text.removesuffix("\n") == MIT_LICENSE
