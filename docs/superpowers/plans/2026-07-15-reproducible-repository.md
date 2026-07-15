# Reproducible Repository Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish a conservative, reproducible code-and-data release of the ZGV-as-EP2 research project to `shengtianchenhit-ai/zgv-EP2s`.

**Architecture:** Preserve the existing numerical modules and numbered scripts under `code/`, while centralizing repository paths in one small helper. Track source data and six reference PDFs, send all regenerated artifacts to an ignored `outputs/` tree, and expose testing and reproduction through a Makefile.

**Tech Stack:** Python 3.9+, NumPy, SciPy, Matplotlib, mpmath, pandas, pytest, GNU Make, Git/GitHub.

---

## File Map

- `README.md`: English project overview, installation, execution, outputs, and citation guidance.
- `LICENSE`: MIT License for the public release.
- `requirements.txt`: bounded Python dependency ranges.
- `.gitignore`: excludes environments, caches, generated output, and editor/OS files.
- `Makefile`: stable `test`, `reproduce`, and `figures` commands.
- `code/project_paths.py`: repository-root, tracked-input, and generated-output paths.
- `code/lamb_core.py`, `code/aniso_core.py`: unchanged numerical core imported from the archive.
- `code/run01_locate_zgv.py` through `code/run11_galerkin.py`: preserved algorithms with repository-local I/O.
- `code/gen_figures_r2.py`: supported final-figure generator using tracked data and generated output paths.
- `code/legacy/figs_paper1_new.py`: retained unsupported historical figure generator.
- `data/*`: tracked CSV/JSON reference data from the archive.
- `figures/Figure1.pdf` through `figures/Figure6.pdf`: tracked reference figures.
- `tests/conftest.py`: adds `code/` to the test import path.
- `tests/test_repository_layout.py`: release-scope and metadata checks.
- `tests/test_project_paths.py`: output-directory behavior checks.
- `tests/test_numerics.py`: fast scientific invariants and known ZGV reference check.
- `tests/test_script_paths.py`: rejects machine-specific and obsolete supported-script paths.

### Task 1: Import the approved publication scope

**Files:**
- Replace: `README.md`
- Create: `LICENSE`
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `code/*.py`
- Create: `code/legacy/figs_paper1_new.py`
- Create: `data/*`
- Create: `figures/Figure1.pdf` through `figures/Figure6.pdf`
- Test: `tests/test_repository_layout.py`

- [ ] **Step 1: Write the repository-scope test and environment metadata**

Create `tests/test_repository_layout.py`:

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_approved_release_scope():
    assert (ROOT / "code" / "lamb_core.py").is_file()
    assert (ROOT / "code" / "aniso_core.py").is_file()
    assert len(list((ROOT / "data").glob("*.csv"))) == 12
    assert (ROOT / "data" / "galerkin.json").is_file()
    assert sorted(p.name for p in (ROOT / "figures").glob("*.pdf")) == [
        f"Figure{i}.pdf" for i in range(1, 7)
    ]
    assert not (ROOT / "manuscript").exists()
    assert not list(ROOT.glob("*.html"))


def test_legacy_figure_script_is_isolated():
    assert (ROOT / "code" / "legacy" / "figs_paper1_new.py").is_file()
    assert not (ROOT / "code" / "figs_paper1_new.py").exists()


def test_release_metadata_exists():
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (ROOT / "requirements.txt").is_file()
```

Create `requirements.txt`:

```text
numpy>=1.24,<3
scipy>=1.10,<2
matplotlib>=3.7,<4
mpmath>=1.2,<2
pandas>=2.0,<3
pytest>=7,<9
```

Create `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.coverage
htmlcov/
outputs/
.DS_Store
.idea/
.vscode/
```

- [ ] **Step 2: Install the declared environment**

Run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Expected: all declared packages install successfully under Python 3.9 or newer.

- [ ] **Step 3: Run the scope test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_repository_layout.py -q`

Expected: FAIL because the archive content and MIT license have not been imported.

- [ ] **Step 4: Import only approved archive content**

Copy the 14 active Python files (`lamb_core.py`, `aniso_core.py`, `run01`-`run11`, and `gen_figures_r2.py`) into `code/`; move `figs_paper1_new.py` to `code/legacy/`; copy `data/` and the six PDFs from `figures/`. Do not copy `manuscript/` or `paper1_讲义.html`.

Create `LICENSE` with the standard MIT text and:

```text
Copyright (c) 2026 shengtianchenhit-ai
```

- [ ] **Step 5: Run the scope test**

Run: `.venv/bin/python -m pytest tests/test_repository_layout.py -q`

Expected: PASS, 3 tests.

- [ ] **Step 6: Commit the imported release scope**

```bash
git add LICENSE .gitignore requirements.txt code data figures tests/test_repository_layout.py
git commit -m "chore: import research code and reference data"
```

### Task 2: Centralize portable project paths

**Files:**
- Create: `code/project_paths.py`
- Create: `tests/conftest.py`
- Create: `tests/test_project_paths.py`

- [ ] **Step 1: Write the failing path-helper test**

Create `tests/conftest.py`:

```python
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE_DIR))
```

Create `tests/test_project_paths.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_project_paths.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'project_paths'`.

- [ ] **Step 3: Implement the path helper**

Create `code/project_paths.py`:

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REFERENCE_FIGURES_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DATA_DIR = OUTPUT_DIR / "data"
FIGURE_OUTPUT_DIR = OUTPUT_DIR / "figures"
RESULTS_FILE = OUTPUT_DIR / "results.json"


def ensure_output_dirs():
    for path in (OUTPUT_DIR, OUTPUT_DATA_DIR, FIGURE_OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 4: Run the path tests**

Run: `.venv/bin/python -m pytest tests/test_project_paths.py -q`

Expected: PASS, 2 tests.

- [ ] **Step 5: Commit the path helper**

```bash
git add code/project_paths.py tests/conftest.py tests/test_project_paths.py
git commit -m "refactor: centralize repository paths"
```

### Task 3: Normalize numbered-script I/O without changing algorithms

**Files:**
- Modify: `code/run01_locate_zgv.py`
- Modify: `code/run02_monodromy.py`
- Modify: `code/run03_krein_flux.py`
- Modify: `code/run04_decay.py`
- Modify: `code/run05_safe_check.py`
- Modify: `code/run06_jordan.py`
- Modify: `code/run07_silicon.py`
- Modify: `code/run08_verify.py`
- Modify: `code/run09_silicon_cert.py`
- Modify: `code/run10_convergence.py`
- Modify: `code/run11_galerkin.py`
- Test: `tests/test_script_paths.py`

- [ ] **Step 1: Write the failing supported-script path test**

Create `tests/test_script_paths.py`:

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = sorted((ROOT / "code").glob("run*.py")) + [
    ROOT / "code" / "gen_figures_r2.py"
]
FORBIDDEN = ('"out/', "'out/", '"figdata/', "'figdata/", "/mnt/user-data")


def test_supported_scripts_have_no_obsolete_paths():
    offenders = {
        path.name: [token for token in FORBIDDEN if token in path.read_text(encoding="utf-8")]
        for path in SUPPORTED
    }
    assert not {name: tokens for name, tokens in offenders.items() if tokens}


def test_supported_scripts_are_syntactically_valid():
    for path in SUPPORTED:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
```

- [ ] **Step 2: Run the path test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_script_paths.py -q`

Expected: FAIL and report the existing `out/`, `figdata/`, and `/mnt/user-data` references.

- [ ] **Step 3: Update numbered scripts to use the helper**

In each `run*.py`, import only the needed names from:

```python
from project_paths import DATA_DIR, OUTPUT_DATA_DIR, OUTPUT_DIR, RESULTS_FILE, ensure_output_dirs
```

Call `ensure_output_dirs()` before the first file write. Apply this exact mapping:

```text
out/fig*.png                 -> OUTPUT_DIR / "fig*.png"
out/results_02.json          -> OUTPUT_DIR / "results_02.json"
...
out/results_08.json          -> OUTPUT_DIR / "results_08.json"
out/silicon_cert.json        -> OUTPUT_DIR / "silicon_cert.json"
out/convergence_r2.json      -> OUTPUT_DIR / "convergence_r2.json"
out/galerkin_r3.json         -> OUTPUT_DIR / "galerkin_r3.json"
figdata/Figure5_*.csv        -> OUTPUT_DATA_DIR / "Figure5_spectral_convergence.csv"
```

In `run01_locate_zgv.py`, write the full result dictionary to both the canonical dependency file and the run-specific audit file:

```python
ensure_output_dirs()
for path in (RESULTS_FILE, OUTPUT_DIR / "results_01.json"):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
```

In `run08_verify.py` and `run09_silicon_cert.py`, replace `json.load(open("out/results.json"))` with:

```python
with RESULTS_FILE.open(encoding="utf-8") as handle:
    res = json.load(handle)
```

Use `Path.open(...)` context managers for every changed JSON/CSV write while leaving all numerical expressions unchanged.

- [ ] **Step 4: Run the script-path tests**

Run: `.venv/bin/python -m pytest tests/test_script_paths.py -q`

Expected: PASS, 2 tests.

- [ ] **Step 5: Run the canonical producer and consumer**

Run:

```bash
rm -rf outputs
.venv/bin/python code/run01_locate_zgv.py
.venv/bin/python code/run08_verify.py
```

Expected: `outputs/results.json` exists; `run08` prints `[PASS_verify] True`; both commands exit 0.

- [ ] **Step 6: Commit numbered-script portability**

```bash
git add code/run*.py tests/test_script_paths.py
git commit -m "fix: make numerical scripts portable"
```

### Task 4: Make final-figure generation repository-local

**Files:**
- Modify: `code/gen_figures_r2.py`
- Modify: `code/legacy/figs_paper1_new.py`
- Test: `tests/test_script_paths.py`

- [ ] **Step 1: Add figure-generator assertions**

Extend `tests/test_script_paths.py`:

```python
def test_supported_figure_generator_uses_project_paths():
    source = (ROOT / "code" / "gen_figures_r2.py").read_text(encoding="utf-8")
    assert "DATA_DIR" in source
    assert "FIGURE_OUTPUT_DIR" in source
    assert "RESULTS_FILE" in source
```

- [ ] **Step 2: Run the assertion to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_script_paths.py -q`

Expected: FAIL because the generator still uses relative and machine-specific paths.

- [ ] **Step 3: Update the supported figure generator**

Add:

```python
from project_paths import (
    DATA_DIR,
    FIGURE_OUTPUT_DIR,
    OUTPUT_DATA_DIR,
    RESULTS_FILE,
    ensure_output_dirs,
)

ensure_output_dirs()
```

Use:

```python
def rd(filename):
    return pd.read_csv(DATA_DIR / filename, comment="#")
```

Read the canonical results with a context manager. Write the generated Figure 7b CSV to `OUTPUT_DATA_DIR`. Save each PDF and PNG into `FIGURE_OUTPUT_DIR`, for example:

```python
fig.savefig(FIGURE_OUTPUT_DIR / "Figure1.pdf")
fig.savefig(FIGURE_OUTPUT_DIR / "Figure1_600dpi.png", dpi=600)
```

Apply the same pattern for Figures 2 through 5. Do not alter plotting data, labels, or numerical computations.

- [ ] **Step 4: Mark the historical generator unsupported**

Add this module-level notice to `code/legacy/figs_paper1_new.py` without repairing or importing it in tests:

```python
"""Historical figure workflow retained for provenance.

This script depends on the unavailable ``pubstyle`` helper and is not part of
the supported reproduction workflow. Use ``code/gen_figures_r2.py`` instead.
"""
```

- [ ] **Step 5: Run the tests and generator**

Run:

```bash
.venv/bin/python -m pytest tests/test_script_paths.py -q
.venv/bin/python code/gen_figures_r2.py
```

Expected: tests pass; `outputs/figures/Figure1.pdf` through `Figure5.pdf` and matching PNG files are generated; no tracked file changes.

- [ ] **Step 6: Commit figure portability**

```bash
git add code/gen_figures_r2.py code/legacy/figs_paper1_new.py tests/test_script_paths.py
git commit -m "fix: make figure generation reproducible"
```

### Task 5: Add fast scientific regression tests

**Files:**
- Create: `tests/test_numerics.py`

- [ ] **Step 1: Write core numerical tests**

Create `tests/test_numerics.py`:

```python
import numpy as np

from aniso_core import assemble_sagittal
from lamb_core import AL, D_S, locate_zgv


def test_dispersion_is_even_in_wavenumber():
    omega = 2.9
    xi = 0.8 + 0.03j
    assert np.allclose(D_S(omega, xi), D_S(omega, -xi), rtol=1e-12, atol=1e-12)


def test_located_aluminum_zgv_matches_reference():
    result = locate_zgv(AL)
    assert np.isclose(result["Omega0"], 2.890028961, atol=2e-7)
    assert np.isclose(result["xi0"], 0.790958549, atol=2e-7)
    assert result["omega_pp"] > 0


def test_sagittal_assembly_shapes():
    mats = assemble_sagittal(AL.lam + 2, AL.lam, AL.lam + 2, 1.0, N=12)
    expected = 2 * (12 + 1)
    for matrix in mats[:4]:
        assert matrix.shape == (expected, expected)
    assert mats[4] == 13
```

- [ ] **Step 2: Run the numerical tests**

Run: `.venv/bin/python -m pytest tests/test_numerics.py -q`

Expected: PASS, 3 tests. If the archived solver produces a reference delta larger than the stated tolerance, investigate the numerical result before adjusting any tolerance.

- [ ] **Step 3: Run the complete quick suite**

Run: `.venv/bin/python -m pytest -q`

Expected: PASS, 11 tests.

- [ ] **Step 4: Commit scientific regression tests**

```bash
git add tests/test_numerics.py
git commit -m "test: cover core numerical invariants"
```

### Task 6: Add reproducibility commands and English documentation

**Files:**
- Create: `Makefile`
- Replace: `README.md`

- [ ] **Step 1: Add the Makefile**

Create:

```makefile
PYTHON ?= python3
RUN_SCRIPTS := $(sort $(wildcard code/run*.py))

.PHONY: test reproduce figures clean

test:
	$(PYTHON) -m pytest -q

reproduce:
	@mkdir -p outputs
	@set -e; for script in $(RUN_SCRIPTS); do \
		echo "Running $$script"; \
		$(PYTHON) $$script; \
	done

figures:
	$(PYTHON) code/gen_figures_r2.py

clean:
	rm -rf outputs .pytest_cache code/__pycache__ tests/__pycache__
```

- [ ] **Step 2: Replace the README with complete English guidance**

The README must contain these concrete sections and commands:

```markdown
# Generic ZGV Points as EP2s

This repository contains the numerical code, reference data, and reference
figures for the study *Generic zero-group-velocity points of elastic plates as
exceptional points of the propagation-constant spectrum*.

## Contents
## Requirements
## Installation
## Quick verification
## Full reproduction
## Script guide
## Data and reference figures
## Generated outputs
## Citation
## License
```

Installation must show `python3 -m venv .venv`, activation, and `pip install -r requirements.txt`. Quick verification must show `make test`. Full reproduction must show `make reproduce` followed by `make figures`, explain that generated artifacts go to `outputs/`, and state that the historical script under `code/legacy/` is unsupported. The citation section must identify the project title and link to `https://github.com/shengtianchenhit-ai/zgv-EP2s` without inventing authors or a DOI.

- [ ] **Step 3: Test documented entry points**

Run:

```bash
make PYTHON=.venv/bin/python test
make -n PYTHON=.venv/bin/python reproduce
make -n PYTHON=.venv/bin/python figures
```

Expected: tests pass; dry runs show all numbered scripts in lexical order and the supported figure generator.

- [ ] **Step 4: Commit documentation and entry points**

```bash
git add Makefile README.md
git commit -m "docs: add reproducible workflow"
```

### Task 7: Full verification, review, and GitHub delivery

**Files:**
- Verify all tracked files
- Update only files required by review findings

- [ ] **Step 1: Run the complete automated suite freshly**

Run:

```bash
rm -rf outputs
make PYTHON=.venv/bin/python test
make PYTHON=.venv/bin/python reproduce
make PYTHON=.venv/bin/python figures
```

Expected: every command exits 0; all tests pass; the numbered scripts generate their JSON/PNG/CSV outputs; final figures are generated under `outputs/figures/`.

- [ ] **Step 2: Verify required artifacts and scientific checks**

Run:

```bash
test -f outputs/results.json
test -f outputs/results_08.json
test -f outputs/silicon_cert.json
test -f outputs/convergence_r2.json
test -f outputs/galerkin_r3.json
test -f outputs/figures/Figure5.pdf
rg -n 'PASS_verify' outputs/results_08.json code/run08_verify.py
```

Expected: all file checks exit 0; `outputs/results_08.json` records `PASS_verify` as true.

- [ ] **Step 3: Run publication-scope and secret checks**

Run:

```bash
if git ls-files | rg '(^manuscript/|\.html$)'; then exit 1; fi
rg -n -i --hidden --glob '!.git/**' --glob '!outputs/**' \
  --glob '!docs/superpowers/**' \
  '(api[_-]?key|client_secret|password|passwd|BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY|Authorization: Bearer)' \
  .
```

Expected: no manuscript/HTML paths and no actual secrets. Review any lexical false positive before proceeding.

- [ ] **Step 4: Review the final diff and repository cleanliness**

Run:

```bash
git diff --check
git status --short
git log --oneline --decorate -10
git ls-files
```

Expected: only intentional uncommitted review fixes, if any; `outputs/` and `.venv/` absent from tracked files.

- [ ] **Step 5: Apply review findings and create a final fix commit if needed**

For each concrete finding, add or update the smallest regression test, verify it fails for the original issue, apply the minimal fix, rerun that test and the complete suite, then commit:

```bash
git add -u
git commit -m "fix: address repository review"
```

If there are no findings, do not create an empty commit.

- [ ] **Step 6: Push the reviewed main branch**

Run:

```bash
git status --short
git push origin main
```

Expected: clean status before push; Git reports `main -> main` and the new remote tip.

- [ ] **Step 7: Verify the remote state independently**

Run:

```bash
LOCAL_SHA=$(git rev-parse HEAD)
REMOTE_SHA=$(gh api repos/shengtianchenhit-ai/zgv-EP2s/commits/main --jq .sha)
test "$LOCAL_SHA" = "$REMOTE_SHA"
gh repo view shengtianchenhit-ai/zgv-EP2s --json url,defaultBranchRef,visibility
```

Expected: local and remote SHAs match; the repository URL is `https://github.com/shengtianchenhit-ai/zgv-EP2s`, the default branch is `main`, and visibility is `PUBLIC`.
