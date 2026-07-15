# Reproducible Repository Design

## Objective

Turn the supplied research archive into a conservative, reproducible public code release in `shengtianchenhit-ai/zgv-EP2s`. The release will include source code, numerical data, and the six reference figures. It will exclude the manuscript sources, manuscript PDFs, and the Chinese lecture HTML file.

## Constraints

- Preserve the numerical methods, equations, material parameters, solver logic, and reference data.
- Retain the numbered `run01` through `run11` scripts and their execution order.
- Keep existing Chinese comments and docstrings where changing them would add scientific-code risk.
- Write all public-facing repository documentation in English.
- Publish under the MIT License.
- Do not commit generated runtime output.

## Considered Approaches

1. **Archive mirror:** Copy the files and add minimal documentation. This has the smallest diff but leaves broken paths and missing dependencies unresolved.
2. **Conservative reproducibility release:** Preserve the scientific implementation while repairing project layout, paths, dependencies, orchestration, and verification. This is the selected approach.
3. **Installable Python package:** Convert the project to a package with a unified CLI and deeper refactoring. This would improve long-term extensibility but create unnecessary scientific-code churn for the current release.

## Repository Structure

```text
zgv-EP2s/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Makefile
├── code/
│   ├── lamb_core.py
│   ├── aniso_core.py
│   ├── run01_locate_zgv.py ... run11_galerkin.py
│   ├── gen_figures_r2.py
│   └── legacy/
│       └── figs_paper1_new.py
├── data/
├── figures/
├── tests/
└── outputs/                 # generated locally and ignored by Git
```

The repository root is the supported working directory. `data/` and `figures/` contain tracked reference artifacts. `outputs/` contains regenerated results and figures and is excluded from Git.

## Supported Execution Flow

- `make test` runs syntax, import, and fast numerical tests.
- `make reproduce` runs `run01` through `run11` in dependency order.
- `make figures` regenerates figures from tracked data into `outputs/figures/` without overwriting the reference PDFs.
- Each supported script creates its required output directories.
- `run01` writes the canonical `outputs/results.json` consumed by later verification and figure-generation scripts.
- Existing references to `out/`, `figdata/`, and `/mnt/user-data/outputs` are replaced with repository-local paths.

## Legacy Script Policy

`figs_paper1_new.py` depends on a missing `pubstyle` helper and represents an older figure workflow. It will be retained under `code/legacy/` for provenance, clearly marked as unsupported, and excluded from the standard reproduction targets. The supported figure workflow is `code/gen_figures_r2.py`.

## Dependencies

The Python environment will be documented in `requirements.txt` and will include NumPy, SciPy, Matplotlib, mpmath, pandas, and pytest. The README will provide virtual-environment setup commands and list the tested Python version.

## Error Handling and Portability

- Scripts will resolve inputs and outputs relative to the repository rather than the caller's machine.
- Missing input files will fail with paths that identify the absent artifact.
- Plotting will use a non-interactive backend for headless execution.
- Generated artifacts will be written only below `outputs/`.
- No machine-specific absolute output paths will remain in the supported workflow.

## Verification

Verification before push will include:

1. A secret and private-key pattern scan over publishable files.
2. Python syntax and import checks.
3. Fast tests of core dispersion and matrix-assembly behavior against known reference values or invariants.
4. Execution of the core dependency chain, including `run01` and the downstream verification that consumes its canonical results.
5. Full reproduction and figure generation when practical in the available environment; any environment-specific limitation will be reported explicitly rather than hidden.
6. Git status, committed-file scope, and remote-branch verification after push.

## Documentation

The English README will describe the scientific purpose, repository contents, installation, supported commands, script-to-output mapping, expected runtime characteristics, reference data and figures, license, and a repository citation using the project title and repository URL. It will not invent unpublished author or DOI metadata.

## Delivery

The organized release will be committed to the existing `main` branch of the public GitHub repository. The final handoff will identify the pushed commit and summarize verification evidence.
