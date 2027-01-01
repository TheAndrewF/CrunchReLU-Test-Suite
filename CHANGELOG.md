# Changelog

## v0.3.2 ? 2027-01-01

### Fixed
- Corrected the quintic `CrunchReLU` coefficients so the middle polynomial actually satisfies the documented `C^2` boundary conditions at `x = ?1`. With the intended conditions `P(1) = 1`, `P'(1) = 1`, `P''(1) = 0`, `P'(0) = a`, `P'(-1) = b`, and `P''(-1) = 0`, the unique solution includes a generally nonzero `x^4` term (`c4 = (b - 1) / 16`); the previous implementation omitted `x^4` and did not satisfy the endpoint slope or curvature conditions.
- Updated the PyTorch forward pass, NumPy reference implementation, analytical NumPy derivative, and `_quintic_coefficients` to include `c4`.
- Added boundary-condition tests asserting `P(1) = 1`, `P'(1) = 1`, `P'(-1) = b`, `P'(0) = a`, and `P''(?1) = 0` for the quintic, plus endpoint `C^1` checks for both variants.

## v0.3.1 — 2026-12-27

### Changed
- GitHub account renamed from `CrunchSolutions` to `TheAndrewF`: repository URL, `LICENSE` copyright, `README.md` links, and `PROVENANCE.md` now use `TheAndrewF`. No code changes.

## v0.3.0 — 2026-12-26

### Changed
- **Relicensed under the MIT License** (same as `polycrunch`, copyright CrunchSolutions) to make reuse and modification easy for researchers; replaced the previous all-rights-reserved notice.
- **Renamed PolyReLU → CrunchReLU** throughout the suite:
  - `src/PolyReLU.py` → `src/CrunchReLU.py`
  - `CubicPolyReLU` → `CubicCrunchReLU`, `QuinticPolyReLU` → `QuinticCrunchReLU`
  - `cubic_polyrelu_numpy` → `cubic_crunchrelu_numpy`, `quintic_polyrelu_numpy` → `quintic_crunchrelu_numpy`
  - plot labels use "Cubic/Quintic CrunchReLU"; learned-curve output files use `*_crunchrelu_learned_curves.png` / `*_crunchrelu_learned_derivatives.png`; default output directory is `crunchrelu_plots`
  - CLI banner, prompts, contestant names, and comparison plots now say CrunchReLU
- `NanoGPTBlockMLP` renamed to `GatedFFNMLP` (historical alias `NanoGPTBlockMLP` kept); README no longer describes the MNIST gated block as "NanoGPT". The docstring already noted it was a gated-FFN block rather than a GPT.

### Added
- Non-interactive CLI: `--yes`, `--model`, `--variant`, `--baselines`, `--epochs`, `--seed`, `--init-a`, `--init-b`, `--freeze-a`, `--freeze-b`, `--output-dir`, `--data-dir`, `--device`, `--no-plots`.
- Per-run JSON summary (`results_<timestamp>.json`, never overwritten) containing config, metrics, and learned layer parameters.
- `tests/test_crunchrelu.py` pytest suite: NumPy/Torch parity, float64 `gradcheck`, finiteness in float32/bfloat16 over `[-100, 100]`, derivative consistency, boundary continuity, legacy alias warnings, module shim, plotting smoke test, CLI parsing.
- `PROVENANCE.md` and this `CHANGELOG.md`.

### Deprecated / preserved
- PolyReLU-era aliases still work and emit `DeprecationWarning`: `CubicPolyReLU`, `QuinticPolyReLU`, `cubic_polyrelu_numpy`, `quintic_polyrelu_numpy`, legacy `"Cubic PolyReLU"` / `"Quintic PolyReLU"` strings in `activation_numpy` / `derivative_numpy`, the legacy plot methods, and `src/PolyReLU.py`.
- Git tag `polyrelu-era` marks final PolyReLU-named commit `79c6ebb`.

### Fixed
- README rewritten: removed duplicated title/body, repaired broken Markdown tables, labelled benchmark numbers as historical single-run preliminaries.
- `requirements.txt` now lists the actual dependencies instead of a copy of import statements plus prose.
- `.GITIGNORE` renamed to `.gitignore`; added ignores for `crunchrelu_plots/`, `data/`, caches.
- Stability: ELU NumPy helpers avoid overflow on positive inputs; GELU erf helper handles arbitrary array shapes (including scalars); `activation_numpy` raises a clear error when `a`/`b` are missing.

## Initial release — 2026-10-01

- Initial commit `79c6ebb` ("feat: initial commit of PolyReLU core architecture and test suite") published `src/PolyReLU.py` with cubic/quintic PolyReLU modules, NumPy references, plotting, and an interactive MNIST benchmark tournament.
