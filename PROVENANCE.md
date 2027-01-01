# Provenance: PolyReLU → CrunchReLU

This repository records the naming history of the activation function now called **CrunchReLU**, formerly **PolyReLU**.

## Timeline

| Date (UTC) | Event |
|---|---|
| 2026-10-01 | GitHub repository created as `CrunchSolutions/PolyReLU-Test-Suite`. Initial commit `79c6ebb` ("feat: initial commit of PolyReLU core architecture and test suite") added `src/PolyReLU.py`, defining `CubicPolyReLU` and `QuinticPolyReLU`. |
| 2026-12-26 | `polycrunch` 0.2.0 was first published to PyPI with the activation named PolyReLU (`v0.2.0`, commit `3f1ef6c` in `CrunchSolutions/polycrunch`). |
| 2026-12-26 | The activation was renamed **CrunchReLU** in `polycrunch` 0.3.0 (commit `6bc5e41`, tag `v0.3.0`). PolyReLU-era names were kept as deprecated aliases. |
| 2026-12-26 | This repository was renamed to `CrunchSolutions/CrunchReLU-Test-Suite` and updated to CrunchReLU in v0.3.0 (tag `v0.3.0`). GitHub redirects the old repository URL. |
| 2026-12-27 | The GitHub account was renamed from `CrunchSolutions` to `TheAndrewF`; this repository is now `TheAndrewF/CrunchReLU-Test-Suite` (v0.3.1). Earlier commits and `polycrunch` 0.2.0/0.3.0 artifacts retain the historical `CrunchSolutions` name. |
| 2027-01-01 | v0.3.2 corrected the quintic CrunchReLU coefficients so the documented `C^2` join conditions at `x = ?1` hold; the naming and earlier artifacts are unchanged. |

## Why the name changed

"PolyReLU" turned out to collide with unrelated uses of the same name:

- **PolyCom** ([arXiv:2411.03884](https://arxiv.org/abs/2411.03884)) uses `PolyReLU(x) = Σ aᵢ ReLUⁱ(x)` for a different parametric polynomial ReLU family.
- The private-inference / ReBoot / NOMAI line ([arXiv:2306.08538](https://arxiv.org/abs/2306.08538)) also uses the name for its piecewise-linear unit.

Other candidate names were already in use (cubic ReLU / RePU, LeakyCubic, polyClip / HorNets, CPReLU), so **CrunchReLU** was chosen to be distinctive and searchable.

## Where the old name still lives

Preserved as a remembrance, not as the recommended API:

- **Git history:** commit `79c6ebb` and the annotated tag `polyrelu-era` (the final PolyReLU-named state of this repository).
- **Legacy module shim:** `src/PolyReLU.py` — importing or running it emits a `DeprecationWarning` and delegates to `src/CrunchReLU.py`.
- **Deprecated Python aliases** (all emit `DeprecationWarning` when used):
  - classes `CubicPolyReLU`, `QuinticPolyReLU`
  - NumPy functions `cubic_polyrelu_numpy`, `quintic_polyrelu_numpy`
  - name strings `"Cubic PolyReLU"` / `"Quintic PolyReLU"` accepted by `activation_numpy` and `derivative_numpy`
  - plot methods `ActivationPlotter.plot_learned_polyrelu_curves` and `ActivationPlotter.plot_learned_polyrelu_derivatives`
- **Old repository names:** `CrunchSolutions/PolyReLU-Test-Suite` and `CrunchSolutions/CrunchReLU-Test-Suite` (GitHub redirects to the current `TheAndrewF/CrunchReLU-Test-Suite` repository while the old account name remains unclaimed).
- **Old README:** preserved in git history at `79c6ebb`; the current README keeps the historical preliminary results with an explicit caveat.
- **PyPI:** the original `polycrunch` 0.2.0 release (PolyReLU API) remains available and untouched; 0.3.0 is the CrunchReLU release.
