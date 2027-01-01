# CrunchReLU Test Suite

**CrunchReLU** (formerly **PolyReLU**) is a learnable, piecewise-polynomial activation function for neural networks. This repository is an interactive and scriptable test suite that benchmarks CrunchReLU variants against standard activations on MNIST.

> **Renamed:** PolyReLU was renamed to **CrunchReLU** in v0.3.0 on 2026-12-26 to avoid collisions with unrelated uses of "PolyReLU" in the literature. Old names still work as deprecated aliases. See [Naming history](#naming-history) and [`PROVENANCE.md`](PROVENANCE.md).

## The activation

CrunchReLU adds two learnable scalars per layer, `a` and `b`:

- `a`: slope at `x = 0` (`a = P'(0)`), controlling the middle curvature.
- `b`: slope of the negative linear tail (`b = P'(-1)`), clamped to `>= 0` in the forward pass.

```
        { x                              for x > 1
f(x) =  { P(x)                           for -1 <= x <= 1
        { b * (x + 1) + P(-1)            for x < -1
```

Two variants of the middle polynomial `P` are provided:

| Class | PyTorch module | NumPy reference | Smoothness at x = ±1 |
|---|---|---|---|
| Cubic | `CubicCrunchReLU` | `cubic_crunchrelu_numpy` | C1 (value + slope continuous) |
| Quintic | `QuinticCrunchReLU` | `quintic_crunchrelu_numpy` | C2 (value + slope + curvature continuous) |

The middle polynomials are pinned by the boundary conditions `P(1) = 1`, `P'(1) = 1`, `P'(0) = a`, and `P'(-1) = b`; the quintic additionally imposes `P''(-1) = P''(1) = 0` (the linear tails have zero curvature). The quintic therefore includes a generally nonzero `x^4` term. **v0.3.2** fixes the quintic coefficients, which previously omitted `x^4` and did not satisfy the endpoint slope/curvature conditions.

For the packaged library version (NumPy, PyTorch, and Triton/CUDA kernels), see [`polycrunch`](https://github.com/TheAndrewF/polycrunch) on [PyPI](https://pypi.org/project/polycrunch/).

## Quick start

```bash
python -m pip install -r requirements.txt
python src/CrunchReLU.py          # interactive benchmark tournament
```

Non-interactive run (prints results, saves plots, and writes a JSON summary):

```bash
python src/CrunchReLU.py --yes \
  --model gated_ffn \
  --variant both \
  --baselines gelu,silu \
  --epochs 5 \
  --seed 42
```

### Options

| Option | Values / default | Description |
|---|---|---|
| `--yes` | off | Run non-interactively; use defaults for any option not given. |
| `--model` | `simple_mlp`, `deep_mlp`, `simple_cnn`, `gated_ffn` | Architecture. Prompted interactively, or `simple_mlp` with `--yes`. |
| `--variant` | `cubic`, `quintic`, `both` | CrunchReLU variant(s) to include. Prompted, or `both` with `--yes`. |
| `--baselines` | comma-separated keys: `relu`, `gelu`, `leakyrelu`, `silu`, `elu`; or `all` / `none` | Baselines to compare against. Prompted (default `silu,gelu`), or `silu,gelu` with `--yes`. |
| `--epochs` | `5` | Training epochs per contestant. |
| `--seed` | `42` | Random seed applied before every contestant. |
| `--init-a`, `--init-b` | `0.50`, `0.10` | Initial values of `a` and `b`. |
| `--freeze-a`, `--freeze-b` | off | Keep `a` and/or `b` fixed instead of training them. |
| `--output-dir` | `crunchrelu_plots` | Directory for plots and JSON results. |
| `--data-dir` | `./data` | MNIST download directory. |
| `--device` | `auto`, `cpu`, `cuda` | Compute device. |
| `--no-plots` | off | Skip PNGs; still writes the JSON summary. |

Every run writes a unique `results_<YYYYMMDD_HHMMSS>.json` into `--output-dir` with the configuration, final/best test accuracy, final training loss, elapsed time, and learned per-layer `(a, b)` values.

### Architectures

| Key | Class | Description |
|---|---|---|
| `simple_mlp` | `SimpleMLP` | 3 hidden linear layers (256, 128, 64). |
| `deep_mlp` | `DeepMLP` | 5 hidden linear layers (512, 256, 128, 64, 32). |
| `simple_cnn` | `SimpleCNN` | 2 Conv2D + MaxPool stages, then a small classifier. |
| `gated_ffn` | `GatedFFNMLP` | GLU-style gated FFN block on flattened MNIST: `w2(act(w1 x) * w3 x)`. Historically named `NanoGPTBlockMLP`; it is **not** a full NanoGPT transformer. |

CrunchReLU adds 2 learnable scalars per activation layer (2 per MLP hidden layer, 3 for the CNN, 2 for the gated FFN). The remaining parameters, data, optimizer (`Adam`, lr `1e-3`), batch sizes, epochs, and seed are shared across contestants in a run.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The test suite checks the PyTorch modules against the NumPy reference implementations, `torch.autograd.gradcheck` in float64, finite outputs/gradients on `[-100, 100]` in float32 and bfloat16, derivative consistency, endpoint value/slope conditions (`P(1) = 1`, `P'(1) = 1`, `P'(-1) = b`, `P'(0) = a`) and quintic curvature continuity (`P''(?1) = 0`), the deprecated PolyReLU-era aliases, the legacy `src/PolyReLU.py` shim, and basic plotting/CLI helpers.

## Preliminary results (historical)

The numbers below are **single-run preliminary results from the original PolyReLU README** (5 epochs on MNIST, gated FFN-style block, historical seed/run details incomplete). They are preserved for context only: differences of a few tenths of a percent are within single-run noise and are **not** a controlled multi-seed benchmark.

| Activation | Test accuracy | Final training loss |
|---|---|---|
| GELU (baseline) | 97.40% | ~0.045 |
| SiLU / Swish | 95.60% – 97.56% | ~0.048 |
| Cubic CrunchReLU (C1) | 97.66% | ~0.039 |
| Quintic CrunchReLU (C2) | 97.74% | ~0.040 |

Re-run the CLI above to reproduce or extend these results.

## Naming history

- **2026-10-01** - Repository created as `CrunchSolutions/PolyReLU-Test-Suite` (now `TheAndrewF/CrunchReLU-Test-Suite`); initial commit `79c6ebb` added `src/PolyReLU.py` with `CubicPolyReLU` and `QuinticPolyReLU`.
- **2026-12-26** — "PolyReLU" was already in use elsewhere (PolyCom, [arXiv:2411.03884](https://arxiv.org/abs/2411.03884); private-inference work such as [arXiv:2306.08538](https://arxiv.org/abs/2306.08538)), so the activation was renamed **CrunchReLU**. The library `polycrunch` shipped 0.3.0 under the new name, and this repository was updated to match.
- **Preserved for remembrance:** `CubicPolyReLU`, `QuinticPolyReLU`, `cubic_polyrelu_numpy`, `quintic_polyrelu_numpy`, legacy `"Cubic PolyReLU"` / `"Quintic PolyReLU"` names in `activation_numpy` / `derivative_numpy`, the legacy plot method names, and the `src/PolyReLU.py` entry-point shim all still work and emit `DeprecationWarning`. The git tag `polyrelu-era` marks the final PolyReLU-named commit (`79c6ebb`).

See [`PROVENANCE.md`](PROVENANCE.md) for the full record and [`CHANGELOG.md`](CHANGELOG.md) for what changed.

## License

MIT — see [`LICENSE`](LICENSE). Same license as the `polycrunch` library.
