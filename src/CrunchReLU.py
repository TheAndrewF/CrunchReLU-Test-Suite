"""CrunchReLU Test Suite (formerly the PolyReLU Test Suite).

CrunchReLU is a learnable piecewise-polynomial activation:

    f(x) = x                            for x > 1
    f(x) = P(x)                         for -1 <= x <= 1
    f(x) = b * (x + 1) + P(-1)          for x < -1

where P is cubic (C1-smooth at +/-1) or quintic (C2-smooth at +/-1),
``a = P'(0)`` and ``b = P'(-1)`` (the slope of the linear tail below -1,
clamped to be non-negative in the forward pass). The cubic and quintic
constraints P(1) = 1, P'(1) = 1, P'(0) = a and P'(-1) = b, plus
P''(+/-1) = 0 for the quintic, determine the coefficients uniquely.

Run ``python src/CrunchReLU.py`` for the interactive benchmark tournament,
or pass ``--yes`` plus options for a non-interactive run (see ``--help``).

PolyReLU was renamed to CrunchReLU in v0.3.0; old PolyReLU-era names remain
available as deprecated aliases. See PROVENANCE.md and CHANGELOG.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402

__version__ = "0.3.2"

_LEGACY_HINT = (
    "PolyReLU was renamed to CrunchReLU in v0.3.0; "
    "see PROVENANCE.md for the naming record."
)


def _warn_legacy(old: str, new: str, stacklevel: int = 3) -> None:
    """Emit the standard PolyReLU-era deprecation warning."""
    warnings.warn(
        f"`{old}` is deprecated; use `{new}` instead. {_LEGACY_HINT}",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


# =====================================================================
# 1. CrunchReLU Activations
# =====================================================================


def _cubic_coefficients(a, b):
    """Coefficients (c0, c1, c2, c3) of P(x) = sum(c_i * x**i) on [-1, 1]."""
    c1 = a
    c2 = (1.0 - b) / 4.0
    c3 = (1.0 + b - 2.0 * a) / 6.0
    c0 = 1.0 - c3 - c2 - c1
    return c0, c1, c2, c3


def _quintic_coefficients(a, b):
    """Coefficients (c0, c1, c2, c3, c4, c5) of P(x) on [-1, 1].

    The six conditions P(1) = 1, P'(1) = 1, P''(1) = 0, P'(0) = a,
    P'(-1) = b and P''(-1) = 0 determine all six coefficients. The x^4
    coefficient is generally nonzero: forcing c4 = 0 makes the boundary
    conditions inconsistent unless b = 1.
    """
    c1 = a
    c2 = 3.0 * (1.0 - b) / 8.0
    c3 = (1.0 + b - 2.0 * a) / 3.0
    c4 = (b - 1.0) / 16.0
    c5 = (2.0 * a - b - 1.0) / 10.0
    c0 = 1.0 - c5 - c4 - c3 - c2 - c1
    return c0, c1, c2, c3, c4, c5


def _cubic_torch(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Functional cubic CrunchReLU forward pass in PyTorch."""
    b_eff = torch.clamp(b, min=0.0)
    c0, c1, c2, c3 = _cubic_coefficients(a, b_eff)

    x_clamped = torch.clamp(x, min=-1.0, max=1.0)
    polynomial = (
        c3 * x_clamped ** 3
        + c2 * x_clamped ** 2
        + c1 * x_clamped
        + c0
    )
    p_minus_one = -c3 + c2 - c1 + c0
    negative = b_eff * (x + 1.0) + p_minus_one

    return torch.where(
        x > 1.0,
        x,
        torch.where(x >= -1.0, polynomial, negative),
    )


def _quintic_torch(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Functional quintic CrunchReLU forward pass in PyTorch."""
    b_eff = torch.clamp(b, min=0.0)
    c0, c1, c2, c3, c4, c5 = _quintic_coefficients(a, b_eff)

    x_clamped = torch.clamp(x, min=-1.0, max=1.0)
    x2 = x_clamped ** 2
    x4 = x2 ** 2
    polynomial = (
        c5 * x4 * x_clamped
        + c4 * x4
        + c3 * x2 * x_clamped
        + c2 * x2
        + c1 * x_clamped
        + c0
    )
    p_minus_one = -c5 + c4 - c3 + c2 - c1 + c0
    negative = b_eff * (x + 1.0) + p_minus_one

    return torch.where(
        x > 1.0,
        x,
        torch.where(x >= -1.0, polynomial, negative),
    )


class CubicCrunchReLU(nn.Module):
    """C1-smooth cubic CrunchReLU (formerly CubicPolyReLU).

    Parameters:
        init_a: Initial slope at x = 0.
        init_b: Initial negative-side leak slope (clamped to >= 0 in forward).
        trainable_a: Learn ``a`` via backpropagation when True.
        trainable_b: Learn ``b`` via backpropagation when True.
    """

    def __init__(
        self,
        init_a: float = 0.50,
        init_b: float = 0.10,
        trainable_a: bool = True,
        trainable_b: bool = True,
    ):
        super().__init__()

        a = torch.tensor(float(init_a))
        b = torch.tensor(float(init_b))

        if trainable_a:
            self.a = nn.Parameter(a)
        else:
            self.register_buffer("a", a)

        if trainable_b:
            self.b = nn.Parameter(b)
        else:
            self.register_buffer("b", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _cubic_torch(x, self.a, self.b)


class QuinticCrunchReLU(nn.Module):
    """C2-smooth quintic CrunchReLU (formerly QuinticPolyReLU).

    Parameters:
        init_a: Initial slope at x = 0.
        init_b: Initial negative-side leak slope (clamped to >= 0 in forward).
        trainable_a: Learn ``a`` via backpropagation when True.
        trainable_b: Learn ``b`` via backpropagation when True.
    """

    def __init__(
        self,
        init_a: float = 0.50,
        init_b: float = 0.10,
        trainable_a: bool = True,
        trainable_b: bool = True,
    ):
        super().__init__()

        a = torch.tensor(float(init_a))
        b = torch.tensor(float(init_b))

        if trainable_a:
            self.a = nn.Parameter(a)
        else:
            self.register_buffer("a", a)

        if trainable_b:
            self.b = nn.Parameter(b)
        else:
            self.register_buffer("b", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _quintic_torch(x, self.a, self.b)


# --- Legacy PolyReLU-era aliases (deprecated since v0.3.0) ---


class CubicPolyReLU(CubicCrunchReLU):
    """Deprecated PolyReLU-era alias for :class:`CubicCrunchReLU`."""

    def __init__(self, *args, **kwargs):
        _warn_legacy("CubicPolyReLU", "CubicCrunchReLU")
        super().__init__(*args, **kwargs)


class QuinticPolyReLU(QuinticCrunchReLU):
    """Deprecated PolyReLU-era alias for :class:`QuinticCrunchReLU`."""

    def __init__(self, *args, **kwargs):
        _warn_legacy("QuinticPolyReLU", "QuinticCrunchReLU")
        super().__init__(*args, **kwargs)


# =====================================================================
# 2. Architecture Zoo
# =====================================================================


class SimpleMLP(nn.Module):
    """Standard MLP with 3 hidden layers."""

    def __init__(self, activation_factory):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            activation_factory(),
            nn.Linear(256, 128),
            activation_factory(),
            nn.Linear(128, 64),
            activation_factory(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


class DeepMLP(nn.Module):
    """MLP with 5 hidden layers."""

    def __init__(self, activation_factory):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            activation_factory(),
            nn.Linear(512, 256),
            activation_factory(),
            nn.Linear(256, 128),
            activation_factory(),
            nn.Linear(128, 64),
            activation_factory(),
            nn.Linear(64, 32),
            activation_factory(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    """Small CNN with 2 convolution + max-pool stages."""

    def __init__(self, activation_factory):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            activation_factory(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            activation_factory(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            activation_factory(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class GatedFFNMLP(nn.Module):
    """GLU-style gated feed-forward block for MNIST.

    Historically named ``NanoGPTBlockMLP``; it is a gated FFN block, not a
    full GPT transformer.
    """

    def __init__(self, activation_factory):
        super().__init__()
        d_in = 28 * 28
        d_hid = 256
        self.flatten = nn.Flatten()
        self.w1 = nn.Linear(d_in, d_hid, bias=False)
        self.w2 = nn.Linear(d_hid, 10, bias=False)
        self.w3 = nn.Linear(d_in, d_hid, bias=False)
        self.activation = activation_factory()

    def forward(self, x):
        x = self.flatten(x)
        gate = self.activation(self.w1(x))
        value = self.w3(x)
        out = self.w2(gate * value)
        return out


# Historical class name, kept so older scripts keep working.
NanoGPTBlockMLP = GatedFFNMLP


# =====================================================================
# 3. Activation Mathematics (NumPy reference)
# =====================================================================


def safe_name(name):
    """Convert a name into a filesystem-safe filename component."""
    result = str(name).lower()
    for char in [" ", "(", ")", ",", "=", ":", "/", "\\", "-", "."]:
        result = result.replace(char, "_")
    while "__" in result:
        result = result.replace("__", "_")
    return result.strip("_")


def _np_ab(a, b):
    if a is None or b is None:
        raise ValueError("CrunchReLU requires both `a` and `b`.")
    return float(a), max(0.0, float(b))


def cubic_crunchrelu_numpy(x, a, b):
    """NumPy reference implementation of :class:`CubicCrunchReLU`."""
    x = np.asarray(x)
    a, b = _np_ab(a, b)
    c0, c1, c2, c3 = _cubic_coefficients(a, b)

    x_clamped = np.clip(x, -1.0, 1.0)
    polynomial = (
        c3 * x_clamped ** 3
        + c2 * x_clamped ** 2
        + c1 * x_clamped
        + c0
    )
    p_minus_one = -c3 + c2 - c1 + c0
    negative = b * (x + 1.0) + p_minus_one

    return np.where(
        x > 1.0,
        x,
        np.where(x >= -1.0, polynomial, negative),
    )


def quintic_crunchrelu_numpy(x, a, b):
    """NumPy reference implementation of :class:`QuinticCrunchReLU`."""
    x = np.asarray(x)
    a, b = _np_ab(a, b)
    c0, c1, c2, c3, c4, c5 = _quintic_coefficients(a, b)

    x_clamped = np.clip(x, -1.0, 1.0)
    x2 = x_clamped ** 2
    x4 = x2 ** 2
    polynomial = (
        c5 * x4 * x_clamped
        + c4 * x4
        + c3 * x2 * x_clamped
        + c2 * x2
        + c1 * x_clamped
        + c0
    )
    p_minus_one = -c5 + c4 - c3 + c2 - c1 + c0
    negative = b * (x + 1.0) + p_minus_one

    return np.where(
        x > 1.0,
        x,
        np.where(x >= -1.0, polynomial, negative),
    )


def cubic_polyrelu_numpy(x, a, b):
    """Deprecated PolyReLU-era alias for :func:`cubic_crunchrelu_numpy`."""
    _warn_legacy("cubic_polyrelu_numpy", "cubic_crunchrelu_numpy")
    return cubic_crunchrelu_numpy(x, a, b)


def quintic_polyrelu_numpy(x, a, b):
    """Deprecated PolyReLU-era alias for :func:`quintic_crunchrelu_numpy`."""
    _warn_legacy("quintic_polyrelu_numpy", "quintic_crunchrelu_numpy")
    return quintic_crunchrelu_numpy(x, a, b)


def _is_crunchrelu_name(activation_name: str) -> bool:
    name = str(activation_name).lower()
    return "crunchrelu" in name or "polyrelu" in name


def _crunchrelu_variant(activation_name: str) -> str | None:
    """Return ``'cubic'``/``'quintic'`` for CrunchReLU names, else ``None``.

    Legacy PolyReLU-era names are accepted and emit a DeprecationWarning.
    """
    name = str(activation_name).lower()
    has_new = "crunchrelu" in name
    has_legacy = "polyrelu" in name
    if not (has_new or has_legacy):
        return None

    if "cubic" in name:
        variant = "cubic"
    elif "quintic" in name:
        variant = "quintic"
    else:
        raise ValueError(
            "CrunchReLU name must include 'cubic' or 'quintic': "
            f"{activation_name!r}"
        )

    if has_legacy and not has_new:
        canonical = (
            "Cubic CrunchReLU" if variant == "cubic" else "Quintic CrunchReLU"
        )
        _warn_legacy(str(activation_name), canonical, stacklevel=4)
    return variant


_erf_vectorized = np.vectorize(math.erf, otypes=[float])


def _erf_numpy(x):
    """Elementwise erf that also handles 0-d/scalar inputs."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.asarray(math.erf(float(arr)))
    return _erf_vectorized(arr)


def _gelu_numpy(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * x * (1.0 + _erf_numpy(x / math.sqrt(2.0)))


def _gelu_derivative_numpy(x):
    x = np.asarray(x, dtype=float)
    erf_values = _erf_numpy(x / math.sqrt(2.0))
    normal_pdf = np.exp(-0.5 * x ** 2) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1.0 + erf_values)
    return normal_cdf + x * normal_pdf


def activation_numpy(x, activation_name, a=None, b=None):
    """Evaluate an activation function elementwise with NumPy."""
    x = np.asarray(x)
    variant = _crunchrelu_variant(activation_name)
    if variant == "cubic":
        return cubic_crunchrelu_numpy(x, a, b)
    if variant == "quintic":
        return quintic_crunchrelu_numpy(x, a, b)

    name = str(activation_name).strip().lower()

    if name == "relu":
        return np.maximum(0.0, x)

    if name == "leakyrelu":
        return np.where(x >= 0.0, x, 0.01 * x)

    if "silu" in name or "swish" in name:
        sigmoid = 1.0 / (1.0 + np.exp(-x))
        return x * sigmoid

    if name == "elu":
        return np.where(x >= 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)

    if name == "gelu":
        return _gelu_numpy(x)

    raise ValueError(f"Unsupported activation: {activation_name}")


def derivative_numpy(x, activation_name, a=None, b=None):
    """Analytical derivative f'(x) of an activation function."""
    x = np.asarray(x)
    variant = _crunchrelu_variant(activation_name)

    if variant == "cubic":
        if a is None or b is None:
            raise ValueError("CrunchReLU requires both `a` and `b`.")
        a_val, b_val = float(a), max(0.0, float(b))
        _, c1, c2, c3 = _cubic_coefficients(a_val, b_val)
        inside = 3.0 * c3 * x ** 2 + 2.0 * c2 * x + c1
        return np.where(
            x > 1.0,
            1.0,
            np.where(x < -1.0, b_val, inside),
        )

    if variant == "quintic":
        if a is None or b is None:
            raise ValueError("CrunchReLU requires both `a` and `b`.")
        a_val, b_val = float(a), max(0.0, float(b))
        _, c1, c2, c3, c4, c5 = _quintic_coefficients(a_val, b_val)
        inside = (
            5.0 * c5 * x ** 4
            + 4.0 * c4 * x ** 3
            + 3.0 * c3 * x ** 2
            + 2.0 * c2 * x
            + c1
        )
        return np.where(
            x > 1.0,
            1.0,
            np.where(x < -1.0, b_val, inside),
        )

    name = str(activation_name).strip().lower()

    if name == "relu":
        return np.where(x > 0.0, 1.0, 0.0)

    if name == "leakyrelu":
        return np.where(x >= 0.0, 1.0, 0.01)

    if "silu" in name or "swish" in name:
        sigmoid = 1.0 / (1.0 + np.exp(-x))
        return sigmoid * (1.0 + x * (1.0 - sigmoid))

    if name == "elu":
        return np.where(x >= 0.0, 1.0, np.exp(np.minimum(x, 0.0)))

    if name == "gelu":
        return _gelu_derivative_numpy(x)

    raise ValueError(f"Unsupported activation derivative: {activation_name}")


# =====================================================================
# 4. Plotting System
# =====================================================================


class ActivationPlotter:
    """Save activation and derivative plots as PNG files."""

    def __init__(self, output_dir: str = "crunchrelu_plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _save(self, filename, title, ylabel, legend=False):
        plt.axhline(0.0, linewidth=0.8)
        plt.axvline(0.0, linewidth=0.8)
        plt.title(title, fontsize=13, fontweight="bold")
        plt.xlabel("Input (x)")
        plt.ylabel(ylabel)
        plt.xlim(-4.0, 4.0)
        plt.grid(True, alpha=0.25)
        if legend:
            plt.legend(loc="upper left")
        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        return path

    def plot_activation_curve(
        self,
        activation_name,
        arena_name,
        a=None,
        b=None,
    ):
        x = np.linspace(-4.0, 4.0, 1200)
        y = activation_numpy(x, activation_name, a, b)

        plt.figure(figsize=(9, 5), dpi=300)
        plt.plot(x, y, linewidth=2.0)
        if _is_crunchrelu_name(activation_name):
            plt.axvline(-1.0, linestyle=":", alpha=0.7)
            plt.axvline(1.0, linestyle=":", alpha=0.7)

        path = self._save(
            f"{safe_name(arena_name)}_{safe_name(activation_name)}_curve.png",
            f"{activation_name}\n{arena_name}",
            "Activation f(x)",
        )
        print(f"Saved activation curve: {path}")
        return path

    def plot_activation_derivative(
        self,
        activation_name,
        arena_name,
        a=None,
        b=None,
    ):
        x = np.linspace(-4.0, 4.0, 1200)
        y = derivative_numpy(x, activation_name, a, b)

        plt.figure(figsize=(9, 5), dpi=300)
        plt.plot(x, y, linewidth=2.0)
        if _is_crunchrelu_name(activation_name):
            plt.axvline(-1.0, linestyle=":", alpha=0.7)
            plt.axvline(1.0, linestyle=":", alpha=0.7)

        path = self._save(
            f"{safe_name(arena_name)}_{safe_name(activation_name)}_derivative.png",
            f"{activation_name} Derivative\n{arena_name}",
            "Derivative f'(x)",
        )
        print(f"Saved derivative graph: {path}")
        return path

    def plot_activation_comparison(self, activations, arena_name):
        x = np.linspace(-4.0, 4.0, 1200)
        plt.figure(figsize=(11, 6), dpi=300)
        for activation in activations:
            name = activation["name"]
            y = activation_numpy(
                x,
                name,
                activation.get("a"),
                activation.get("b"),
            )
            plt.plot(x, y, linewidth=2.0, label=name)

        path = self._save(
            f"{safe_name(arena_name)}_activation_comparison.png",
            f"Activation Function Comparison\n{arena_name}",
            "Activation f(x)",
            legend=True,
        )
        print(f"Saved activation comparison: {path}")
        return path

    def plot_derivative_comparison(self, activations, arena_name):
        x = np.linspace(-4.0, 4.0, 1200)
        plt.figure(figsize=(11, 6), dpi=300)
        for activation in activations:
            name = activation["name"]
            y = derivative_numpy(
                x,
                name,
                activation.get("a"),
                activation.get("b"),
            )
            plt.plot(x, y, linewidth=2.0, label=f"{name} f'(x)")

        path = self._save(
            f"{safe_name(arena_name)}_derivative_comparison.png",
            f"Activation Derivative Comparison\n{arena_name}",
            "Derivative f'(x)",
            legend=True,
        )
        print(f"Saved derivative comparison: {path}")
        return path

    def plot_learned_crunchrelu_curves(self, layer_params, variant, arena_name):
        if not layer_params:
            return None
        np_fn = (
            cubic_crunchrelu_numpy
            if variant == "cubic"
            else quintic_crunchrelu_numpy
        )
        x = np.linspace(-4.0, 4.0, 1200)

        plt.figure(figsize=(11, 6), dpi=300)
        plt.plot(
            x,
            np.maximum(0.0, x),
            linestyle="--",
            alpha=0.5,
            linewidth=1.5,
            label="Standard ReLU",
        )
        for layer_name, params in layer_params.items():
            y = np_fn(x, params["a"], params["b"])
            plt.plot(
                x,
                y,
                linewidth=2.0,
                label=(
                    f"{layer_name} "
                    f"(a={params['a']:.4f}, b={params['b']:.4f})"
                ),
            )
        plt.axvline(-1.0, linestyle=":", alpha=0.7)
        plt.axvline(1.0, linestyle=":", alpha=0.7)

        path = self._save(
            f"{safe_name(arena_name)}_{variant}_crunchrelu_learned_curves.png",
            f"Learned {str(variant).title()} CrunchReLU Across Layers\n{arena_name}",
            "Activation f(x)",
            legend=True,
        )
        print(f"Saved learned CrunchReLU curves: {path}")
        return path

    def plot_learned_crunchrelu_derivatives(self, layer_params, variant, arena_name):
        if not layer_params:
            return None
        display_name = (
            "Cubic CrunchReLU" if variant == "cubic" else "Quintic CrunchReLU"
        )
        x = np.linspace(-4.0, 4.0, 1200)

        plt.figure(figsize=(11, 6), dpi=300)
        for layer_name, params in layer_params.items():
            y = derivative_numpy(
                x,
                display_name,
                params["a"],
                params["b"],
            )
            plt.plot(
                x,
                y,
                linewidth=2.0,
                label=(
                    f"{layer_name} "
                    f"(a={params['a']:.4f}, b={params['b']:.4f})"
                ),
            )
        plt.axvline(-1.0, linestyle=":", alpha=0.7)
        plt.axvline(1.0, linestyle=":", alpha=0.7)

        path = self._save(
            f"{safe_name(arena_name)}_{variant}_crunchrelu_learned_derivatives.png",
            f"Learned {str(variant).title()} CrunchReLU Derivatives\n{arena_name}",
            "Derivative f'(x)",
            legend=True,
        )
        print(f"Saved learned CrunchReLU derivatives: {path}")
        return path

    # --- Legacy PolyReLU-era plot method names (deprecated since v0.3.0) ---

    def plot_learned_polyrelu_curves(self, layer_params, variant, arena_name):
        _warn_legacy(
            "ActivationPlotter.plot_learned_polyrelu_curves",
            "ActivationPlotter.plot_learned_crunchrelu_curves",
        )
        return self.plot_learned_crunchrelu_curves(
            layer_params,
            variant,
            arena_name,
        )

    def plot_learned_polyrelu_derivatives(self, layer_params, variant, arena_name):
        _warn_legacy(
            "ActivationPlotter.plot_learned_polyrelu_derivatives",
            "ActivationPlotter.plot_learned_crunchrelu_derivatives",
        )
        return self.plot_learned_crunchrelu_derivatives(
            layer_params,
            variant,
            arena_name,
        )


# =====================================================================
# 5. Benchmark Function
# =====================================================================


def evaluate_activation(
    model_factory,
    model_name,
    name,
    activation_factory,
    train_loader,
    test_loader,
    epochs=5,
    device="cpu",
    seed=42,
    output_dir="crunchrelu_plots",
    plot=True,
):
    """Train and evaluate one (model, activation) contestant."""
    print(f"\n--- Testing Activation: {name} ---")

    # Reproducibility: identical seed for every contestant.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device)
    model = model_factory(activation_factory).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    final_accuracy = 0.0
    final_loss = 0.0
    best_accuracy = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                predicted = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        final_accuracy = 100.0 * correct / total
        avg_loss = running_loss / len(train_loader)
        final_loss = avg_loss
        best_accuracy = max(best_accuracy, final_accuracy)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Test Accuracy: {final_accuracy:.2f}%"
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start_time

    print(
        f"Finished {name} in {elapsed:.2f}s | "
        f"Final Accuracy: {final_accuracy:.2f}%"
    )

    variant_name = _crunchrelu_variant(name)
    layer_params = {}

    if variant_name is not None:
        print("\n--- Learned Parameters Across Layers ---")
        layer_idx = 1
        for module in model.modules():
            if isinstance(module, (CubicCrunchReLU, QuinticCrunchReLU)):
                final_a = module.a.item()
                final_b = module.b.item()
                clamped_b = max(0.0, final_b)
                module_name = module.__class__.__name__
                print(
                    f"Layer {layer_idx} ({module_name}): "
                    f"learned a = {final_a:.6f} | "
                    f"learned b = {clamped_b:.6f}"
                )
                layer_params[f"Layer {layer_idx}"] = {
                    "a": final_a,
                    "b": clamped_b,
                }
                layer_idx += 1

    if plot:
        plotter = ActivationPlotter(output_dir)

        if variant_name is None:
            plotter.plot_activation_curve(name, model_name)
            plotter.plot_activation_derivative(name, model_name)
        elif layer_params:
            activation_label = (
                "Cubic CrunchReLU"
                if variant_name == "cubic"
                else "Quintic CrunchReLU"
            )
            plotter.plot_learned_crunchrelu_curves(
                layer_params=layer_params,
                variant=variant_name,
                arena_name=model_name,
            )
            plotter.plot_learned_crunchrelu_derivatives(
                layer_params=layer_params,
                variant=variant_name,
                arena_name=model_name,
            )
            for layer_name, params in layer_params.items():
                layer_arena = f"{model_name}_{layer_name}"
                plotter.plot_activation_curve(
                    activation_name=activation_label,
                    arena_name=layer_arena,
                    a=params["a"],
                    b=params["b"],
                )
                plotter.plot_activation_derivative(
                    activation_name=activation_label,
                    arena_name=layer_arena,
                    a=params["a"],
                    b=params["b"],
                )

    return {
        "accuracy": final_accuracy,
        "best_accuracy": best_accuracy,
        "loss": final_loss,
        "time": elapsed,
        "layer_params": layer_params,
    }


# =====================================================================
# 6. CLI and Main
# =====================================================================

MODEL_OPTIONS = {
    "simple_mlp": ("SimpleMLP", SimpleMLP, "Standard MLP (3 hidden layers)"),
    "deep_mlp": ("DeepMLP", DeepMLP, "Deep MLP (5 hidden layers)"),
    "simple_cnn": ("SimpleCNN", SimpleCNN, "Simple CNN (2 Conv2D + MaxPool)"),
    "gated_ffn": ("GatedFFNMLP", GatedFFNMLP, "Gated FFN (GLU-style)"),
}

BASELINE_OPTIONS = {
    "relu": ("ReLU", lambda: nn.ReLU()),
    "gelu": ("GELU", lambda: nn.GELU()),
    "leakyrelu": ("LeakyReLU", lambda: nn.LeakyReLU(negative_slope=0.01)),
    "silu": ("SiLU (Swish)", lambda: nn.SiLU()),
    "elu": ("ELU", lambda: nn.ELU()),
}

_MODEL_MENU = {
    "1": "simple_mlp",
    "2": "deep_mlp",
    "3": "simple_cnn",
    "4": "gated_ffn",
}
_VARIANT_MENU = {"1": "cubic", "2": "quintic", "3": "both"}
_BASELINE_MENU = {
    "1": "relu",
    "2": "gelu",
    "3": "leakyrelu",
    "4": "silu",
    "5": "elu",
}


def _parse_baseline_keys(raw: str) -> list[str]:
    """Parse ``'4, 2'``, ``'silu,gelu'``, ``'all'``, ``'6'``, ``'none'``/``'0'``."""
    text = str(raw).strip().lower()
    if text in ("", "0", "none"):
        return []
    if text in ("6", "all"):
        return list(BASELINE_OPTIONS)

    keys: list[str] = []
    for token in text.replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        token = _BASELINE_MENU.get(token, token)
        if token == "swish":
            token = "silu"
        if token not in BASELINE_OPTIONS:
            raise ValueError(
                f"unknown baseline {token!r}; choose from "
                f"{', '.join(BASELINE_OPTIONS)}, 'all', or 'none'"
            )
        if token not in keys:
            keys.append(token)
    return keys


def build_parser():
    parser = argparse.ArgumentParser(
        prog="CrunchReLU.py",
        description=(
            "CrunchReLU Test Suite: benchmark learnable piecewise "
            "cubic/quintic activation functions on MNIST."
        ),
        epilog=(
            "Example: python src/CrunchReLU.py --yes --model gated_ffn "
            "--variant both --baselines gelu,silu --epochs 5 --seed 42"
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Run non-interactively; use defaults for any option not given.",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_OPTIONS),
        default=None,
        help="Architecture to benchmark (default: prompt, or simple_mlp with --yes).",
    )
    parser.add_argument(
        "--variant",
        choices=["cubic", "quintic", "both"],
        default=None,
        help="CrunchReLU variant(s) to include (default: prompt, or both with --yes).",
    )
    parser.add_argument(
        "--baselines",
        default=None,
        metavar="KEYS",
        help=(
            "Comma-separated baselines (relu, gelu, leakyrelu, silu, elu), "
            "'all', or 'none' (default: prompt, or silu,gelu with --yes)."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Training epochs per contestant (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed applied before every contestant (default: 42).",
    )
    parser.add_argument(
        "--init-a",
        type=float,
        default=0.50,
        help="Initial value for CrunchReLU parameter a (default: 0.50).",
    )
    parser.add_argument(
        "--init-b",
        type=float,
        default=0.10,
        help="Initial value for CrunchReLU parameter b (default: 0.10).",
    )
    parser.add_argument(
        "--freeze-a",
        action="store_true",
        help="Keep parameter a fixed (non-trainable).",
    )
    parser.add_argument(
        "--freeze-b",
        action="store_true",
        help="Keep parameter b fixed (non-trainable).",
    )
    parser.add_argument(
        "--output-dir",
        default="crunchrelu_plots",
        help="Directory for PNG plots and JSON results (default: crunchrelu_plots).",
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="MNIST data directory (default: ./data).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG plot generation; still writes the JSON summary.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    print("==========================================")
    print(f"       CrunchReLU Test Suite v{__version__}")
    print("==========================================")

    # -------------------------------------------------------------
    # Architecture selection
    # -------------------------------------------------------------
    if args.model is not None:
        model_key = args.model
    elif args.yes:
        model_key = "simple_mlp"
    else:
        print("\nSelect Architecture to Benchmark:")
        print("  1) Standard MLP (3 Hidden Layers)")
        print("  2) Deep MLP (5 Hidden Layers)")
        print("  3) Simple CNN (2 Conv2D + MaxPool Layers)")
        print("  4) Gated FFN (GLU-Style)")
        choice = input("Enter choice (1-4, default 1): ").strip() or "1"
        model_key = _MODEL_MENU.get(choice, "simple_mlp")

    model_name, selected_model_factory, _ = MODEL_OPTIONS[model_key]

    # -------------------------------------------------------------
    # CrunchReLU variant selection
    # -------------------------------------------------------------
    if args.variant is not None:
        variant_choice = args.variant
    elif args.yes:
        variant_choice = "both"
    else:
        print("\nSelect CrunchReLU Variant / Mode:")
        print("  1) Cubic CrunchReLU (C1 Smooth)")
        print("  2) Quintic CrunchReLU (C2 Smooth)")
        print("  3) Duel Mode (Both Cubic & Quintic)")
        choice = input("Enter choice (1-3, default 3): ").strip() or "3"
        variant_choice = _VARIANT_MENU.get(choice, "both")

    # -------------------------------------------------------------
    # Initial parameters
    # -------------------------------------------------------------
    val_a = float(args.init_a)
    val_b = float(args.init_b)

    if not args.yes:
        try:
            val_a = float(
                input(
                    f"\nEnter initial value for 'a' (default {args.init_a:g}): "
                )
                or args.init_a
            )
        except ValueError:
            print(f"Invalid a. Using {args.init_a:g}.")
            val_a = float(args.init_a)

        try:
            val_b = float(
                input(
                    f"Enter initial value for 'b' (default {args.init_b:g}): "
                )
                or args.init_b
            )
        except ValueError:
            print(f"Invalid b. Using {args.init_b:g}.")
            val_b = float(args.init_b)

    if args.yes:
        train_a = not args.freeze_a
        train_b = not args.freeze_b
    else:
        default_a = "n" if args.freeze_a else "y"
        default_b = "n" if args.freeze_b else "y"
        raw_a = (
            input(
                "Make parameter 'a' trainable via backprop? "
                f"(y/n, default {default_a}): "
            )
            .strip()
            .lower()
            or default_a
        )
        raw_b = (
            input(
                "Make parameter 'b' trainable via backprop? "
                f"(y/n, default {default_b}): "
            )
            .strip()
            .lower()
            or default_b
        )
        train_a = raw_a == "y"
        train_b = raw_b == "y"

    # -------------------------------------------------------------
    # Baseline selection
    # -------------------------------------------------------------
    if args.baselines is not None:
        try:
            baseline_keys = _parse_baseline_keys(args.baselines)
        except ValueError as exc:
            parser.error(f"--baselines: {exc}")
    elif args.yes:
        baseline_keys = ["silu", "gelu"]
    else:
        print("\nSelect Baseline Activations to Benchmark Against:")
        print("  1) ReLU")
        print("  2) GELU")
        print("  3) LeakyReLU")
        print("  4) SiLU (Swish)")
        print("  5) ELU")
        print("  6) Run ALL Baselines")
        print("  0) No Baselines (CrunchReLU Only)")
        while True:
            raw = input(
                "\nEnter choice(s) separated by commas "
                "(e.g. '1, 2, 4' or '6' for all) [default: 4, 2]: "
            ).strip()
            try:
                baseline_keys = _parse_baseline_keys(raw or "4, 2")
                break
            except ValueError as exc:
                print(f"Invalid selection: {exc}")

    # -------------------------------------------------------------
    # Contestants
    # -------------------------------------------------------------
    selected_activations = {}
    for key in baseline_keys:
        label, factory = BASELINE_OPTIONS[key]
        selected_activations[label] = factory

    def _contestant_factory(module_cls):
        return lambda: module_cls(
            init_a=val_a,
            init_b=val_b,
            trainable_a=train_a,
            trainable_b=train_b,
        )

    if variant_choice in ("cubic", "both"):
        selected_activations[
            f"Cubic CrunchReLU (C1, a={val_a}, b={val_b})"
        ] = _contestant_factory(CubicCrunchReLU)

    if variant_choice in ("quintic", "both"):
        selected_activations[
            f"Quintic CrunchReLU (C2, a={val_a}, b={val_b})"
        ] = _contestant_factory(QuinticCrunchReLU)

    # -------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------
    print("\n--- Tournament Configuration ---")
    print(f"Target Model           : {model_name}")
    print(f"CrunchReLU Variant     : {variant_choice}")
    print(f"CrunchReLU Parameters  : Initial a = {val_a}, Initial b = {val_b}")
    print(f"Trainable Flags        : a = {train_a}, b = {train_b}")
    print(f"Epochs / Seed          : {args.epochs} / {args.seed}")
    print(f"Contestants            : {', '.join(selected_activations.keys())}")

    if not args.yes:
        confirm = (
            input("\nDo you want to run the benchmark tournament? (y/n): ")
            .strip()
            .lower()
        )
        if confirm != "y":
            print("Run cancelled by user. Exiting script.")
            return None

    # -------------------------------------------------------------
    # Device
    # -------------------------------------------------------------
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("--device cuda requested but CUDA is not available")
        device = torch.device(args.device)

    print(f"\nStarting benchmark tournament on: {device}")

    # -------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1000,
        shuffle=False,
        pin_memory=pin_memory,
    )

    # -------------------------------------------------------------
    # Tournament
    # -------------------------------------------------------------
    results = {}
    for name, activation_factory in selected_activations.items():
        results[name] = evaluate_activation(
            model_factory=selected_model_factory,
            model_name=model_name,
            name=name,
            activation_factory=activation_factory,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            device=device,
            seed=args.seed,
            output_dir=args.output_dir,
            plot=not args.no_plots,
        )

    # -------------------------------------------------------------
    # Final activation comparison plots (learned Layer 1 params)
    # -------------------------------------------------------------
    comparison_activations = []
    for name, result in results.items():
        variant_name = _crunchrelu_variant(name)
        if variant_name is None:
            comparison_activations.append(
                {"name": name, "a": None, "b": None}
            )
            continue

        label = (
            "Cubic CrunchReLU"
            if variant_name == "cubic"
            else "Quintic CrunchReLU"
        )
        params = result["layer_params"].get(
            "Layer 1",
            {"a": val_a, "b": val_b},
        )
        comparison_activations.append(
            {"name": label, "a": params["a"], "b": params["b"]}
        )

    if not args.no_plots and comparison_activations:
        plotter = ActivationPlotter(args.output_dir)
        plotter.plot_activation_comparison(comparison_activations, model_name)
        plotter.plot_derivative_comparison(comparison_activations, model_name)

    # -------------------------------------------------------------
    # Final results
    # -------------------------------------------------------------
    print("\n==========================================")
    print("             FINAL RESULTS")
    print("==========================================")

    header = (
        f"{'Activation':<50}"
        f"{'Final Acc.':>12}"
        f"{'Best Acc.':>12}"
        f"{'Loss':>12}"
        f"{'Time':>12}"
    )
    print(header)
    print("-" * len(header))

    for name, result in results.items():
        print(
            f"{name:<50}"
            f"{result['accuracy']:>11.2f}%"
            f"{result['best_accuracy']:>11.2f}%"
            f"{result['loss']:>12.4f}"
            f"{result['time']:>11.2f}s"
        )

    print("==========================================")

    if args.no_plots:
        print("\nPlots disabled (--no-plots).")
    else:
        print(f"\nGraphs saved to: {os.path.abspath(args.output_dir)}")

    # -------------------------------------------------------------
    # Machine-readable summary (timestamped, never overwritten)
    # -------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(args.output_dir, f"results_{stamp}.json")
    suffix = 1
    while os.path.exists(json_path):
        json_path = os.path.join(
            args.output_dir,
            f"results_{stamp}_{suffix:02d}.json",
        )
        suffix += 1

    summary = {
        "name": "CrunchReLU Test Suite",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model": model_name,
            "variant": variant_choice,
            "baselines": baseline_keys,
            "epochs": args.epochs,
            "seed": args.seed,
            "init_a": val_a,
            "init_b": val_b,
            "trainable_a": train_a,
            "trainable_b": train_b,
            "device": str(device),
        },
        "results": results,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Results JSON saved to: {json_path}")
    print("\nBenchmark complete.")
    return summary


__all__ = [
    "__version__",
    "CubicCrunchReLU",
    "QuinticCrunchReLU",
    "CubicPolyReLU",
    "QuinticPolyReLU",
    "cubic_crunchrelu_numpy",
    "quintic_crunchrelu_numpy",
    "cubic_polyrelu_numpy",
    "quintic_polyrelu_numpy",
    "activation_numpy",
    "derivative_numpy",
    "safe_name",
    "ActivationPlotter",
    "MODEL_OPTIONS",
    "BASELINE_OPTIONS",
    "SimpleMLP",
    "DeepMLP",
    "SimpleCNN",
    "GatedFFNMLP",
    "NanoGPTBlockMLP",
    "evaluate_activation",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    main()
