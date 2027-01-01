"""Tests for the CrunchReLU Test Suite (math, gradients, aliases, CLI helpers)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import CrunchReLU as cr  # noqa: E402

VARIANTS = [
    pytest.param(
        cr.CubicCrunchReLU,
        cr.cubic_crunchrelu_numpy,
        cr._cubic_torch,
        "cubic",
        "Cubic CrunchReLU",
        id="cubic",
    ),
    pytest.param(
        cr.QuinticCrunchReLU,
        cr.quintic_crunchrelu_numpy,
        cr._quintic_torch,
        "quintic",
        "Quintic CrunchReLU",
        id="quintic",
    ),
]


@pytest.mark.parametrize("module_cls, np_fn, torch_fn, variant, display", VARIANTS)
@pytest.mark.parametrize(
    "a, b",
    [(0.50, 0.10), (0.0, 0.0), (1.3, 0.45), (-0.4, 0.2), (0.8, -0.3)],
)
def test_module_matches_numpy_reference(module_cls, np_fn, torch_fn, variant, display, a, b):
    x = np.linspace(-3.0, 3.0, 257, dtype=np.float64)

    module = module_cls(init_a=a, init_b=b).double()
    actual = module(torch.from_numpy(x)).detach().numpy()
    # Module parameters start as float32; compare against their stored values.
    expected_module = np_fn(x, module.a.item(), module.b.item())
    np.testing.assert_allclose(actual, expected_module, rtol=1e-12, atol=1e-12)

    # The functional Torch path used by nn.Module.forward must match too.
    expected_fn = np_fn(x, a, b)
    actual_fn = torch_fn(
        torch.from_numpy(x),
        torch.tensor(a, dtype=torch.float64),
        torch.tensor(b, dtype=torch.float64),
    ).detach().numpy()
    np.testing.assert_allclose(actual_fn, expected_fn, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("module_cls, np_fn, torch_fn, variant, display", VARIANTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_finite_over_wide_range(module_cls, np_fn, torch_fn, variant, display, dtype):
    """Forward outputs and backward gradients stay finite on [-100, 100]."""
    module = module_cls(init_a=0.50, init_b=0.10)
    x = torch.linspace(-100.0, 100.0, 4001, dtype=dtype).requires_grad_(True)

    y = module(x)
    assert torch.isfinite(y).all()

    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(module.a.grad).all()
    assert torch.isfinite(module.b.grad).all()


@pytest.mark.parametrize("module_cls, np_fn, torch_fn, variant, display", VARIANTS)
def test_gradcheck_float64(module_cls, np_fn, torch_fn, variant, display):
    """Analytical gradients match numerical gradients for x, a and b."""
    x = torch.linspace(-2.5, 2.5, 17, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.23, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(lambda xx, aa, bb: torch_fn(xx, aa, bb), (x, a, b))

    # nn.Module parameters receive gradients matching the functional helper.
    module = module_cls(init_a=0.37, init_b=0.23).double()
    xs = torch.linspace(-2.5, 2.5, 17, dtype=torch.float64)
    weights = torch.linspace(0.2, 1.8, 17, dtype=torch.float64)
    (module(xs) * weights).sum().backward()

    # Use the module's stored float64 parameter values for an exact reference.
    expected_a = torch.tensor(module.a.item(), dtype=torch.float64, requires_grad=True)
    expected_b = torch.tensor(module.b.item(), dtype=torch.float64, requires_grad=True)
    (torch_fn(xs, expected_a, expected_b) * weights).sum().backward()

    assert torch.allclose(module.a.grad, expected_a.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(module.b.grad, expected_b.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("module_cls, np_fn, torch_fn, variant, display", VARIANTS)
def test_derivative_numpy_matches_autograd(module_cls, np_fn, torch_fn, variant, display):
    a_val, b_val = 0.37, 0.12
    xs = torch.tensor(
        [-2.5, -1.3, -0.7, -0.2, 0.0, 0.3, 0.7, 1.3, 2.5],
        dtype=torch.float64,
        requires_grad=True,
    )
    a = torch.tensor(a_val, dtype=torch.float64)
    b = torch.tensor(b_val, dtype=torch.float64)

    torch_fn(xs, a, b).sum().backward()

    expected = cr.derivative_numpy(xs.detach().numpy(), display, a_val, b_val)
    np.testing.assert_allclose(xs.grad.detach().numpy(), expected, rtol=1e-12, atol=1e-12)


def test_boundary_values_and_continuity():
    a, b = 0.42, 0.15
    eps = 1e-9
    probes = np.array([-1.0 - eps, -1.0, -1.0 + eps, 1.0 - eps, 1.0, 1.0 + eps])

    for np_fn in (cr.cubic_crunchrelu_numpy, cr.quintic_crunchrelu_numpy):
        y = np_fn(probes, a, b)
        # continuity at -1 and +1
        assert abs(y[0] - y[1]) < 1e-6
        assert abs(y[1] - y[2]) < 1e-6
        assert abs(y[3] - y[4]) < 1e-6
        assert abs(y[4] - y[5]) < 1e-6
        # f(1) = 1 and f(x) = x above 1
        assert y[4] == pytest.approx(1.0)
        assert y[5] == pytest.approx(1.0 + eps)

    # Both variants are C1 at the joins: f'(-1) = b, f'(1) = 1, f'(0) = a.
    for display in ("Cubic CrunchReLU", "Quintic CrunchReLU"):
        d = cr.derivative_numpy(probes, display, a, b)
        assert d[0] == pytest.approx(b)
        assert d[1] == pytest.approx(b)
        assert d[2] == pytest.approx(b)
        assert d[3] == pytest.approx(1.0)
        assert d[4] == pytest.approx(1.0)
        assert d[5] == pytest.approx(1.0)
        assert cr.derivative_numpy(0.0, display, a, b) == pytest.approx(a)

    # Quintic is C2: P''(-1) = P''(1) = 0 (the linear tails have zero
    # curvature). Estimate P'' at the joins as the one-sided slope of the
    # analytic first derivative; the O(h) truncation error is negligible.
    h = 1e-5
    d = cr.derivative_numpy(
        np.array([-1.0, -1.0 + h, 1.0 - h, 1.0]),
        "Quintic CrunchReLU",
        a,
        b,
    )
    second_left_join = (d[1] - d[0]) / h
    second_right_join = (d[3] - d[2]) / h
    assert second_left_join == pytest.approx(0.0, abs=1e-4)
    assert second_right_join == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("a, b", [(0.0, 0.0), (0.5, 0.1), (-0.4, 0.7), (1.3, 0.45)])
def test_polynomial_boundary_conditions(a, b):
    """Directly check the defining constraints P(1)=1, P'(1)=1, P'(-1)=b."""
    for display in ("Cubic CrunchReLU", "Quintic CrunchReLU"):
        x = np.array([-1.0, 0.0, 1.0])
        f = cr.activation_numpy(x, display, a, b)
        d = cr.derivative_numpy(x, display, a, b)
        assert f[2] == pytest.approx(1.0, abs=1e-12)
        assert d[2] == pytest.approx(1.0, abs=1e-12)
        assert d[0] == pytest.approx(b, abs=1e-12)
        assert d[1] == pytest.approx(a, abs=1e-12)


def test_legacy_class_and_function_aliases_warn():
    x = np.linspace(-2.0, 2.0, 9)

    with pytest.warns(DeprecationWarning, match="renamed to CrunchReLU"):
        legacy_cubic = cr.CubicPolyReLU(init_a=0.4, init_b=0.1, trainable_a=False)
    with pytest.warns(DeprecationWarning, match="QuinticCrunchReLU"):
        legacy_quintic = cr.QuinticPolyReLU(init_a=0.4, init_b=0.1)
    assert isinstance(legacy_cubic, cr.CubicCrunchReLU)
    assert isinstance(legacy_quintic, cr.QuinticCrunchReLU)

    expected = cr.cubic_crunchrelu_numpy(x, 0.4, 0.1)
    with pytest.warns(DeprecationWarning, match="cubic_crunchrelu_numpy"):
        np.testing.assert_allclose(cr.cubic_polyrelu_numpy(x, 0.4, 0.1), expected)

    expected = cr.quintic_crunchrelu_numpy(x, 0.4, 0.1)
    with pytest.warns(DeprecationWarning, match="quintic_crunchrelu_numpy"):
        np.testing.assert_allclose(cr.quintic_polyrelu_numpy(x, 0.4, 0.1), expected)

    with pytest.warns(DeprecationWarning, match="Cubic CrunchReLU"):
        np.testing.assert_allclose(
            cr.activation_numpy(x, "Cubic PolyReLU", 0.4, 0.1),
            cr.activation_numpy(x, "Cubic CrunchReLU", 0.4, 0.1),
        )
    with pytest.warns(DeprecationWarning, match="Quintic CrunchReLU"):
        np.testing.assert_allclose(
            cr.derivative_numpy(x, "Quintic PolyReLU", 0.4, 0.1),
            cr.derivative_numpy(x, "Quintic CrunchReLU", 0.4, 0.1),
        )


def test_polyrelu_module_shim_warns_and_reexports():
    sys.modules.pop("PolyReLU", None)
    with pytest.warns(DeprecationWarning, match="renamed to CrunchReLU"):
        shim = importlib.import_module("PolyReLU")
    assert shim.CubicCrunchReLU is cr.CubicCrunchReLU
    assert shim.QuinticCrunchReLU is cr.QuinticCrunchReLU
    assert shim.main is cr.main
    sys.modules.pop("PolyReLU", None)


def test_activation_math_for_baselines():
    x = np.linspace(-4.0, 4.0, 101)
    for name, fn, dfn in [
        ("ReLU", lambda t: np.maximum(0.0, t), lambda t: np.where(t > 0.0, 1.0, 0.0)),
        ("LeakyReLU", lambda t: np.where(t >= 0.0, t, 0.01 * t), lambda t: np.where(t >= 0.0, 1.0, 0.01)),
        ("ELU", lambda t: np.where(t >= 0.0, t, np.expm1(t)), lambda t: np.where(t >= 0.0, 1.0, np.exp(t))),
        ("SiLU", lambda t: t / (1.0 + np.exp(-t)), lambda t: (1.0 / (1.0 + np.exp(-t))) * (1.0 + t * (1.0 - 1.0 / (1.0 + np.exp(-t))))),
        ("GELU", cr._gelu_numpy, cr._gelu_derivative_numpy),
    ]:
        np.testing.assert_allclose(cr.activation_numpy(x, name), fn(x), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cr.derivative_numpy(x, name), dfn(x), rtol=1e-10, atol=1e-10)


def test_plotter_writes_curves_and_legacy_names(tmp_path):
    plotter = cr.ActivationPlotter(str(tmp_path))
    path = plotter.plot_activation_curve("Cubic CrunchReLU", "SimpleMLP", a=0.4, b=0.1)
    assert Path(path).is_file()
    assert "crunchrelu" in Path(path).name

    with pytest.warns(DeprecationWarning, match="plot_learned_crunchrelu_curves"):
        path = plotter.plot_learned_polyrelu_curves(
            {"Layer 1": {"a": 0.4, "b": 0.1}},
            "cubic",
            "SimpleMLP",
        )
    assert Path(path).is_file()
    assert "crunchrelu_learned_curves" in Path(path).name


def test_parse_baseline_keys():
    assert cr._parse_baseline_keys("4, 2") == ["silu", "gelu"]
    assert cr._parse_baseline_keys("silu,gelu") == ["silu", "gelu"]
    assert cr._parse_baseline_keys("6") == list(cr.BASELINE_OPTIONS)
    assert cr._parse_baseline_keys("all") == list(cr.BASELINE_OPTIONS)
    assert cr._parse_baseline_keys("0") == []
    assert cr._parse_baseline_keys("none") == []
    assert cr._parse_baseline_keys("swish, relu, swish") == ["silu", "relu"]
    with pytest.raises(ValueError):
        cr._parse_baseline_keys("bogus")


def test_models_accept_crunchrelu_factory():
    x = torch.randn(4, 1, 28, 28)
    for model_cls in (cr.SimpleMLP, cr.DeepMLP, cr.SimpleCNN, cr.GatedFFNMLP):
        model = model_cls(
            lambda: cr.CubicCrunchReLU(init_a=0.3, init_b=0.05)
        )
        y = model(x)
        assert y.shape == (4, 10)
        assert torch.isfinite(y).all()
    assert cr.NanoGPTBlockMLP is cr.GatedFFNMLP
