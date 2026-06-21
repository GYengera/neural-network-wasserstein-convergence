"""Test closed-form ReLU expectation against Monte Carlo."""

from __future__ import annotations

import numpy as np

from clt_sim.kernels.recursive_kernel import (
    _gaussian_pair_expectation,
    _relu_expectation_closed_form,
)
from clt_sim.networks.common import ACTIVATIONS


def test_relu_closed_form_matches_mc() -> None:
    """Verify closed-form ReLU expectation matches Monte Carlo with high precision."""
    rng = np.random.default_rng(42)
    
    # Test several covariance configurations
    test_cases = [
        (1.0, 1.0, 0.0),    # independent
        (1.0, 1.0, 0.5),    # moderate correlation
        (1.0, 1.0, 0.9),    # high correlation
        (2.0, 3.0, 1.5),    # different variances
        (0.5, 0.8, 0.2),    # small variances
    ]
    
    relu = ACTIVATIONS["relu"]
    
    for var_x, var_y, cov_xy in test_cases:
        # Closed-form result
        closed_form = _relu_expectation_closed_form(
            var_x=var_x, var_y=var_y, cov_xy=cov_xy
        )
        
        # Monte Carlo result with many samples
        z1 = rng.normal(size=100_000)
        z2 = rng.normal(size=100_000)
        mc_result = _gaussian_pair_expectation(
            var_x=var_x,
            var_y=var_y,
            cov_xy=cov_xy,
            activation=relu,
            z1=z1,
            z2=z2,
        )
        
        # Should match within MC error
        rel_error = abs(closed_form - mc_result) / (abs(closed_form) + 1e-10)
        assert rel_error < 0.01, (
            f"Closed-form {closed_form:.6f} vs MC {mc_result:.6f} "
            f"(rel error {rel_error:.4f}) for K=[{var_x}, {cov_xy}; {cov_xy}, {var_y}]"
        )


def test_relu_closed_form_zero_variance() -> None:
    """Edge case: zero variance should give zero expectation."""
    result = _relu_expectation_closed_form(var_x=0.0, var_y=1.0, cov_xy=0.0)
    assert result == 0.0
    
    result = _relu_expectation_closed_form(var_x=1.0, var_y=0.0, cov_xy=0.0)
    assert result == 0.0


def test_relu_closed_form_perfect_correlation() -> None:
    """Edge case: perfect correlation ρ=1."""
    # When ρ=1, we have v = u, so E[ReLU(u) * ReLU(v)] = E[ReLU(u)^2]
    var_x = 1.0
    var_y = 1.0
    cov_xy = 1.0  # ρ = 1
    
    result = _relu_expectation_closed_form(var_x=var_x, var_y=var_y, cov_xy=cov_xy)
    
    # For u ~ N(0, 1), E[ReLU(u)^2] = E[max(0, u)^2] = 1/2 (half the variance)
    expected = 0.5
    assert abs(result - expected) < 0.01, f"Expected {expected:.4f}, got {result:.4f}"
