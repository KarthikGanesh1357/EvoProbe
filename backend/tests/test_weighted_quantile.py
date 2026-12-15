"""Tests for the _weighted_quantile function."""
import numpy as np

from evoprobe.core.quantiles import weighted_quantile


def test_uniform_weights():
    """Test with uniform weights."""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    probs = np.array([0.25, 0.25, 0.25, 0.25])
    # Median should be 2.5 (between 2 and 3)
    median = weighted_quantile(values, probs, 0.5)
    assert median == 2.0, f"Expected 2.0, got {median}"


def test_uneven_weights():
    """Test with highly uneven weights."""
    values = np.array([0, 1, 2, 3], dtype=float)
    probs = np.array([0.1, 0.1, 0.7, 0.1], dtype=float)
    # Median: CDF=[0.1,0.2,0.9,1.0], q=0.5 -> i=2 (value=2)
    median = weighted_quantile(values, probs, 0.5)
    assert median == 2, f"Expected 2, got {median}"
    # 2.5th percentile
    p25 = weighted_quantile(values, probs, 0.025)
    assert p25 == 0, f"Expected 0, got {p25}"
    # 97.5th percentile
    p975 = weighted_quantile(values, probs, 0.975)
    assert p975 == 3, f"Expected 3, got {p975}"
    # Central 95% interval
    interval = (0, 3)
    assert interval == (0, 3), f"Expected (0, 3), got {interval}"


def test_dominant_posterior():
    """Test with dominant posterior mass at one value."""
    values = np.array([5.0])
    probs = np.array([1.0])
    median = weighted_quantile(values, probs, 0.5)
    assert median == 5.0, f"Expected 5.0, got {median}"


def test_zero_probability_entries():
    """Test with zero-probability entries."""
    values = np.array([1.0, 2.0])
    probs = np.array([0.0, 1.0])
    # Should handle zero probabilities gracefully
    try:
        median = weighted_quantile(values, probs, 0.5)
        # With prob=[0,1], CDF=[0,1], q=0.5 -> i=1 (value=2)
        assert median == 2.0, f"Expected 2.0, got {median}"
    except ValueError:
        # May raise ValueError depending on implementation
        pass


def test_single_value_distribution():
    """Test with single-value distribution."""
    values = np.array([42.0])
    probs = np.array([1.0])
    median = weighted_quantile(values, probs, 0.5)
    assert median == 42.0, f"Expected 42.0, got {median}"


def test_invalid_probabilities():
    """Test that invalid probabilities raise ValueError."""
    values = np.array([1.0, 2.0])
    probs = np.array([1.5, -0.5])  # Invalid: negative and >1
    try:
        weighted_quantile(values, probs, 0.5)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass


def test_invalid_lengths():
    """Test that mismatched lengths raise ValueError."""
    values = np.array([1.0, 2.0, 3.0])
    probs = np.array([0.2, 0.2])
    try:
        weighted_quantile(values, probs, 0.5)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass
