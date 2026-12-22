"""p-values below the smallest normal double, 2.2e-308, are R's and not 0 (#403).

The expected values are R 4.6.1's ``2 * pnorm(-z)``, ``pchisq(x, df, lower = FALSE)``
and ``2 * pt(-t, df)``.
"""
import numpy as np
import pytest

from truecell._tails import chi2_upper, normal_two_sided, t_two_sided
from truecell.markers import _presto_wilcox_pvalue, _welch_df

SUBNORMAL = 5e-324


def _close(got, expected):
    assert abs(got - expected) <= 1e-12 * expected + 4 * SUBNORMAL
    assert got > 0


@pytest.mark.parametrize("z, expected", [
    (5, 5.7330314375838782e-07), (37, 1.1451142445049154e-299),
    (37.6, 2.1496224991740886e-309), (38, 5.770856702007929e-316),
    (38.4, 1.284570679187241e-322)])
def test_normal(z, expected):
    _close(normal_two_sided(z), expected)
    _close(normal_two_sided(np.array([-z, z]))[0], expected)


@pytest.mark.parametrize("df, x, expected", [
    (1, 10, 0.001565402258002551), (1, 1410, 1.4106305896013378e-308),
    (1, 1440, 4.2700284995729514e-315), (1, 1480, 9.8813129168249309e-324),
    (3, 10, 0.018566135463043233), (3, 1410, 1.9918083986810234e-305),
    (3, 1440, 6.1573751843156273e-312), (3, 1480, 1.286546941770606e-320)])
def test_chi_squared(df, x, expected):
    _close(chi2_upper(x, df), expected)
    _close(chi2_upper(np.array([1.0, x]), df)[1], expected)


@pytest.mark.parametrize("t, df, expected", [
    (10, 2600, 3.9656664643118692e-23), (60, 900.7, 6.5072388201145983e-317)])
def test_t(t, df, expected):
    assert t_two_sided(-t, df) == pytest.approx(expected, rel=1e-6, abs=0)


def test_a_tail_too_small_for_any_double_is_still_0():
    assert normal_two_sided(50) == 0
    assert chi2_upper(5000, 1) == 0
    assert t_two_sided(np.inf, 10) == 0


def test_wilcoxon_on_groups_as_far_apart_as_can_be():
    """1,000 cells against 1,000 with no overlap, z = 38.7: R gives a number, SciPy 0."""
    a, b = np.arange(1000.0) + 5000, np.arange(955.0)
    assert 0 < _presto_wilcox_pvalue(a, b) < 1e-300


def test_welch_degrees_of_freedom_are_scipys():
    from scipy.stats import ttest_ind

    rng = np.random.default_rng(0)
    a, b = rng.normal(size=30), rng.normal(size=50) * 3
    assert _welch_df(a, b) == pytest.approx(ttest_ind(a, b, equal_var=False).df, rel=1e-12)
