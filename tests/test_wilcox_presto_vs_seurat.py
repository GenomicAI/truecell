"""The Wilcoxon test follows presto, which Seurat 6.0.1 runs it through (#236).

presto ranks each gene's values as C++ ``float``, so doubles that round to the
same single-precision value tie, and its tie correction leaves out the group of
tied values at the top of the ranking. Base R's ``wilcox.test``, which truecell
followed before, does neither. On the transfer bundle that put truecell up to
0.36 % from Seurat on log-normalised data and 5e-5 on counts;
``tests/test_markers_fold_change_vs_seurat.py`` now holds every Wilcoxon run to
1e-11.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from truecell.markers import _presto_wilcox_pvalue

A = float.fromhex("0x1.2666666666666p+1")     # 2.3
B = float.fromhex("0x1.2666666666668p+1")     # 2.3 + 2 ulp: the same float as A

# Group 1 is the first six cells, group 2 the other eight. The R values, printed
# with sprintf("%a"), come from presto 1.0.0 (R 4.6.1) and base R:
#   x <- rbind(top_ties = c(0, 0, 1, 2, 3, 3, 0, 1, 1, 2, 3, 3, 3, 3),
#              near = c(a, b, 1, 0, 3, a, b, 1, 0.5, 0, 0, 2, 4, 1.5))
#   y <- factor(rep(c("g1", "g2"), c(6, 8)))
#   presto::wilcoxauc(Matrix(x, sparse = TRUE), y)          # pval, group g1
#   wilcox.test(x[g, 1:6], x[g, 7:14])$p.value
CASES = {
    # six 3s tie at the top: presto's variance leaves that group out
    "top_ties": ([0, 0, 1, 2, 3, 3, 0, 1, 1, 2, 3, 3, 3, 3],
                 "0x1.07617ce856c3dp-1", "0x1.1dc067a963506p-1"),
    # A and B differ in double but tie as floats
    "near": ([A, B, 1, 0, 3, A, B, 1, 0.5, 0, 0, 2, 4, 1.5],
             "0x1.92eb6fb993641p-2", "0x1.db57e409e386cp-2"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_wilcoxon_p_value_is_prestos(case):
    values, presto, wilcox_test = CASES[case]
    x = np.asarray(values, dtype=float)
    p = _presto_wilcox_pvalue(x[:6], x[6:])
    np.testing.assert_allclose(p, float.fromhex(presto), rtol=1e-14)
    assert abs(p / float.fromhex(wilcox_test) - 1) > 0.05     # not wilcox.test's


def test_identical_values_give_one():
    assert _presto_wilcox_pvalue(np.full(5, 2.0), np.full(4, 2.0)) == 1.0


def test_large_groups_keep_every_digit_of_the_rank_sum():
    """scipy >= 1.18 ranks float32 values in float32, where whole numbers run out at 2^24
    (16.8 million): 6,000 cells a side already pass it. Against the same formula in exact
    arithmetic."""
    rng = np.random.default_rng(1)
    n1 = n2 = 6000
    x = np.concatenate([rng.poisson(1.0, n1), rng.poisson(1.25, n2)]).astype(float)
    n, sizes = n1 + n2, np.bincount(x.astype(int)).tolist()
    below = np.concatenate([[0], np.cumsum(sizes)[:-1]]).tolist()
    rank = [b + Fraction(t + 1, 2) for b, t in zip(below, sizes)]       # each value's mean rank
    in_1 = np.bincount(x[:n1].astype(int), minlength=len(sizes)).tolist()
    rank_sum = sum(k * r for k, r in zip(in_1, rank))
    assert rank_sum > 2 ** 24 and float(np.float32(rank_sum)) != rank_sum
    z = abs(rank_sum - Fraction(n1 * (n1 + 1), 2) - Fraction(n1 * n2, 2)) - Fraction(1, 2)
    ties = sum(t ** 3 - t for t in sizes[:-1])                          # all but the top value's
    variance = Fraction(n1 * n2, 12) * (n ** 3 - n - ties) / (n ** 2 - n)
    exact = math.erfc(math.sqrt(z * z / variance / 2))
    assert 0 < exact < 1e-20
    assert _presto_wilcox_pvalue(x[:n1], x[n1:]) == pytest.approx(exact, rel=1e-11, abs=0)
