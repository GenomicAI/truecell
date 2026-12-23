"""The donor-level DESeq2 test with 2 against 2 and 2 against 3 donors.

DESeq2 estimates the variance of its dispersion prior in another way when three or
fewer residual degrees of freedom are left. pydeseq2 does not: it gave the floor, 0.25,
or 0.38 for the 0.60 and 0.77 of the two matrices in `tests/data/r_deseq2_few_samples_reference.json`,
which `make_deseq2_few_samples_reference.R` writes with DESeq2 1.52.0.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydeseq2")

from truecell import _deseq2
from truecell.markers import _benjamini_hochberg

REF = json.loads((Path(__file__).parent / "data" / "r_deseq2_few_samples_reference.json").read_text())


@pytest.mark.parametrize("dof", [1, 2, 3])
@pytest.mark.parametrize("variance", [0.6, 1.2])
def test_the_prior_variance_behind_simulated_dispersions_is_found(dof, variance):
    rng = np.random.default_rng(dof)
    residuals = np.log(rng.chisquare(dof, 8000) / dof) + rng.normal(0, np.sqrt(variance), 8000)
    assert _deseq2.few_sample_prior_variance(residuals, dof) == pytest.approx(variance, rel=0.25)


def test_the_prior_variance_has_deseq2s_floor():
    residuals = np.log(np.random.default_rng(0).chisquare(3, 5000) / 3)      # sampling error alone
    assert _deseq2.few_sample_prior_variance(residuals, 3) == 0.25


@pytest.mark.parametrize("design", ["two_two", "two_three"])
def test_few_donors_follow_deseq2(design):
    ref = REF[design]
    group1 = np.array(ref["groups"]) == "A"
    counts = pd.DataFrame(np.array(ref["counts"]).T, index=[f"s{i}" for i in range(len(group1))])
    dds, stats = _deseq2.fit(counts, group1)

    assert dds.uns["prior_disp_var"] == pytest.approx(ref["disp_prior_var"], rel=0.1)
    gap = np.log(dds.var["dispersions"].to_numpy(dtype=float)) - np.log(ref["dispersion"])
    assert np.median(np.abs(gap)) < 0.03                                     # it was 0.15
    p, reference = stats.p_values.to_numpy(dtype=float), np.array(ref["pvalue"], dtype=float)
    called, theirs = _benjamini_hochberg(p) < 0.05, _benjamini_hochberg(reference) < 0.05
    assert (called & theirs).sum() >= 0.95 * (called | theirs).sum()
