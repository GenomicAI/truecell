"""R's interpolating loess surface, against stats::loess itself.

vst's ``variance.expected`` is ``10^loess(log10(variance) ~ log10(mean))$fitted``.
R's default surface fits at the vertices of a kd-tree and interpolates between
them, so a direct fit at every point agrees only at the vertices.
`_loess_interpolate` ports the kd-tree, the vertex fits and the Hermite
interpolation; these cases come from ``tests/data/make_loess_reference.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from truecell.preprocessing import _loess_interpolate, _loess_kd_vertices

REF = json.loads((Path(__file__).parent / "data" / "r_loess_reference.json").read_text())
CASES = {case["name"]: case for case in REF["cases"]}


def _hex(values) -> np.ndarray:
    return np.array([float.fromhex(v) for v in values])


def _case(name):
    case = CASES[name]
    return _hex(case["x"]), _hex(case["y"]), _hex(case["fitted"]), case


#: Measured worst case over these inputs is 1.4e-14 absolute; the fitted values
#: are O(1) and cross zero, so the check is absolute.
ATOL = 1e-12


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.filterwarnings("ignore:loess. zero-width neighbourhood:RuntimeWarning")
def test_fitted_values_match_r(name):
    x, y, want, case = _case(name)
    got = _loess_interpolate(x, y, span=case["span"], cell=case["cell"])
    np.testing.assert_allclose(got, want, rtol=0, atol=ATOL)


def test_a_zero_width_neighbourhood_is_nan_with_a_warning_like_rs():
    """At tied_median's vertex 0.25 more than nf points have distance 0, so
    rho = 0. R warns and returns NaN for both cells that vertex bounds -- 254
    of 400 points here -- rather than stopping; so does the port."""
    x, y, want, _ = _case("tied_median")
    with pytest.warns(RuntimeWarning, match="zero-width neighbourhood"):
        got = _loess_interpolate(x, y, span=0.3)
    assert np.isnan(want).sum() == 254
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))


@pytest.mark.parametrize("name", sorted(CASES))
def test_kd_tree_has_rs_vertex_count(name):
    """The vertex count is R's ``fit$kd$parameter["nv"]``: a tree cut in the
    wrong place can still fit well, but not with the same vertices."""
    x, _, _, case = _case(name)
    vert = _loess_kd_vertices(np.sort(x), case["span"], case["cell"])
    assert len(vert) == case["nv"]


def test_breaking_ties_moves_the_fit_exactly_as_it_moves_rs():
    """A 1e-15 nudge that breaks every tie moves R's own fit by ~3e-3: the
    median cuts land in different gaps, so the vertices move. That is R's
    behaviour, not noise, and the port has to reproduce it rather than smooth
    it away. Both fits match R; the movement is real."""
    x, y, r_tied, _ = _case("ties")
    nudged, _, r_nudged, _ = _case("ties_nudged")
    moved = np.max(np.abs(r_tied - r_nudged))
    assert moved > 1e-4, "the nudge must move R's fit for this to test anything"
    got_tied = _loess_interpolate(x, y, span=0.3)
    got_nudged = _loess_interpolate(nudged, y, span=0.3)
    np.testing.assert_allclose(got_nudged - got_tied, r_nudged - r_tied, rtol=0, atol=ATOL)


def test_memory_cap_case_reaches_rs_limit():
    """cell = 0.02 drives fc to 1, so only R's ncmax = max(200, n) stops the tree."""
    x, _, _, case = _case("memory_cap")
    assert int(np.floor(len(x) * case["span"] * case["cell"])) == 1
    assert case["nv"] < len(np.unique(x)), "the cap, not fc, must be what stopped it"


def test_a_point_on_a_vertex_takes_the_vertex_value():
    """ehg138 sends z <= xi to the lower cell, where h = 1 gives the vertex
    value exactly; both neighbouring cells agree there, so either side works,
    but no point may fall outside every cell."""
    x, y, want, _ = _case("ties")
    vert = _loess_kd_vertices(np.sort(x), 0.3, 0.2)
    on_vertex = np.isin(x, vert)
    assert on_vertex.any(), "ties case must put data points on vertices"
    got = _loess_interpolate(x, y, span=0.3)
    np.testing.assert_allclose(got[on_vertex], want[on_vertex], rtol=0, atol=ATOL)


def test_too_small_a_span_is_refused():
    x = np.arange(20.0)
    with pytest.raises(ValueError):
        _loess_interpolate(x, x, span=0.1)   # nf = 2: no room for a quadratic
