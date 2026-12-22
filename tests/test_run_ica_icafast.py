"""run_ica is Seurat's RunICA: its default ICA, PrepDR5's checks and the command log (#270).

scikit-learn's FastICA ran from a random matrix with other tolerances, so the
embeddings agreed with Seurat's at |r| 0.998 to 1.000 only. It now runs as
RunICA's default ``icafast`` runs (identity start, parallel updates, log-cosh,
unit-variance sources, 100 iterations, tol 1e-6, components ordered by the
variance they account for), and the components are R's up to rounding, each up
to its sign. Around it, Seurat 6.0.1's ``PrepDR5`` drops features without
variance and stops without variable features, RunICA stops when asked for more
components than features (R: "Too many components"), and ``RunICA.Seurat``
logs ``RunICA.RNA``.

The embeddings come from tests/data/ica_r_reference.json
(tests/data/make_ica_r_reference.R, Seurat 6.0.1, ica 1.0-3). The other R
values were made by Seurat 6.0.1 on ``_counts()`` below, written to CSV and
run through CreateSeuratObject, NormalizeData, FindVariableFeatures(nfeatures
= 30), ScaleData(features = rownames(o)), then RunICA / RunPCA as each test says.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from test_run_ica_loadings import _object

import truecell as tc

# Seurat 6.0.1 on _counts(): RunICA(o, features = c(VariableFeatures(o), "g0"),
# nics = 5), Embeddings(o[["ica"]])[1:3, 1]. Its sign is LAPACK's.
R_IC1_FIRST_CELLS = [1.085443, 0.04972258, 0.09801981]
R_NO_VARIABLE_FEATURES = ("No variable features, run FindVariableFeatures() or "
                          "provide a vector of features")
# R stops here too, when more components are asked for than features or cells;
# truecell says so in its own words.
TOO_MANY = "independent components cannot be found"
R_NO_VARIANCE = "None of the requested features have any variance"
R_COMMANDS = ["NormalizeData.RNA", "FindVariableFeatures.RNA", "ScaleData.RNA",
              "RunICA.RNA"]


def _r():
    return json.loads((Path(__file__).parent / "data" / "ica_r_reference.json").read_text())


def _counts():
    """60 genes x 80 cells; g0 has no counts, so no variance either."""
    rng = np.random.default_rng(270)
    c = rng.poisson(rng.gamma(1.0, 2.0, 60)[:, None], (60, 80)).astype(float)
    c[0] = 0
    return c


def _small(v5=True, hvf=True):
    o = tc.create_truecell_object(
        sp.csc_matrix(_counts()), feature_names=[f"g{i}" for i in range(60)],
        cell_names=[f"c{i}" for i in range(80)], use_v5=v5)
    tc.normalize_data(o)
    if hvf:
        tc.find_variable_features(o, nfeatures=30)
    tc.scale_data(o, features=[f"g{i}" for i in range(60)])
    return o


def _hvf(o):
    a = o.get_assay()
    return list(getattr(a, "variable_features", None) or a.var_features)


def _same_up_to_sign(ours, theirs):
    sign = np.sign(np.sum(ours * theirs, axis=0))
    np.testing.assert_allclose(ours * sign, theirs, rtol=0,
                               atol=1e-9 * np.abs(theirs).max())


@pytest.mark.parametrize("use_v5", [True, False])
def test_embeddings_are_seurats_up_to_sign(use_v5):
    obj = _object(use_v5)
    tc.run_ica(obj, nics=5)
    R = _r()
    assert list(obj.reductions["ica"].cells()) == R["cells"]
    _same_up_to_sign(np.asarray(obj.reductions["ica"].cell_embeddings),
                     np.column_stack(R["embeddings"]))


def test_rev_ica_is_seurats_up_to_sign():
    obj = _object()
    tc.run_ica(obj, nics=4, rev_ica=True)
    _same_up_to_sign(np.asarray(obj.reductions["ica"].cell_embeddings),
                     np.column_stack(_r()["rev_embeddings"]))


def test_the_seed_changes_nothing_as_in_seurat():
    """icafast starts from diag(nc); R gave identical embeddings for seeds 42 and 7."""
    a, b = _object(), _object()
    tc.run_ica(a, nics=5, seed=42)
    tc.run_ica(b, nics=5, seed=7)
    np.testing.assert_array_equal(a.reductions["ica"].cell_embeddings,
                                  b.reductions["ica"].cell_embeddings)


def test_the_whole_pipeline_meets_seurats_first_component():
    o = _small()
    with pytest.warns(RuntimeWarning, match="zero variance"):
        tc.run_ica(o, features=_hvf(o) + ["g0"], nics=5)
    got = np.asarray(o.reductions["ica"].cell_embeddings)[:3, 0]
    np.testing.assert_allclose(np.abs(got), R_IC1_FIRST_CELLS, rtol=1e-6)


_RUNS = {"ica": lambda o, f: tc.run_ica(o, features=f, nics=5),
         "pca": lambda o, f: tc.run_pca(o, features=f, n_pcs=5)}


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("run", ["ica", "pca"])
def test_a_feature_without_variance_is_dropped_with_a_warning(use_v5, run):
    """Seurat: "g0 in features: FALSE  n = 30" for both RunICA and RunPCA."""
    o = _small(use_v5)
    asked = _hvf(o) + ["g0"]
    with pytest.warns(RuntimeWarning, match="1 features requested have zero variance.*g0"):
        _RUNS[run](o, asked)
    feats = list(o.reductions[run].features())
    assert "g0" not in feats and len(feats) == 30
    assert feats == _hvf(o)


def test_no_feature_with_any_variance_stops():
    o = _small()
    with pytest.raises(ValueError, match=R_NO_VARIANCE):
        tc.run_ica(o, features=["g0"], nics=1)


@pytest.mark.parametrize("nics,extra", [(50, []), (31, ["g0"])])
def test_more_components_than_features_stops(nics, extra):
    """30 features; nics = 50, and nics = 31 with g0 asked for and dropped."""
    o = _small()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match=TOO_MANY):
            tc.run_ica(o, features=_hvf(o) + extra, nics=nics)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("call", [
    lambda o: tc.run_ica(o, nics=5),
    lambda o: tc.run_pca(o, n_pcs=5),
    lambda o: tc.run_spca(o, graph="RNA_snn", npcs=5),
])
def test_no_variable_features_stops(use_v5, call):
    o = _small(use_v5, hvf=False)
    o.graphs["RNA_snn"] = tc.Graph(sp.identity(80, format="csr"),
                                   cell_names=o.cell_names())
    with pytest.raises(ValueError, match=R_NO_VARIABLE_FEATURES.replace("(", r"\(").replace(")", r"\)")):
        call(o)


def test_an_empty_feature_list_stops_too():
    o = _small()
    with pytest.raises(ValueError, match="No variable features"):
        tc.run_ica(o, features=[], nics=5)


def test_the_command_is_logged():
    o = _small()
    tc.run_ica(o, nics=5)
    assert [c.key for c in o.commands] == R_COMMANDS


def test_run_spca_is_logged_too():
    """Seurat's RunSPCA.Seurat ends with LogSeuratCommand."""
    o = _small()
    o.graphs["RNA_snn"] = tc.Graph(sp.identity(80, format="csr"), cell_names=o.cell_names())
    tc.run_spca(o, graph="RNA_snn", npcs=5)
    assert o.commands[-1].key == "RunSPCA.RNA"


def test_running_out_of_iterations_warns():
    """Unconverged, the components can differ from R's, which then moves with
    the last digits of its input."""
    with pytest.warns(RuntimeWarning, match="did not converge in 2 iterations"):
        tc.run_ica(_object(), nics=5, max_iter=2)
