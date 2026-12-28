"""End-to-end tutorial runs.

**These do not run in CI, and are not meant to be mistaken for coverage.** They
need the cached datasets (~200 MB under ``~/.truecell_data``) and take minutes, so
they are gated behind an explicit opt-in:

    TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py -v

The gate is an env var rather than a bare "skip if the data is missing" check on
purpose. A test that silently skips wherever the data happens to be absent reads
as green in CI while proving nothing — which is the failure mode that let
``pbmc3k_tutorial.py`` ship broken in the first place. Requiring the opt-in means
a skip here always means "nobody asked for this", never "this passed".

What they cover that ``test_tutorial_marker_tables.py`` cannot: the actual script
path, top to bottom, against real data. The pandas 3 regression lived in the
middle of ``run_tutorial()`` — importable helpers and unit fixtures would not
have reached it. Worth running before cutting a release.
"""
import ast
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.path.expanduser("~/.truecell_data"))

OPT_IN = os.environ.get("TRUECELL_TUTORIAL_SMOKE") == "1"

# script -> the dataset directory it needs cached
TUTORIALS = [
    ("pbmc3k_tutorial.py", "pbmc3k"),
    ("pbmc8k_subclustering_tutorial.py", "pbmc8k"),
    ("cbmc_citeseq_tutorial.py", "cbmc"),
    ("pbmc3k_sctransform_tutorial.py", "pbmc3k"),
    ("pbmc_hashing_tutorial.py", "pbmc_hashing"),
    ("thp1_mixscape_tutorial.py", "thp1_eccite"),
    ("ifnb_integration_tutorial.py", "ifnb"),
    ("panc8_reference_mapping_tutorial.py", "panc8"),
    ("ifnb_sct_integration_tutorial.py", "ifnb"),
    ("panc8_sct_reference_tutorial.py", "panc8"),
    ("thp1_cellcycle_tutorial.py", "thp1_eccite"),
    ("pbmc3k_dimreduc_tutorial.py", "pbmc3k"),
    ("ifnb_sketch_tutorial.py", "ifnb"),
    ("pbmc3k_objects_tutorial.py", "pbmc3k"),
    ("xenium_svf_tutorial.py", "xenium_mouse_brain"),
    ("pbmc3k_de_tutorial.py", "pbmc3k"),
    ("lazy_bpcells_tutorial.py", "pbmc3k"),
    ("visium_tutorial.py", "visium_mouse_brain"),
]

pytestmark = pytest.mark.skipif(
    not OPT_IN,
    reason="set TRUECELL_TUTORIAL_SMOKE=1 to run the tutorials end-to-end "
           "(needs ~200MB of cached datasets, takes minutes)",
)


@pytest.mark.parametrize("script,dataset", TUTORIALS)
def test_tutorial_runs_to_completion(script, dataset):
    """The script exits 0 and reaches its final section.

    Deliberately asserts on the exit code and the tail of stdout rather than on
    any number the tutorial prints: cluster counts and marker rankings are
    library-version dependent (see the R-comparison notes), and pinning them here
    would turn a dependency bump into a test failure that says nothing about the
    tutorial. What this pins is that the script *runs*.
    """
    if not (DATA_ROOT / dataset).is_dir():
        pytest.skip(f"dataset {dataset!r} not cached under {DATA_ROOT}")

    proc = subprocess.run(
        [sys.executable, f"tutorials/{script}"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, (
        f"tutorials/{script} exited {proc.returncode}\n"
        f"--- last 40 lines of stdout ---\n{os.linesep.join(proc.stdout.splitlines()[-40:])}\n"
        f"--- stderr ---\n{proc.stderr[-3000:]}"
    )
    assert proc.stdout.strip(), f"tutorials/{script} produced no output"


@pytest.mark.filterwarnings("ignore")
def test_the_guided_tour_runs_on_pbmc3k(monkeypatch):
    """Every code cell of the notebook, in order. IPython is not needed: the tour only
    asks it to display its figures."""
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")
    import matplotlib
    matplotlib.use("Agg")
    ipython, display = types.ModuleType("IPython"), types.ModuleType("IPython.display")
    display.display = lambda figure: None
    ipython.get_ipython = lambda: None      # matplotlib asks both when it opens a figure
    ipython.version_info = (9, 0, 0)
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display)

    notebook = REPO_ROOT / "tutorials" / "truecell_guided_tour.ipynb"
    names = {}
    try:
        for number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            if cell["cell_type"] == "code":
                code = "\n".join(line for line in "".join(cell["source"]).splitlines()
                                 if not line.startswith("%"))
                exec(compile(ast.parse(code), f"<guided tour, cell {number}>", "exec"), names)  # noqa: S102
    finally:
        sys.modules["matplotlib.pyplot"].close("all")


def test_ifnb_rpca_matches_seurat_batch_mixing():
    """Bug 2 regression, on real data: RPCA must actually integrate ifnb.

    Before the reciprocal-PCA fix, truecell RPCA reached batch-mixing entropy 0.22
    on ifnb against Seurat's 0.91 — it barely mixed the CTRL/STIM batches and
    recovered cell type *below* the uncorrected baseline. The fix (Seurat's
    per-object scaling + the stacked-embedding SD/L2 normalisation) lifts it to
    ~0.87. This is the only test that reproduces the *emergent* under-integration:
    it needs the real dataset's many overlapping cell types and pervasive IFN
    response, which no synthetic fixture stands in for (both were checked and the
    pre-fix code integrated them fine). Asserts RPCA clears a floor the pre-fix
    code could not, that CCA (the working baseline) stays high, and that RPCA now
    recovers cell type better than doing nothing.
    """
    if not (DATA_ROOT / "ifnb").is_dir():
        pytest.skip("dataset 'ifnb' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.ifnb_integration_tutorial import run_full

    _, summary = run_full(methods=("cca", "rpca"), do_umap=False, verbose=False)
    board = summary["scoreboard"].set_index("method")
    assert board.loc["rpca", "batch_entropy"] >= 0.7            # pre-fix was 0.22
    assert board.loc["cca", "batch_entropy"] >= 0.95            # baseline holds
    assert (board.loc["rpca", "ari_celltype"]
            > board.loc["uncorrected (PCA)", "ari_celltype"])   # pre-fix was below


def test_panc8_reference_mapping_recovers_celltype():
    """Reference mapping on real data: label transfer must recover the query's types.

    On panc8, transferring ``celltype`` from the CEL-seq2 reference to the
    SMART-seq2 query reaches ~0.98 accuracy against ground truth (Seurat ~0.99),
    with the abundant cell types recovered near-perfectly and high-confidence
    calls. Asserts the transfer clears a high floor, that it found a healthy
    anchor set, and that the mean prediction score stays high — the observable
    signatures a broken projection or anchor step would sink.
    """
    if not (DATA_ROOT / "panc8").is_dir():
        pytest.skip("dataset 'panc8' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.panc8_reference_mapping_tutorial import run_full

    _ref, _query, anchors, _pred, summary = run_full(do_umap=False, verbose=False)
    assert summary["accuracy"] >= 0.9                        # observed 0.985
    assert len(anchors.anchors) > 500                        # observed ~3550
    assert summary["scoreboard"]["mean_score"].iloc[0] >= 0.9


def test_thp1_cellcycle_recovers_phases():
    """Cell-cycle scoring on real data: THP-1 must show real S/G2M populations.

    THP-1 is a proliferating line, so cell_cycle_scoring should place a
    substantial minority of cells in S and G2/M — not collapse everything to G1
    (which a broken module score, e.g. all-zero, would do since G1 is the
    both-scores-below-0 default). Also checks agreement with Papalexi's published
    phase, a signal that the scoring is producing sensible values. Observed:
    G1 0.71 / S 0.16 / G2M 0.13, published concordance 0.86.
    """
    if not (DATA_ROOT / "thp1_eccite").is_dir():
        pytest.skip("dataset 'thp1_eccite' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.thp1_cellcycle_tutorial import run_full

    _obj, summary = run_full(verbose=False)
    dist = summary["phase_distribution"].set_index("phase")
    assert dist.loc["S", "fraction"] >= 0.08            # observed 0.16
    assert dist.loc["G2M", "fraction"] >= 0.06          # observed 0.13
    assert dist.loc["G1", "fraction"] <= 0.90           # not collapsed to all-G1
    assert summary["published_concordance"] >= 0.75     # observed 0.86


def test_pbmc3k_dimreduc_extras_hold_up():
    """JackStraw / ICA / t-SNE on real data: the observable signatures must survive.

    Deliberately *not* an assertion on ``score_jackstraw``'s per-PC scores. On
    real data those saturate at 0.0 for every PC — the finding this tutorial
    reports — and pinning the current behaviour here would cement the defect
    into the suite, which is exactly how the CLR and SCT bugs stayed green for
    so long. What is asserted instead holds both before and after any fix: the
    per-feature p-values are valid probabilities, the leading PCs carry more
    signal than the trailing ones, and t-SNE preserves its input's structure.
    """
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.pbmc3k_dimreduc_tutorial import run_full

    obj, summary = run_full(verbose=False)
    emp = obj.reductions["pca"].jackstraw.empirical_p_values
    assert np.isfinite(emp).all()
    assert emp.min() >= 0.0 and emp.max() <= 1.0

    # PC 1-5 carry the real cell-type structure; PC 16-20 are largely noise.
    n_sig = (emp <= 1e-5).sum(axis=0)
    assert n_sig[:5].mean() > n_sig[-5:].mean()

    assert summary["n_ics"] == 20
    assert summary["tsne_knn_vs_pca"] >= 0.3     # observed ~0.47; random is ~0.01


def test_ifnb_leverage_tracks_rarity():
    """The defect regression, on the data where the method's purpose is visible.

    Leverage sampling exists to keep rare cell states. On ifnb the annotations
    span 4,362 cells (CD14 Mono) down to 55 (Eryth), so "does leverage rise as a
    population gets rarer" is directly measurable — Spearman between a type's
    mean leverage and its size, which is -0.918 in both tools.

    This is the check no synthetic fixture can stand in for. Poisson clusters
    around a shared baseline do *not* reproduce it (several were tried, and R
    agrees with truecell on those to 1e-5 while showing no enrichment either): real
    rare types are transcriptionally extreme, not merely scarce. Before the fix
    the full-rank scores were nearly flat — max/median 1.3 against R's 6.5 — so
    sampling by them was uniform sampling, and this correlation is what that
    destroys.
    """
    if not (DATA_ROOT / "ifnb").is_dir():
        pytest.skip("dataset 'ifnb' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.ifnb_sketch_tutorial import run_full

    _, summary = run_full(verbose=False, do_projection=False, do_lazy=False)

    exact = summary["leverage"]["exact"]
    assert np.isfinite(exact).all() and exact.min() >= 0
    # Seurat truncates at 50 components, so the exact regime's scores sum to 50.
    assert exact.sum() == pytest.approx(50.0, abs=1e-3)
    # Real spread, not the near-uniform weights the old implementation produced.
    assert exact.max() / np.median(exact) > 2.5

    # The payoff: rarer types score higher. Observed -0.918 in both tools.
    assert summary["rarity_spearman"]["exact"] < -0.5

    # And the sketch acts on it — the rarest types are over-represented against
    # a same-size uniform draw, which is the control that makes this meaningful.
    lev = summary["sketch_composition"]["LeverageScore"]
    rarest = lev.tail(3).index
    assert lev.loc[rarest, "fold"].mean() > 1.0


@pytest.mark.parametrize("script,dataset", [TUTORIALS[0]])
def test_pbmc3k_prints_the_marker_table(script, dataset):
    """The exact block that the pandas 3 regression killed.

    ``run_tutorial`` crashed with KeyError: 'cluster' immediately after printing
    the "Top 3 markers per cluster:" header, so a run that reaches the header but
    dies right after still looks half-right in a log. Assert a cluster line
    actually follows it.
    """
    if not (DATA_ROOT / dataset).is_dir():
        pytest.skip(f"dataset {dataset!r} not cached under {DATA_ROOT}")

    proc = subprocess.run(
        [sys.executable, f"tutorials/{script}"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = proc.stdout.splitlines()
    header = next(
        (i for i, ln in enumerate(lines) if "Top 3 markers per cluster" in ln), None
    )
    assert header is not None, "tutorial never reached the marker table"
    cluster_lines = [
        ln for ln in lines[header + 1: header + 12] if ln.strip().startswith("Cluster ")
    ]
    assert len(cluster_lines) >= 8, (
        f"expected a line per cluster after the header, got {cluster_lines!r}"
    )
    # "Cluster 0: GENE, GENE, GENE" — genes present, not an empty table
    assert all(":" in ln and ln.split(":", 1)[1].strip() for ln in cluster_lines)


def test_pbmc3k_object_model_round_trips():
    """The object layer on real data, where the anchors are exact.

    Nothing here is stochastic, so these are equalities rather than thresholds.
    The split/join round trip is the one that matters: before this tutorial it
    returned a differently-named layer holding the right numbers in the wrong
    order, with the assay's own cell vector still in the original order — a
    silent misalignment of every column against the metadata indexing it.
    """
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.pbmc3k_objects_tutorial import run_full

    _, anchors = run_full(verbose=False)

    round_trip = anchors["split_join"]
    assert round_trip["layers_after_split"] == ["counts.batch1", "counts.batch2"]
    assert round_trip["layer_name_restored"]
    assert round_trip["cell_order_restored"]
    assert round_trip["matrix_restored"]

    # The no-argument join on a prepared assay — the call every script makes.
    assert anchors["join_all_layers"]["error"] is None

    # FetchData reaches all three kinds of variable, and returns numbers.
    fetch = anchors["fetch"]
    assert fetch["columns"] == ["nCount_RNA", "nFeature_RNA", "CD3E", "PC_1"]
    assert fetch["n_rows"] == anchors["shape"]["n_cells"]
    assert isinstance(fetch["CD3E_sum"], float)
    assert fetch["pc1_matches_embeddings"]

    # The command log, keyed the way Seurat keys it.
    assert anchors["commands"] == [
        "NormalizeData.RNA",
        "FindVariableFeatures.RNA",
        "ScaleData.RNA",
        "RunPCA.RNA",
        "FindNeighbors.RNA.pca",
    ]


def test_xenium_moransi_matches_seurats_weighting():
    """Moran's I on the real slide, against the reference implementation.

    Seurat's weighting is exact, so this is an equality, not a threshold. It is
    checked against a dense transcription of `RunMoransI` rather than against
    truecell's own output — comparing the blocked implementation to itself would
    pass no matter which weight matrix it used, which is precisely the defect
    this tutorial found.
    """
    if not (DATA_ROOT / "xenium_mouse_brain").is_dir():
        pytest.skip("dataset 'xenium_mouse_brain' not cached")

    import pandas as pd

    sys.path.insert(0, str(REPO_ROOT))
    from tests.test_spatial_parity import _naive_morans_i
    from tutorials.xenium_svf_tutorial import (
        _subset_object,
        load_slide,
        subset_cells,
    )
    from truecell.spatial import find_spatially_variable_features, get_tissue_coordinates

    obj = load_slide()
    cells = subset_cells(obj)
    sub = _subset_object(obj, cells)

    got = find_spatially_variable_features(sub, layer="data", method="moransi")["moransi"]

    assay = sub.assays["Xenium"]
    data = assay.layer_data("data")
    X = np.asarray(data.todense() if hasattr(data, "todense") else data, dtype=float)
    Z = X - X.mean(axis=1, keepdims=True)
    xy = get_tissue_coordinates(sub).loc[:, ["x", "y"]].to_numpy(dtype=float)
    want = pd.Series(_naive_morans_i(Z, xy), index=list(assay.features()))

    shared = got.index.intersection(want.index)
    assert len(shared) == 248
    assert np.abs(got[shared] - want[shared]).max() < 1e-12

    # The container fixes, on the real slide.
    fov = obj.images[list(obj.images)[0]]
    assert fov.radius() is None                     # R: Radius(FOV) is NULL
    centroids = fov.boundaries[fov.default_boundary()]
    assert centroids.radius() == pytest.approx(42.82543, abs=1e-5)   # R: 42.82543


def test_cell_type_map_covers_exactly_the_clusters_produced():
    """The hand-written map must have one entry per cluster, and no spares.

    ``rename_idents`` is positional, so a map of the wrong *length* is worse than
    one with a wrong name in it — every label from the mismatch onward slides to
    a different cluster. The map carried Seurat's nine entries while the pipeline
    resolved eight (igraph's single Louvain pass merged DC into CD14+ Mono at
    resolution 0.5), which captioned the 14-cell platelet cluster "DC" in the
    annotated UMAP and left "Platelet" unused. It shipped in 1.0.0, and
    `pbmc3k_tutorial.md` printed the corrected eight-entry map beside the figure
    drawn from the stale one. Seurat's own optimiser resolves Seurat's nine again,
    so the map is back to Seurat's.

    Checked separately from the marker test below because it localises the fault:
    this one says the map is the wrong shape, that one says a name is on the
    wrong cluster.
    """
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.generate_plots import CELL_TYPE_MAP, run_pipeline_unlabelled

    pbmc, _ = run_pipeline_unlabelled()
    produced = {str(i) for i in pbmc.idents}
    assert set(CELL_TYPE_MAP) == produced, (
        f"CELL_TYPE_MAP keys {sorted(CELL_TYPE_MAP)} do not match the clusters "
        f"the pipeline produced {sorted(produced)} — rename_idents is positional, "
        f"so the labels are now on the wrong clusters."
    )


def test_cell_type_map_matches_the_markers():
    """Every hardcoded label must lead on its own canonical marker.

    The pbmc3k figure generator maps cluster numbers to cell-type names by hand,
    the way Seurat's vignette does. Nothing tied those names to the clusters they
    were describing, and the map drifted: `1<->2` and `3<->4` were transposed, so
    the monocyte compartment carried T-cell names in every labelled figure —
    including the annotated UMAP, which is the tutorial's headline image. The
    figures still rendered, still looked like a PBMC UMAP, and were wrong.

    This asserts the labels against the data instead of trusting the map.

    Iterates the *map* rather than the marker panel. A panel label that no
    cluster earns — DC, while igraph's single pass merged it into CD14+ Mono — is
    a question about the clustering rather than about the labelling. Asking where
    FCER1A peaks then was an earlier version's only failure, and it reported a
    naming fault for a merge.
    """
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    sys.path.insert(0, str(REPO_ROOT))
    from tutorials.generate_plots import CELL_TYPE_MAP, CELL_TYPE_MARKER, run_pipeline

    pbmc, _, _ = run_pipeline()
    assay = pbmc.assays[pbmc.active_assay]
    features = list(assay.features())
    data = assay.layer_data("data")
    X = np.asarray(data.todense() if hasattr(data, "todense") else data, dtype=float)
    idents = np.asarray([str(i) for i in pbmc.idents])

    missing = set(CELL_TYPE_MAP.values()) - set(CELL_TYPE_MARKER)
    assert not missing, f"no discriminative marker declared for {sorted(missing)}"

    for label in CELL_TYPE_MAP.values():
        marker = CELL_TYPE_MARKER[label]
        row = X[features.index(marker)]
        means = {lab: row[idents == lab].mean() for lab in set(idents)}
        winner = max(means, key=means.get)
        assert winner == label, (
            f"{marker} is highest in {winner!r}, not in {label!r} — the "
            f"cluster-to-cell-type map no longer matches the clustering."
        )


def test_pbmc3k_labelled_umap_is_laid_out_cleanly():
    """The annotated UMAP keeps its labels apart and every cell type in view.

    Reviewer 3 found this figure's labels colliding where the manuscript printed
    it, at 0.55 of its size, and at the tutorial's own size the "Platelet" label
    box covered all 14 platelets. Checked on the real data, at both sizes, with
    the check the tutorial figures were swept with (``tests/_layout.py``).
    """
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import _layout

    from tutorials.generate_plots import CELL_TYPE_MAP, labelled_umap, run_pipeline

    pbmc, _, _ = run_pipeline()
    fig = labelled_umap(pbmc)
    labels = set(CELL_TYPE_MAP.values())
    try:
        assert _layout.check_layout(fig, on_data=labels) == []
        assert _layout.leaders_through_labels(fig) == []
        _layout.shrink(fig)
        assert _layout.check_layout(fig, on_data=labels) == []
        assert _layout.leaders_through_labels(fig) == []
    finally:
        plt.close(fig)


def test_cbmc_adt_weight_violins_are_laid_out_cleanly():
    """The CITE-seq tutorial's figure 10 is the Truecell half of an R | Truecell
    pair in the Frontiers paper, which prints each panel 3.30 in wide. Checked on
    the real data at the tutorial's size, at 0.55, and at that width."""
    if not (DATA_ROOT / "cbmc").is_dir():
        pytest.skip("dataset 'cbmc' not cached")

    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import _layout

    from tutorials.cbmc_citeseq_tutorial import run_full
    from tutorials.generate_multimodal_plots import adt_weight_violins

    obj, _, _ = run_full(verbose=False)
    for scale in (1.0, _layout.MANUSCRIPT_SCALE, 3.30 / 9):
        fig = adt_weight_violins(obj)
        try:
            if scale != 1.0:
                _layout.shrink(fig, scale)
            assert _layout.check_layout(fig) == [], f"at {scale:.2f} of its size"
        finally:
            plt.close(fig)


def test_pbmc3k_variable_feature_names_are_laid_out_cleanly():
    """The ten gene names crowd the top of the plot, where vst's clip stacks the
    most variable genes. Unrepelled they overlapped, and the first repelled
    version drew PF4's leader line through IGLL5."""
    if not (DATA_ROOT / "pbmc3k").is_dir():
        pytest.skip("dataset 'pbmc3k' not cached")

    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import _layout

    from tutorials.generate_plots import run_pipeline_unlabelled, variable_features

    pbmc, _ = run_pipeline_unlabelled()
    fig = variable_features(pbmc)
    try:
        problems = _layout.check_layout(fig)
        # The names may sit on other genes' points; the named points are
        # kept clear by the placement itself.
        assert [p for p in problems if not p.startswith("annotation overlaps")] == []
        assert _layout.leaders_through_labels(fig) == []
    finally:
        plt.close(fig)


def test_ifnb_integration_scoreboard_is_laid_out_cleanly():
    """The scoreboard on the tutorial's real scores, at both sizes.

    ``tests/test_integration_scoreboard.py`` checks the layout on the vignette's
    table and on harder scores without the data; this runs the integrations. Opt-in
    beyond the smoke gate itself: CI's tutorials job does not cache ifnb.
    """
    if not (DATA_ROOT / "ifnb").is_dir():
        pytest.skip("dataset 'ifnb' not cached")

    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import _layout

    from tutorials.generate_integration_plots import scoreboard_bars
    from tutorials.ifnb_integration_tutorial import run_full

    _, summary = run_full(verbose=False, do_umap=False)
    fig = scoreboard_bars(summary)
    try:
        assert _layout.check_layout(fig) == []
        _layout.shrink(fig)
        assert _layout.check_layout(fig) == []
    finally:
        plt.close(fig)
