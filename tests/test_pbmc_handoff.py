"""Guards for the PBMC 3k / PBMC 8k numeric handoffs against R Seurat.

Tutorials 1 and 2 were the last two in the suite compared entirely by eye:
every figure in `pbmc3k_tutorial.md` links the canonical satijalab.org image,
so nothing failed if the numbers behind them drifted. These cover the pieces of
that handoff that can be exercised without R or a dataset download — the
cluster-matching arithmetic, the gene-symbol normalisation, and the contract
between each `--report` and the R script that feeds it.
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tutorials.pbmc3k_tutorial import (  # noqa: E402
    CELL_TYPE_PANELS,
    _assign_cell_types,
    _r_symbols,
    match_partitions,
)

TUTORIALS = Path(__file__).resolve().parent.parent / "tutorials"


# ---------------------------------------------------------------------------
# match_partitions — the arithmetic both reports lean on
# ---------------------------------------------------------------------------

def test_match_partitions_is_blind_to_relabelling():
    """Cluster ids are arbitrary, so a pure renaming must score perfectly.

    This is the whole reason the matching exists. Comparing the label columns
    directly, truecell's cluster 3 against Seurat's cluster 3, answers a question
    neither tool makes a promise about; on PBMC 3k the two runs agree about
    2,554 of 2,638 cells while numbering one of the clusters differently.
    """
    a = ["0"] * 10 + ["1"] * 10 + ["2"] * 5
    b = ["2"] * 10 + ["0"] * 10 + ["1"] * 5      # same partition, renamed
    got = match_partitions(a, b)
    assert got["concordance"] == pytest.approx(1.0)
    assert got["ari"] == pytest.approx(1.0)
    assert got["mapping"] == {"0": "2", "1": "0", "2": "1"}


def test_match_partitions_scores_a_genuine_split_below_one():
    """One cluster split in two must not read as agreement.

    Concordance alone is forgiving here — the split half still lands inside its
    matched pair — which is exactly why the report prints ARI beside it.
    """
    a = ["0"] * 20 + ["1"] * 20
    b = ["0"] * 20 + ["1"] * 10 + ["2"] * 10     # cluster 1 split in half
    got = match_partitions(a, b)
    assert got["n_a"] == 2 and got["n_b"] == 3
    assert got["concordance"] == pytest.approx(0.75)
    assert got["ari"] < 0.75, (
        "ARI must penalise the split harder than best-match concordance does; "
        "if it does not, printing both tells the reader nothing"
    )


def test_match_partitions_counts_only_cells_inside_matched_pairs():
    """Concordance is the matched-pair cell count over the total."""
    a = ["0"] * 6 + ["1"] * 4
    b = ["x"] * 5 + ["y"] * 5                    # one cell crosses the boundary
    got = match_partitions(a, b)
    assert got["concordance"] == pytest.approx(0.9)
    assert got["table"].loc["0", "x"] == 5
    assert got["table"].loc["1", "y"] == 4


def test_match_partitions_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        match_partitions(["0", "1"], ["0"])
    with pytest.raises(ValueError):
        match_partitions([], [])


# ---------------------------------------------------------------------------
# Gene symbols
# ---------------------------------------------------------------------------

def test_gene_symbols_are_mapped_to_reads10x_spelling():
    """R's Read10X() rewrites underscores to dashes; truecell's loader does not.

    Without this the two per-gene tables join on ~30 fewer genes than they
    have, and every gene whose symbol contains an underscore silently drops out
    of the VST and marker comparisons. The SCTransform handoff hit the same
    thing as an off-by-one in the shared-gene count.
    """
    assert _r_symbols(["RP11-34P13_3", "MIR1302_2", "LYZ"]) == \
        ["RP11-34P13-3", "MIR1302-2", "LYZ"]
    # idempotent: running it on already-mapped symbols is a no-op
    assert _r_symbols(_r_symbols(["A_B_C"])) == ["A-B-C"]


# ---------------------------------------------------------------------------
# The cell-type labeller
# ---------------------------------------------------------------------------

def _label(top_markers):
    """Run `_assign_cell_types` on each cluster's markers, best first."""
    rows = [(cluster, gene) for cluster, genes in top_markers.items() for gene in genes]
    markers = pd.DataFrame(rows, columns=["cluster", "gene"])
    return _assign_cell_types(markers, SimpleNamespace(idents=list(top_markers)))


def test_labeller_keeps_nk_for_the_nk_cluster():
    """The panel hits PBMC 3k's markers gave, once clustering matched Seurat's.

    Both NK genes reached the CD8 T cluster's top 50 beside CD8A. Handing the
    types out cluster by cluster gave that cluster NK, 2 hits to CD8 T's 1, and
    left the NK cluster "Unknown", which dropped label agreement with Seurat to
    82 % while the clusters themselves agreed on 97 % of cells.
    """
    got = _label({
        "0": ["CCR7"],
        "1": ["CD14", "LYZ", "S100A4", "CST3"],
        "2": ["IL7R"],
        "3": ["MS4A1"],
        "4": ["CD8A", "GNLY", "NKG7"],
        "5": ["FCGR3A", "MS4A7"],
        "6": ["FCGR3A", "GNLY", "NKG7"],
        "7": ["FCER1A", "CST3"],
        "8": ["PPBP"],
    })
    assert got == {
        "0": "Naive CD4 T", "1": "CD14+ Mono", "2": "Memory CD4 T", "3": "B",
        "4": "CD8 T", "5": "FCGR3A+ Mono", "6": "NK", "7": "DC", "8": "Platelet",
    }


def test_labeller_names_each_cell_type_once():
    """Two clusters that match only the same panel cannot both take its name."""
    assert _label({"0": ["MS4A1"], "1": ["MS4A1"]}) == {"0": "B", "1": "Unknown"}


def test_labeller_breaks_ties_in_numeric_cluster_order():
    """Cluster 2 comes before cluster 10, which string order would reverse."""
    assert _label({"10": ["PPBP"], "2": ["PPBP"]}) == {"2": "Platelet", "10": "Unknown"}


def test_labeller_breaks_ties_in_panel_order():
    """A cluster matching two panels equally takes the one listed first."""
    assert _label({"0": ["MS4A1", "CD8A"]}) == {"0": "B"}


def test_labeller_saves_a_type_for_the_cluster_that_matches_it_better():
    """An earlier, weaker match stays "Unknown" rather than take the name."""
    assert _label({"0": ["GNLY"], "1": ["GNLY", "NKG7"]}) == {"0": "Unknown", "1": "NK"}


def test_labeller_does_not_spend_a_type_on_a_cluster_without_its_genes():
    """A cluster with no panel gene is "Unknown" and uses up no cell type."""
    assert _label({"0": ["ACTB"], "1": ["CD8A"]}) == {"0": "Unknown", "1": "CD8 T"}


def test_labeller_reads_only_the_top_50_markers():
    """A panel gene at 51st place does not count."""
    filler = [f"GENE{i}" for i in range(50)]
    assert _label({"0": filler + ["MS4A1"]}) == {"0": "Unknown"}
    assert _label({"0": filler[:49] + ["MS4A1"]}) == {"0": "B"}


def test_python_and_r_label_with_the_same_panels_in_the_same_order():
    """The panels live in two files, and their order decides ties.

    `pbmc3k_verify.R` labels Seurat's clusters with its own copy of the labeller,
    so a panel edited on one side only, or two panels swapped, would show up in
    the report as clusters the two tools disagree about.
    """
    r_text = (TUTORIALS / "pbmc3k_verify.R").read_text()
    block = r_text[r_text.index("MARKERS_REF <- list("):]
    block = block[:block.index("\n)")]
    r_panels = {
        name: re.findall(r'"([^"]+)"', genes)
        for name, genes in re.findall(r'"([^"]+)"\s*=\s*c\(([^)]*)\)', block)
    }
    assert list(r_panels.items()) == list(CELL_TYPE_PANELS.items())


# ---------------------------------------------------------------------------
# The R references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("script", [
    "pbmc3k_objects_verify.R",
    "pbmc3k_verify.R",
    "pbmc8k_subclustering_verify.R",
])
def test_r_references_pin_exact_neighbours(script):
    """No R reference may fall back to Seurat's approximate `annoy`.

    `FindNeighbors` defaults to `nn.method = "annoy"`, which is approximate,
    while this port's neighbour search is exact. With the default, the two
    sides build their graphs from different neighbour tables and report a
    difference that belongs to annoy — 182 SNN edges on pbmc3k — which reads as
    a truecell defect and cost a real investigation once already. On PBMC 8k it
    is worse than cosmetic: the graph decides the global clusters, which decide
    which cells enter the subclustering stage.

    This asserts the script text rather than running R, which CI has no Seurat
    for. It therefore proves only that the pin is present, not that Seurat
    honours it — but "the pin was silently dropped" is the regression that
    actually happened, and it is the one this catches.
    """
    text = (TUTORIALS / script).read_text()
    calls = [ln for ln in text.splitlines() if "FindNeighbors(" in ln]
    assert calls, f"FindNeighbors call vanished from {script}"
    for call in calls:
        assert 'nn.method = "rann"' in call, (
            f"{script} uses Seurat's approximate default: {call.strip()!r}"
        )


@pytest.mark.parametrize("module,script", [
    ("tutorials.pbmc3k_tutorial", "pbmc3k_verify.R"),
    ("tutorials.pbmc8k_subclustering_tutorial", "pbmc8k_subclustering_verify.R"),
])
def test_every_file_the_report_reads_is_written_by_one_of_the_two_sides(module, script):
    """The report's inputs and the two producers must not drift apart.

    A `--report` that names a file nobody writes degrades to the "missing ...
    run the tutorial first" branch and prints nothing — a silent no-op that
    looks exactly like the handoff not having been run yet. Rather than trust
    the file list by eye, read the names out of `report()` itself and check
    each one against the side that is supposed to produce it.
    """
    import importlib

    mod = importlib.import_module(module)
    src = Path(mod.__file__).read_text()
    body = src[src.index("def report("):]
    names = set(re.findall(r'"((?:py|r)_[A-Za-z0-9_.]+\.(?:csv|json))"', body))
    assert names, f"no handoff filenames found in {module}.report()"
    assert any(n.startswith("r_") for n in names), "report reads no R-side files"
    assert any(n.startswith("py_") for n in names), "report reads no Python-side files"

    r_text = (TUTORIALS / script).read_text()
    for name in sorted(n for n in names if n.startswith("r_")):
        assert name in r_text, f"{script} never writes {name}, which report() reads"
    for name in sorted(n for n in names if n.startswith("py_")):
        assert name in src, f"{module} never writes {name}, which report() reads"


@pytest.mark.parametrize("script", ["pbmc3k_verify.R", "pbmc8k_subclustering_verify.R"])
def test_r_references_serialise_json_at_full_precision(script):
    """`jsonlite::toJSON` defaults to 4 significant digits.

    The anchors carry sums over millions of values — `data_sum` is ~4.5e6 on
    PBMC 3k — and at the default the R side would round them to four digits
    while Python wrote all seventeen, so a relative difference of ~1e-13 would
    print as ~1e-5 and every scalar would look like a near-miss. `digits = 22`
    is what round-trips; `NA` does not.
    """
    text = (TUTORIALS / script).read_text()
    calls = [ln for ln in text.splitlines() if "toJSON(" in ln]
    assert calls, f"{script} no longer writes an anchors JSON"
    for call in calls:
        assert "digits = 22" in call, (
            f"{script} serialises JSON at reduced precision: {call.strip()!r}"
        )


def test_reports_are_reachable_without_a_dataset():
    """`--report` must not need the 24 MB download to tell you what is missing."""
    import importlib

    for module in ("tutorials.pbmc3k_tutorial",
                   "tutorials.pbmc8k_subclustering_tutorial"):
        mod = importlib.import_module(module)
        assert callable(mod.report)
        assert callable(mod.write_anchors)
        assert isinstance(mod.FIGURES, Path)


def test_numeric_anchor_names_agree_across_the_two_sides():
    """The scalars the Python side writes and the R side writes must line up.

    Both scripts hand-build their anchors dict, so a key renamed on one side
    would just vanish from the comparison loop — which skips anything missing
    from either — rather than failing. Checking the literal key lists keeps the
    two in step.
    """
    for module, script in (
        ("tutorials.pbmc3k_tutorial", "pbmc3k_verify.R"),
        ("tutorials.pbmc8k_subclustering_tutorial", "pbmc8k_subclustering_verify.R"),
    ):
        import importlib

        src = Path(importlib.import_module(module).__file__).read_text()
        block = src[src.index("    anchors = {"):]
        block = block[:block.index("\n    }")]
        py_keys = set(re.findall(r'^\s+"([a-z0-9_]+)":', block, re.M))

        r_text = (TUTORIALS / script).read_text()
        r_block = r_text[r_text.index("anchors <- list("):]
        r_block = r_block[:r_block.index("\n)")]
        r_keys = set(re.findall(r'^\s*([a-z0-9_.]+)\s*=', r_block, re.M))

        assert py_keys, f"no anchors parsed from {module}"
        assert py_keys == r_keys, (
            f"{module} and {script} disagree about the anchor set: "
            f"only python {sorted(py_keys - r_keys)}, only R {sorted(r_keys - py_keys)}"
        )


# ---------------------------------------------------------------------------
# The resolution sweep
# ---------------------------------------------------------------------------

def test_the_sweep_ends_on_the_resolution_everything_downstream_uses():
    """0.5 must be last in RESOLUTION_SWEEP.

    `find_clusters` leaves the object on the **last** resolution given, and UMAP,
    the markers, the cell-type annotation and `py_cell_meta.csv` are all written
    against 0.5. Reordering the list silently re-points every one of them, and
    nothing downstream would raise — the tutorial would simply start describing a
    different clustering while still calling it resolution 0.5.
    """
    from tutorials.pbmc3k_tutorial import RESOLUTION_SWEEP

    assert RESOLUTION_SWEEP[-1] == 0.5


def test_both_languages_sweep_the_same_resolutions():
    """The list lives in two files; a drift between them is invisible.

    If R swept {0.4, 0.7, 0.5} and Python {0.4, 0.8, 0.5}, the comparison would
    simply skip the columns that did not line up and report the ones that did —
    fewer rows, no error, no sign that anything was missed.
    """
    import re

    from tutorials.pbmc3k_tutorial import RESOLUTION_SWEEP

    r_text = (TUTORIALS / "pbmc3k_verify.R").read_text()
    call = re.search(r"FindClusters\(pbmc,\s*resolution\s*=\s*c\(([^)]*)\)", r_text)
    assert call, "pbmc3k_verify.R no longer calls FindClusters with a vector"
    r_values = [float(v) for v in call.group(1).split(",")]

    assert r_values == RESOLUTION_SWEEP, (
        f"R sweeps {r_values}, Python sweeps {RESOLUTION_SWEEP}; the comparison "
        "would silently score only the overlap")


def test_every_swept_resolution_has_a_declared_band():
    """A resolution scored with no band is one that can drift unnoticed.

    Which is not hypothetical here: this tutorial's ARI at 0.5 was documented as
    0.938 across six files while measuring 0.899, because there was no band on it.
    """
    from tutorials.pbmc3k_tutorial import CLUSTER_BANDS, RESOLUTION_SWEEP

    for res in RESOLUTION_SWEEP:
        assert f"ARI at {res}" in CLUSTER_BANDS, f"resolution {res} has no band"


def test_the_bands_are_not_vacuous():
    """A band spanning [0, 1] would pass anything and prove nothing."""
    from tutorials.pbmc3k_tutorial import CLUSTER_BANDS

    for name, (low, high) in CLUSTER_BANDS.items():
        assert high > low, f"{name}: empty band"
        assert high - low <= 0.20, f"{name}: band too wide to catch a regression"
        assert 0.0 <= low and high <= 1.0, f"{name}: ARI is bounded by 1"
        # A ceiling below 1 fails the port for agreeing *more* with Seurat; the
        # bands guard against drifting away, so they are floors.
        assert high == 1.0, f"{name}: closer agreement with Seurat must never fail"


def test_the_floors_sit_below_the_seed_spread():
    """A floor inside the seed spread fails on a reshuffled random stream.

    Every floor must sit at least 0.01 under the lowest ARI any of the 30
    measured clustering seeds reached, so only a real move in the graph or the
    optimiser can cross it.
    """
    from tutorials.pbmc3k_tutorial import CLUSTER_BANDS, CLUSTER_SEED_SPREAD

    assert set(CLUSTER_SEED_SPREAD) == set(CLUSTER_BANDS)
    for name, (low, _) in CLUSTER_BANDS.items():
        seed_min, seed_max = CLUSTER_SEED_SPREAD[name]
        assert seed_min <= seed_max
        assert low <= seed_min - 0.01, (
            f"{name}: floor {low} is inside the seed spread (min {seed_min})")
