"""The two SCTransform tutorials from end to end on small data, with made-up output of Seurat's.

``ifnb_sct_integration_tutorial.py`` and ``panc8_sct_reference_tutorial.py`` need data sets that
CI does not have. Here they run on tests/data/integration (720 cells). "Seurat's" files are the
tutorial's own results written out in the format of its ``*_verify.R``, so the comparison has to
find no difference, and then has to find each one that is planted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tutorials.ifnb_integration_tutorial as ifnb_loader  # noqa: E402
import tutorials.ifnb_sct_integration_tutorial as samples  # noqa: E402
import tutorials.panc8_sct_reference_tutorial as mapping  # noqa: E402
from tests._r_outputs import record_r_versions  # noqa: E402
from truecell.io import read_10x  # noqa: E402
from tutorials.bands import StaleReferenceError  # noqa: E402

DATA = Path(__file__).parent / "data" / "integration"
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning", "ignore::RuntimeWarning")


def _small():
    counts, genes, cells = read_10x(DATA)
    return counts, genes, cells, pd.read_csv(DATA / "metadata.csv", index_col=0).loc[list(cells)]


@pytest.fixture(scope="module")
def ifnb_run(tmp_path_factory):
    counts, genes, cells, meta = _small()
    types = dict(zip(sorted(meta["type"].unique()), ("CD14 Mono", "B", "NK")))
    keep = np.flatnonzero(meta["batch"].isin(["a", "b"]))
    labels = pd.DataFrame({"stim": meta["batch"].map({"a": "CTRL", "b": "STIM"}),
                           "seurat_annotations": meta["type"].map(types)}).iloc[keep]
    folder = tmp_path_factory.mktemp("figures_sct_integration")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ifnb_loader, "ifnb", lambda data_dir=None: (
            counts[:, keep], genes, [cells[i] for i in keep], labels))
        patch.setattr(samples, "FIGURES", folder)
        obj, summary = samples.run_full(verbose=False)
    return obj, summary, folder


def _by_cell(reduction):
    return pd.DataFrame(reduction.cell_embeddings, index=pd.Index(reduction.cells(), name="cell"))


def _write_ifnb(folder, obj, summary):
    assay, meta = obj.assays["SCT"], obj.meta_data
    (folder / "r_variable_genes.txt").write_text("\n".join(assay.variable_features) + "\n")
    for name in ("pca", "cca"):
        _by_cell(obj.reductions[name]).to_csv(folder / f"r_{name}.csv")
    genes, cells = assay.features("scale.data")[:20], assay.cells()[::9]
    pd.DataFrame(samples._layer(obj, "scale.data", genes, cells), columns=cells,
                 index=pd.Index(genes, name="gene")).to_csv(folder / "r_residuals.csv")
    total = np.asarray(assay.layer_data("counts").sum(axis=0)).ravel()
    pd.DataFrame({"cluster_used": meta["clusters_cca"], "R_pca": meta["clusters_pca"],
                  "R_cca": meta["clusters_cca"],
                  "corrected_total": pd.Series(total, index=assay.cells()).loc[meta.index]},
                 ).to_csv(folder / "r_calls.csv", index_label="cell")
    summary["markers"].to_csv(folder / "r_markers.csv", index=False)
    summary["response"].to_csv(folder / "r_response.csv", index_label="gene")
    record_r_versions(folder)


def _ifnb_report(run, folder):
    obj, summary, _ = run
    return samples.report_concordance(obj, summary["markers"], summary["response"],
                                      figures=folder, verbose=False)


def test_the_sample_route_integrates_and_finds_markers(ifnb_run):
    obj, summary, folder = ifnb_run
    assert len(obj.assays["SCT"].misc["SCTModel.list"]) == 2
    board = summary["scoreboard"].set_index("step")
    # Before integration no cluster holds cells of both samples. After it two large ones do.
    for score, least in (("samples mixed (0-1)", 0.4), ("ARI with the cell types", 0.2)):
        assert board[score]["after integration"] > board[score]["before integration"] + least
    handoff = pd.read_csv(folder / "clusters.csv", index_col="cell")["cluster"]
    np.testing.assert_array_equal(handoff.loc[obj.cell_names()], obj.meta_data["clusters_cca"])
    assert set(summary["top"]) == set(obj.meta_data["clusters_cca"].astype(str))
    assert summary["concordance"] is None                       # Seurat has not run


def test_the_samples_comparison_finds_no_difference_with_itself(ifnb_run, tmp_path, capsys):
    obj, summary, _ = ifnb_run
    _write_ifnb(tmp_path, obj, summary)
    found = samples.measure_bands(samples.report_concordance(
        obj, summary["markers"], summary["response"], figures=tmp_path))
    assert set(found) == set(samples.BANDS)
    assert "R side: Seurat 6.0.1" in capsys.readouterr().out
    sizes = {"cells compared": len(obj.cell_names()), "marker rows compared": len(summary["markers"]),
             "variable genes in both, of 3,000": len(obj.assays["SCT"].variable_features),
             "response rows compared": len(summary["response"])}
    for number, value in found.items():
        want = sizes.get(number, 1 if "correlation" in number or "ARI" in number else 0)
        assert value == pytest.approx(want, abs=1e-9), number


@pytest.mark.parametrize("file,change,number", [
    ("r_residuals.csv", lambda t: t.assign(**{t.columns[1]: t.iloc[:, 1] + 0.1}),
     "residuals, largest difference"),
    ("r_calls.csv", lambda t: t.assign(corrected_total=t["corrected_total"] + 1),
     "corrected counts of a cell, largest difference"),
    ("r_calls.csv", lambda t: t.assign(R_cca=np.arange(len(t)) % 3),
     "clusters after integration, ARI"),
    ("r_markers.csv", lambda t: t.iloc[5:], "marker rows in one tool only"),
    ("r_markers.csv", lambda t: t.assign(avg_log2FC=t["avg_log2FC"] * 1.01),
     "markers: fold change, largest difference"),
    ("r_response.csv", lambda t: t.assign(p_val=t["p_val"] / 10),
     "response: log10 p, largest relative difference"),
])
def test_the_samples_comparison_finds_a_planted_difference(ifnb_run, tmp_path, file, change, number):
    _write_ifnb(tmp_path, *ifnb_run[:2])
    clean = samples.measure_bands(_ifnb_report(ifnb_run, tmp_path))[number]
    change(pd.read_csv(tmp_path / file)).to_csv(tmp_path / file, index=False)
    record_r_versions(tmp_path)
    changed = samples.measure_bands(_ifnb_report(ifnb_run, tmp_path))[number]
    assert abs(changed - clean) > 1e-3


def test_markers_made_on_other_clusters_are_refused(ifnb_run, tmp_path):
    _write_ifnb(tmp_path, *ifnb_run[:2])
    calls = pd.read_csv(tmp_path / "r_calls.csv")
    calls.loc[0, "cluster_used"] += 1
    calls.to_csv(tmp_path / "r_calls.csv", index=False)
    record_r_versions(tmp_path)
    with pytest.raises(StaleReferenceError, match="made on other clusters"):
        _ifnb_report(ifnb_run, tmp_path)


def test_output_of_a_seurat_it_was_not_checked_on_is_refused(ifnb_run, tmp_path):
    """5.5.1 is accepted by the older tutorials, and not by these two."""
    _write_ifnb(tmp_path, *ifnb_run[:2])
    record_r_versions(tmp_path, seurat="5.5.1")
    with pytest.raises(StaleReferenceError, match=r"This tutorial is checked against 6\.0\.1\."):
        _ifnb_report(ifnb_run, tmp_path)


# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def panc8_run(tmp_path_factory):
    counts, genes, cells, meta = _small()
    tech = meta["batch"].map({"a": "smartseq2", "b": "celseq", "c": "celseq2"})
    tech.iloc[np.flatnonzero(meta["batch"] == "a")[::2]] = "fluidigmc1"
    labels = pd.DataFrame({"tech": tech, "celltype": meta["type"]})
    made = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mapping, "panc8", lambda data_dir=None: (counts, genes, cells, labels))
        patch.setattr(mapping, "FIGURES", tmp_path_factory.mktemp("figures_sct_reference"))
        real = mapping.report_concordance
        patch.setattr(mapping, "report_concordance", lambda *results, **options: (
            made.update(results=results), real(*results, **options))[1])
        reference, summary = mapping.run_full(verbose=False)
    return reference, summary, made["results"]


def _write_panc8(folder, results, floor=None):
    reference, _, integration, transfer, predictions = results
    (folder / "r_genes.txt").write_text("\n".join(integration.anchor_features) + "\n")
    _by_cell(reference.reductions["pca"]).to_csv(folder / "r_reference_pca.csv")
    pd.DataFrame(transfer.query_embedding, index=pd.Index(predictions.index, name="cell")).to_csv(
        folder / "r_query_pca.csv")
    pd.DataFrame({"predicted": predictions["predicted.id"],
                  "score": predictions["prediction.score.max"]}).to_csv(
        folder / "r_calls.csv", index_label="cell")
    model, = reference.assays["integrated"].misc["SCTModel.list"].values()
    pd.DataFrame({"number": ["integration_anchors", "transfer_anchors", "model_floor", "query_floor"],
                  "value": [len(integration.anchors), len(transfer.anchors),
                            floor or model["min_variance"], 0.04]}).to_csv(
        folder / "r_numbers.csv", index=False)
    record_r_versions(folder)


def test_the_held_out_technology_gets_its_cell_types(panc8_run):
    reference, summary, (_, query, *_) = panc8_run
    assert reference.active_assay == "integrated"
    assert set(reference.meta_data["tech"]) == set(mapping.REFERENCE_TECHS)
    assert set(query.meta_data["tech"]) == {mapping.QUERY_TECH}
    assert list(query.assays) == ["RNA"]                        # it was mapped from its raw counts
    assert summary["accuracy"] > 0.95
    assert summary["concordance"] is None


def test_the_mapping_comparison_finds_no_difference_with_itself(panc8_run, tmp_path):
    _, _, results = panc8_run
    _write_panc8(tmp_path, results)
    found = mapping.measure_bands(mapping.report_concordance(*results, figures=tmp_path))
    assert set(found) == set(mapping.BANDS)
    sizes = {"cells compared": len(results[4]),
             "integration genes in both, of 3,000": len(results[2].anchor_features)}
    for number, value in found.items():
        want = sizes.get(number, 1 if "correlation" in number or "labelled" in number else 0)
        assert value == pytest.approx(want, abs=1e-9), number


@pytest.mark.parametrize("change,number", [
    (lambda t: t.assign(predicted=t["predicted"].iloc[::-1].to_numpy()), "cells labelled the same"),
    (lambda t: t.assign(score=t["score"] - 0.1), "prediction score, mean difference"),
    (lambda t: t.iloc[4:], "cells compared"),
])
def test_the_mapping_comparison_finds_a_planted_difference(panc8_run, tmp_path, change, number):
    results = panc8_run[2]
    _write_panc8(tmp_path, results)
    clean = mapping.measure_bands(mapping.report_concordance(
        *results, figures=tmp_path, verbose=False))[number]
    change(pd.read_csv(tmp_path / "r_calls.csv")).to_csv(tmp_path / "r_calls.csv", index=False)
    record_r_versions(tmp_path)
    changed = mapping.measure_bands(mapping.report_concordance(
        *results, figures=tmp_path, verbose=False))[number]
    assert abs(changed - clean) > 1e-2


def test_another_variance_floor_in_the_model_is_seen(panc8_run, tmp_path):
    results = panc8_run[2]
    _write_panc8(tmp_path, results, floor=99.0)
    found = mapping.measure_bands(mapping.report_concordance(*results, figures=tmp_path, verbose=False))
    assert found["least variance in the reference's model, relative difference"] > 0.5
