"""Compare truecell's signature defaults with those of the Seurat functions it ports.

    python tools/compare_defaults.py            # list what differs, and why
    python tools/compare_defaults.py --refresh  # re-read Seurat's formals (needs R)

The reference is ``tests/data/seurat_formals.json``, dumped from a live Seurat by
``tools/compare_defaults.R``. ``tests/test_default_parity.py`` runs the same
comparison against it, so CI needs no R.

Why it exists: a default is the kind of detail that reads correctly in a diff and
that nobody re-derives. ``find_markers`` shipped Seurat 4's ``logfc_threshold``
and ``min_pct`` for months after Seurat 5 changed them, and it was the second
such miss to be found by accident rather than by a check.

Every default a truecell function shares with its Seurat counterpart must either
equal Seurat's or appear in one of two tables below, with the reason:
:data:`EQUIVALENT` for a value spelled differently that resolves to Seurat's at
call time, :data:`KNOWN_DIVERGENCES` for a real difference kept on purpose or not
yet fixed. An entry that stops describing a live difference is an error too, so
neither table can quietly outlive what it excuses.

Two more lists keep the comparison from going quiet where it cannot look:

- :data:`UNEVALUATED` names every default written as an expression this does not
  evaluate (``DefaultAssay(object)``, ``!return.neighbor``), with what it resolves
  to. A new one fails the test until it is listed or the parser learns it.
- ``tests/data/seurat_arguments_not_ported.json`` names every Seurat argument
  with no truecell parameter, by function, with a reason where one is written.
  A new one fails the test: map it to its truecell name in
  :data:`FUNCTION_RENAMES`, or record it with ``--write-not-ported``. So does an
  entry for an argument truecell has since ported: the change that ports it
  removes the line, so its default is compared from then on, and a later rename
  of it shows up as a new argument rather than going unread.

    python tools/compare_defaults.py --not-ported         # list them
    python tools/compare_defaults.py --write-not-ported   # rewrite the list
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "tests" / "data" / "seurat_formals.json"
NOT_PORTED = ROOT / "tests" / "data" / "seurat_arguments_not_ported.json"

S, O = "Seurat", "SeuratObject"

#: truecell function -> the R function(s) whose formals it mirrors. When a Seurat
#: generic splits its arguments between the object method and the default method,
#: both are listed and the first one to declare an argument wins.
FUNCTIONS: dict[str, tuple[str, ...]] = {
    "truecell.create_truecell_object": (f"{O}:::CreateSeuratObject.default",),
    "truecell.create_assay_object": (f"{O}::CreateAssayObject",),
    "truecell.create_assay5_object": (f"{O}::CreateAssay5Object",),
    "truecell.diet_truecell": (f"{S}::DietSeurat",),
    "truecell.percentage_feature_set": (f"{S}::PercentageFeatureSet",),
    "truecell.normalize_data": (f"{S}:::NormalizeData.Seurat", f"{S}:::NormalizeData.default"),
    "truecell.find_variable_features": (f"{S}:::FindVariableFeatures.Seurat",
                                        f"{S}:::FindVariableFeatures.default"),
    "truecell.scale_data": (f"{S}:::ScaleData.Seurat", f"{S}:::ScaleData.default"),
    "truecell.sctransform": (f"{S}:::SCTransform.Seurat", f"{S}:::SCTransform.default"),
    "truecell.prep_sct_find_markers": (f"{S}::PrepSCTFindMarkers",),
    "truecell.fetch_residuals": (f"{S}:::FetchResiduals.Seurat",),
    "truecell.get_residual": (f"{S}::GetResidual",),
    "truecell.prep_sct_integration": (f"{S}::PrepSCTIntegration",),
    "truecell.select_sct_integration_features": (f"{S}::SelectSCTIntegrationFeatures",),
    "truecell.run_pca": (f"{S}:::RunPCA.Seurat", f"{S}:::RunPCA.default"),
    "truecell.run_ica": (f"{S}:::RunICA.Seurat", f"{S}:::RunICA.default"),
    "truecell.run_spca": (f"{S}:::RunSPCA.Seurat", f"{S}:::RunSPCA.default"),
    "truecell.run_tsne": (f"{S}:::RunTSNE.Seurat", f"{S}:::RunTSNE.matrix"),
    "truecell.run_umap": (f"{S}:::RunUMAP.Seurat", f"{S}:::RunUMAP.default"),
    "truecell.jack_straw": (f"{S}::JackStraw",),
    "truecell.score_jackstraw": (f"{S}:::ScoreJackStraw.Seurat", f"{S}:::ScoreJackStraw.DimReduc"),
    "truecell.find_neighbors": (f"{S}:::FindNeighbors.Seurat", f"{S}:::FindNeighbors.default"),
    "truecell.find_clusters": (f"{S}:::FindClusters.Seurat", f"{S}:::FindClusters.default"),
    "truecell.find_multi_modal_neighbors": (f"{S}::FindMultiModalNeighbors",),
    "truecell.integrate_layers": (f"{S}::IntegrateLayers",),
    "truecell.find_integration_anchors": (f"{S}::FindIntegrationAnchors",),
    "truecell.select_integration_features": (f"{S}::SelectIntegrationFeatures",),
    "truecell.integrate_data": (f"{S}::IntegrateData",),
    "truecell.integrate_embeddings": (f"{S}:::IntegrateEmbeddings.IntegrationAnchorSet",),
    "truecell.find_transfer_anchors": (f"{S}::FindTransferAnchors",),
    "truecell.transfer_data": (f"{S}::TransferData",),
    "truecell.map_query": (f"{S}::MapQuery",),
    "truecell.project_umap": (f"{S}:::ProjectUMAP.Seurat", f"{S}:::ProjectUMAP.default"),
    # The method: Seurat 6's AddModuleScore generic declares only (object, ...).
    "truecell.add_module_score": (f"{S}:::AddModuleScore.Seurat",),
    "truecell.cell_cycle_scoring": (f"{S}::CellCycleScoring",),
    "truecell.hto_demux": (f"{S}::HTODemux",),
    "truecell.multiseq_demux": (f"{S}::MULTIseqDemux",),
    "truecell.calc_perturb_sig": (f"{S}::CalcPerturbSig",),
    "truecell.run_mixscape": (f"{S}::RunMixscape",),
    "truecell.mixscape_lda": (f"{S}::MixscapeLDA",),
    "truecell.find_markers": (f"{S}:::FindMarkers.Seurat", f"{S}:::FindMarkers.default"),
    "truecell.find_all_markers": (f"{S}::FindAllMarkers",),
    "truecell.find_conserved_markers": (f"{S}::FindConservedMarkers", f"{S}:::FindMarkers.Seurat",
                                        f"{S}:::FindMarkers.default"),
    "truecell.aggregate_expression": (f"{S}::AggregateExpression",),
    "truecell.average_expression": (f"{S}::AverageExpression",),
    "truecell.load_xenium": (f"{S}::LoadXenium",),
    "truecell.load_visium": (f"{S}::Load10X_Spatial",),
    "truecell.load_cosmx": (f"{S}::LoadNanostring",),
    "truecell.load_merscope": (f"{S}::LoadVizgen",),
    "truecell.build_niche_assay": (f"{S}::BuildNicheAssay",),
    "truecell.find_spatially_variable_features": (f"{S}:::FindSpatiallyVariableFeatures.Seurat",
                                                  f"{S}:::FindSpatiallyVariableFeatures.default"),
    "truecell.leverage_score": (f"{S}:::LeverageScore.Seurat", f"{S}:::LeverageScore.default"),
    "truecell.sketch_data": (f"{S}::SketchData",),
    "truecell.project_data": (f"{S}::ProjectData",),
    "truecell.dim_plot": (f"{S}::DimPlot",),
    "truecell.feature_plot": (f"{S}::FeaturePlot",),
    "truecell.vln_plot": (f"{S}::VlnPlot",),
    "truecell.do_heatmap": (f"{S}::DoHeatmap",),
    "truecell.ridge_plot": (f"{S}::RidgePlot",),
    "truecell.dot_plot": (f"{S}::DotPlot",),
    "truecell.elbow_plot": (f"{S}::ElbowPlot",),
    "truecell.feature_scatter": (f"{S}::FeatureScatter",),
    "truecell.variable_feature_plot": (f"{S}::VariableFeaturePlot",),
    "truecell.viz_dim_loadings": (f"{S}::VizDimLoadings",),
    "truecell.dim_heatmap": (f"{S}::DimHeatmap",),
    "truecell.image_dim_plot": (f"{S}::ImageDimPlot",),
    "truecell.image_feature_plot": (f"{S}::ImageFeaturePlot",),
    "truecell.spatial_dim_plot": (f"{S}::SpatialDimPlot",),
    "truecell.spatial_feature_plot": (f"{S}::SpatialFeaturePlot",),
    "truecell.plot_perturb_score": (f"{S}::PlotPerturbScore",),
    "truecell.mixscape_heatmap": (f"{S}::MixscapeHeatmap",),
    "truecell.io.read_10x": (f"{S}::Read10X",),
    "truecell.io.read_10x_h5": (f"{S}::Read10X_h5",),
    "truecell.io.read_mtx": (f"{S}::ReadMtx",),
    "truecell.io.read_starsolo": (f"{S}::ReadSTARsolo",),
    "truecell.io.read_parse_bio": (f"{S}::ReadParseBio",),
    "truecell.io.read_10x_probe_metadata": (f"{S}::Read10X_probe_metadata",),
    "truecell.split_object": (f"{S}::SplitObject",),
    "truecell.cells_by_identities": (f"{O}::CellsByIdentities",),
    "truecell.regroup_idents": (f"{S}::RegroupIdents",),
    "truecell.top_features": (f"{S}::TopFeatures",),
    "truecell.top_cells": (f"{S}::TopCells",),
    "truecell.top_neighbors": (f"{S}::TopNeighbors",),
    "truecell.hvf_info": (f"{O}:::HVFInfo.Seurat",),
}

#: R argument -> truecell argument, where the rename is not the mechanical
#: ``a.b`` -> ``a_b``. Applied to every function.
RENAMES: dict[str, str] = {"slot": "layer", "seed.use": "seed", "npcs": "n_pcs"}

#: The deprecated aliases among :data:`RENAMES`: the only Seurat arguments that
#: may land on the truecell name of another formal of the same function, as
#: ``slot`` sits beside ``layer``. Any other overlap is a collision.
DEPRECATED_ALIASES: frozenset[str] = frozenset({"slot"})

#: Renames that hold for one function only, where the same R name means
#: something else elsewhere.
FUNCTION_RENAMES: dict[str, dict[str, str]] = {
    # MixscapeLDA's `assay` is the DE assay and `pc.assay` the signature assay;
    # truecell spells them `de_assay` and `assay`.
    "truecell.mixscape_lda": {"assay": "de_assay", "pc.assay": "assay", "npcs": "npcs",
                              "nt.label": "nt_class"},
    "truecell.sctransform": {"ncells": "n_cells", "variable.features.n": "n_features",
                             "variable.features.rv.th": "variance_cutoff"},
    "truecell.fetch_residuals": {"reference.SCT.model": "reference_model"},
    "truecell.run_spca": {"npcs": "npcs"},
    "truecell.run_tsne": {"dim.embed": "n_components"},
    "truecell.run_umap": {"uwot.init": "init"},
    "truecell.find_multi_modal_neighbors": {"cross.contant.list": "cross_constant"},
    "truecell.find_integration_anchors": {"object.list": "objects"},
    "truecell.prep_sct_integration": {"object.list": "objects", "sct.clip.range": "clip_range"},
    "truecell.select_integration_features": {"object.list": "objects"},
    "truecell.integrate_data": {"anchorset": "anchors", "new.assay.name": "new_assay"},
    "truecell.integrate_embeddings": {"anchorset": "anchors", "reductions": "reduction",
                                      "new.reduction.name": "new_reduction"},
    "truecell.find_transfer_anchors": {"features": "anchor_features", "npcs": "npcs"},
    "truecell.transfer_data": {"anchorset": "anchors"},
    "truecell.map_query": {"anchorset": "anchors"},
    "truecell.project_umap": {"reference.reduction": "reduction",
                              "reduction.model": "umap_reduction"},
    "truecell.project_data": {"sketched.reduction": "reduction", "umap.model": "umap_reduction"},
    "truecell.calc_perturb_sig": {"gd.class": "labels", "nt.cell.class": "nt_class",
                                  "new.assay.name": "new_assay"},
    "truecell.run_mixscape": {"nt.class.name": "nt_class", "new.class.name": "new_class"},
    "truecell.aggregate_expression": {"return.seurat": "return_object"},
    "truecell.average_expression": {"return.seurat": "return_object"},
    "truecell.load_xenium": {"data.dir": "path"},
    "truecell.load_visium": {"data.dir": "path", "filter.matrix": "filter_by_tissue",
                             "slice": "slice_name", "image.name": "image_resolution"},
    "truecell.load_cosmx": {"data.dir": "path"},
    "truecell.load_merscope": {"data.dir": "path"},
    "truecell.build_niche_assay": {"fov": "image", "neighbors.k": "k", "niches.k": "niches",
                                   "assay": "assay_name"},
    "truecell.find_spatially_variable_features": {"selection.method": "method"},
    "truecell.viz_dim_loadings": {"nfeatures": "n_features"},
    # The colours given per group: Seurat's `cols` and `group.colors`.
    "truecell.dim_plot": {"cols": "palette"},
    "truecell.vln_plot": {"cols": "palette"},
    "truecell.ridge_plot": {"cols": "palette"},
    "truecell.feature_scatter": {"cols": "palette"},
    "truecell.do_heatmap": {"group.colors": "palette"},
    # The colour scale of a feature.
    "truecell.feature_plot": {"cols": "colormap"},
    "truecell.image_dim_plot": {"fov": "image"},
    "truecell.image_feature_plot": {"features": "feature", "fov": "image", "cols": "cmap"},
    "truecell.spatial_dim_plot": {"images": "image", "image.scale": "resolution"},
    "truecell.spatial_feature_plot": {"features": "feature", "images": "image",
                                      "image.scale": "resolution"},
}

#: Arguments that change what is printed, never what is computed.
IGNORED: frozenset[str] = frozenset({"verbose"})

#: (function, argument) -> why the two defaults are the same value spelled
#: differently. Only for a default that resolves to Seurat's at call time.
EQUIVALENT: dict[tuple[str, str], str] = {
    ("truecell.find_markers", "layer"):
        "None reads the data layer (markers._get_expression_matrix), Seurat's default.",
    ("truecell.find_all_markers", "layer"):
        "Passed through to find_markers, where None reads the data layer.",
    ("truecell.find_conserved_markers", "layer"):
        "Passed through to find_markers, where None reads the data layer.",
    ("truecell.find_markers", "max_cells_per_ident"):
        "None downsamples nothing, which is what Seurat's Inf means.",
    ("truecell.find_conserved_markers", "max_cells_per_ident"):
        "None means no limit, as Seurat's Inf does.",
    ("truecell.find_variable_features", "clip_max"):
        "None is Seurat's \"auto\", the square root of the number of cells.",
    ("truecell.find_all_markers", "max_cells_per_ident"):
        "None downsamples nothing, which is what Seurat's Inf means.",
    ("truecell.feature_plot", "layer"):
        "None reads the data layer (plotting._get_data_matrix), Seurat's default.",
    ("truecell.ridge_plot", "layer"):
        "None reads the data layer (plotting._get_data_matrix), Seurat's default.",
    ("truecell.feature_scatter", "layer"):
        "None reads the data layer (plotting._get_data_matrix), Seurat's default.",
    ("truecell.spatial_feature_plot", "layer"):
        "None reads the data layer (plotting._get_data_matrix), Seurat's default.",
    ("truecell.do_heatmap", "group_by"):
        "None groups by the active identities, which is what Seurat's 'ident' names.",
    ("truecell.load_visium", "image"):
        "Seurat's NULL reads the bundle's tissue image; truecell's True does the same.",
    ("truecell.load_visium", "image_resolution"):
        "'lowres' reads spatial/tissue_lowres_image.png, the file Seurat's image.name names.",
    ("truecell.feature_plot", "min_cutoff"):
        "None sets no lower cutoff, so the scale starts at the feature's minimum, as "
        "Seurat's NA does (#209).",
    ("truecell.feature_plot", "max_cutoff"):
        "None sets no upper cutoff, which is what Seurat's NA means.",
    ("truecell.image_feature_plot", "min_cutoff"):
        "None sets no lower cutoff: each image's scale starts at its cells' minimum, as "
        "Seurat's NA does (#278).",
    ("truecell.image_feature_plot", "max_cutoff"):
        "None sets no upper cutoff, which is what Seurat's NA means.",
    ("truecell.spatial_feature_plot", "min_cutoff"):
        "None sets no lower cutoff: each panel's scale starts at its spots' minimum, as "
        "Seurat's NA does (#278).",
    ("truecell.spatial_feature_plot", "max_cutoff"):
        "None sets no upper cutoff, which is what Seurat's NA means.",
    ("truecell.find_transfer_anchors", "k_filter"):
        "None skips the anchor filter, as Seurat's NA does (FindAnchors tests "
        "!is.na(k.filter)).",
    ("truecell.transfer_data", "weight_reduction"):
        "None is the space of the anchors: Seurat's 'pcaproject' for anchors found with it, and "
        "'cca' for the others, where Seurat's default stops.",
    ("truecell.find_clusters", "n_start"):
        "None is 10 for algorithms 1-3. For Leiden it is one run, because Seurat's "
        "FindClusters does not pass n.start to RunLeiden.",
}

#: (function, argument) -> why truecell's default differs from Seurat's.
KNOWN_DIVERGENCES: dict[tuple[str, str], str] = {
    # -- Kept on purpose.
    ("truecell.run_tsne", "seed"):
        "R's random-number stream cannot be reproduced in Python, so no seed makes the "
        "embedding match Seurat's; 42 is truecell's convention.",
    ("truecell.hto_demux", "nstarts"):
        "Only read when kfunc='kmeans', and the default kfunc, 'clara', never uses it; "
        "truecell keeps that k-means path at 10 restarts.",
    ("truecell.sctransform", "assay"):
        "Seurat names 'RNA' outright; truecell's None is the active assay, which is "
        "'RNA' unless it was changed.",
    ("truecell.fetch_residuals", "umi_assay"):
        "Seurat names 'RNA' outright; truecell's None is the assay the models were "
        "fitted on, which each model records.",
    ("truecell.get_residual", "umi_assay"):
        "Seurat names 'RNA' outright; truecell's None is the assay the models were "
        "fitted on, which each model records.",
    ("truecell.find_conserved_markers", "assay"):
        "Seurat names 'RNA' outright; truecell's None is the active assay, which is "
        "'RNA' unless it was changed.",
    ("truecell.create_assay_object", "key"):
        "Seurat's NULL leaves the key to be set from the assay name when the assay is "
        "added to an object; truecell's factory takes the key up front.",
    ("truecell.calc_perturb_sig", "assay"):
        "Seurat's NULL means DefaultAssay(object); truecell names 'RNA', the vignette's.",
    ("truecell.calc_perturb_sig", "num_neighbors"):
        "Seurat's NULL stops with 'Please specify number of nearest neighbors to "
        "consider'; truecell supplies the vignette's 20.",
    ("truecell.mixscape_lda", "de_assay"):
        "Seurat's assay = NULL means DefaultAssay(object); truecell names 'RNA'.",
    ("truecell.map_query", "reduction_model"):
        "Seurat's NULL skips the UMAP projection; truecell projects onto 'umap' "
        "unless told otherwise.",
    ("truecell.project_data", "umap_reduction"):
        "Seurat's NULL skips the UMAP projection; truecell projects the sketch's "
        "'umap' when it holds a fitted model, unless project_umap=False.",
    ("truecell.calc_perturb_sig", "labels"):
        "Seurat names 'guide_ID'; truecell names 'gene', the column the Mixscape "
        "vignette passes as gd.class.",
    ("truecell.spatial_dim_plot", "resolution"):
        "Seurat's 'lowres' scales the spots to the low-resolution image; truecell's "
        "None scales them to the image load_visium read, which is that one unless "
        "image_resolution='hires' was passed or the bundle has no low-resolution image.",
    ("truecell.spatial_feature_plot", "resolution"):
        "Seurat's 'lowres' scales the spots to the low-resolution image; truecell's "
        "None scales them to the image load_visium read, which is that one unless "
        "image_resolution='hires' was passed or the bundle has no low-resolution image.",

    # -- Arguments Seurat gives a default and truecell requires.
    ("truecell.find_markers", "ident_1"):
        "Seurat's NULL fails ValidateCellGroups, so it is required in practice in both.",
    ("truecell.run_spca", "graph"):
        "Seurat's NULL stops with 'Graph is not provided'; required in both.",
    ("truecell.mixscape_heatmap", "ident_1"):
        "Seurat's NULL fails inside FindMarkers; required in both.",
    ("truecell.plot_perturb_score", "target_gene_ident"):
        "Seurat's NULL only prints 'Please provide name of target gene class to "
        "plot'; truecell makes it required.",
    ("truecell.do_heatmap", "features"):
        "Seurat's NULL falls back to VariableFeatures(object); truecell requires "
        "the features.",
    ("truecell.find_integration_anchors", "objects"):
        "Seurat's NULL fails (FindIntegrationAnchors() stops on its first index); "
        "required in both.",
    ("truecell.integrate_data", "normalization_method"):
        "Seurat's 'LogNormalize' corrects `data` whatever the anchors were found with; "
        "truecell's None follows the anchors, which are 'LogNormalize' unless asked otherwise.",
    ("truecell.integrate_data", "dims"):
        "Seurat uses 1:30 whatever dimensions the anchors were found in; truecell's None uses "
        "those up to the anchors' last, so that one choice of dims holds for both steps.",
    ("truecell.find_transfer_anchors", "npcs"):
        "Seurat computes 30 components unless told otherwise, and uses only those dims names. "
        "The PCA is exact here, so the rest change nothing: None computes what dims needs.",
    ("truecell.integrate_embeddings", "reduction"):
        "Seurat's reductions = NULL stops ('number of cells in the reduction "
        "provided (0)'); required in both.",

    # -- Plotting choices, kept by decision (2026-09-12). ggplot2 sizes points in
    #    millimetres and matplotlib in points squared, so no size compares.
    ("truecell.dim_plot", "pt_size"):
        "Units differ: ggplot2 millimetres from AutoPointSize, matplotlib points squared.",
    ("truecell.dim_plot", "label"):
        "Plotting choice: truecell labels the groups unless told not to.",
    ("truecell.dim_plot", "label_size"):
        "Units differ: None scales with the theme; Seurat's 4 is ggplot2 millimetres.",
    ("truecell.dim_plot", "sizes_highlight"):
        "Units differ: None is Seurat's 1, a ggplot2 size, in matplotlib's points squared.",
    ("truecell.feature_plot", "label_size"):
        "Units differ: None scales with the theme; Seurat's 4 is ggplot2 millimetres.",
    ("truecell.dot_plot", "scale_min"):
        "Seurat's NA makes the plot's smallest percentage no dot at all; truecell's 0 gives a "
        "size the same meaning in every plot, and None is Seurat's.",
    ("truecell.dot_plot", "scale_max"):
        "Seurat's NA makes the plot's largest percentage the largest dot; truecell's 100 gives "
        "a size the same meaning in every plot, and None is Seurat's.",
    ("truecell.dim_plot", "alpha"):
        "Plotting choice: points at 0.7 opacity show where they overlap.",
    ("truecell.dim_plot", "reduction"):
        "Seurat's NULL takes umap, then tsne, then pca; truecell defaults to 'umap'.",
    ("truecell.feature_plot", "pt_size"):
        "Units differ: ggplot2 millimetres, matplotlib points squared.",
    ("truecell.feature_plot", "order"):
        "Plotting choice: truecell draws the highest-expressing cells last, so they "
        "are not hidden.",
    ("truecell.feature_plot", "reduction"):
        "Seurat's NULL takes umap, then tsne, then pca; truecell defaults to 'umap'.",
    ("truecell.feature_scatter", "pt_size"):
        "Units differ: ggplot2 millimetres, matplotlib points squared.",
    ("truecell.image_dim_plot", "size"):
        "Units differ: ggplot2 millimetres, matplotlib points squared.",
    ("truecell.image_feature_plot", "size"):
        "Units differ: ggplot2 millimetres, matplotlib points squared.",
    ("truecell.spatial_dim_plot", "alpha"):
        "Seurat's c(1, 1) is a range for alpha scaled by value; truecell takes one alpha.",
    ("truecell.spatial_feature_plot", "alpha"):
        "Seurat's c(1, 1) is a range for alpha scaled by value; truecell takes one alpha.",
}

#: (function, argument) -> what a Seurat default written as an expression this
#: comparison does not evaluate resolves to, and how truecell's compares. A new
#: one fails the test, so no default goes unread without a line here.
UNEVALUATED: dict[tuple[str, str], str] = {
    ("truecell.sctransform", "clip_range"):
        "c(-sqrt(ncol/30), sqrt(ncol/30)): truecell's None clips at the same "
        "+-sqrt(N/30) for N cells.",
    ("truecell.run_umap", "assay"):
        "DefaultAssay(object): truecell's None is the active assay.",
    ("truecell.find_neighbors", "compute_snn"):
        "!return.neighbor: truecell's None becomes not return_neighbor.",
    ("truecell.map_query", "projectumap_args"):
        "list(): truecell's None passes no arguments either.",
    ("truecell.find_conserved_markers", "meta_method"):
        "metap::minimump, the function: truecell's 'minimump' names the same method.",
    ("truecell.multiseq_demux", "qrange"):
        "seq(0.1, 0.9, by = 0.05): truecell's None sweeps the same 17 quantiles.",
    # Plotting choices, as the ones in KNOWN_DIVERGENCES: these differ.
    ("truecell.feature_plot", "colormap"):
        "if (blend) ... else c('lightgrey', 'blue'): lightgrey to blue for one feature; "
        "truecell's 'YlOrRd' is another colour scale, a plotting choice.",
    ("truecell.image_feature_plot", "cmap"):
        "if (isTRUE(blend)) ... else c('lightgrey', 'firebrick1'): lightgrey to red for "
        "one feature; truecell's 'viridis' is another colour scale, a plotting choice.",
}


# ---------------------------------------------------------------------------
# Reading the two sides
# ---------------------------------------------------------------------------

_MISSING = object()


@dataclass(frozen=True)
class Unparsed:
    """A default this comparison does not evaluate, such as ``ncol(x)``."""

    text: str


@dataclass(frozen=True)
class Seq:
    """R's ``a:b``, 1-based and inclusive: Python's ``range(a - 1, b)``."""

    first: int
    last: int


@dataclass(frozen=True)
class Choice:
    """``c("a", "b")``: an argument resolved by ``match.arg``, whose default is ``"a"``,
    or a vector of strings, which a Python default can give whole as a tuple."""

    items: tuple[str, ...]

    @property
    def first(self) -> str:
        return self.items[0]


class _NotAvailable:
    """R's ``NA``. It equals no Python default: ``None`` meaning "no value" is the
    usual reading, but whether it means what Seurat's ``NA`` does is for
    :data:`EQUIVALENT` to say."""

    def __repr__(self) -> str:
        return "NA"


NA = _NotAvailable()


def _split_top_level(text: str) -> list[str]:
    """Split ``text`` on the commas that are not inside brackets or quotes."""
    parts, depth, current, quote = [], 0, "", None
    for ch in text:
        if quote:
            current += ch
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            current += ch
        elif ch in "([":
            depth += 1
            current += ch
        elif ch in ")]":
            depth -= 1
            current += ch
        elif ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts


#: The escapes R's deparse() writes inside a string literal.
_R_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "0": "\0", "\\": "\\", '"': '"'}


def r_value(text: str | None):
    """A deparsed R default as a Python value, or :class:`Unparsed`."""
    if text is None:
        return _MISSING
    text = text.strip()
    literals = {"TRUE": True, "T": True, "FALSE": False, "F": False, "NULL": None,
                "Inf": math.inf, "-Inf": -math.inf, "NA": NA, "NA_integer_": NA,
                "NA_real_": NA, "NA_character_": NA}
    if text in literals:
        return literals[text]
    if (m := re.fullmatch(r'"(.*)"', text)):
        # deparse() writes a tab as the two characters \t, a quote as \", and so on.
        return re.sub(r'\\(.)', lambda e: _R_ESCAPES.get(e.group(1), e.group(1)), m.group(1))
    if re.fullmatch(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?L?", text):
        return float(text.rstrip("L"))
    if (m := re.fullmatch(r"(\d+)L?\s*:\s*(\d+)L?", text)):
        return Seq(int(m.group(1)), int(m.group(2)))
    if (m := re.fullmatch(r"(-?[\d.]+)\s*/\s*([\d.]+)", text)):
        return float(m.group(1)) / float(m.group(2))
    if (m := re.fullmatch(r"c\((.*)\)", text)):
        items = [r_value(x) for x in _split_top_level(m.group(1))]
        if items and all(isinstance(x, str) for x in items):
            return Choice(tuple(items))
        if items and all(isinstance(x, (bool, float)) for x in items):
            return tuple(items)
    return Unparsed(text)


def py_value(default):
    """A Python signature default in the same terms as :func:`r_value`."""
    if default is inspect.Parameter.empty:
        return _MISSING
    if default is None or isinstance(default, (bool, str)):
        return default
    if isinstance(default, range) and default.step == 1 and len(default):
        return Seq(default.start + 1, default.stop)       # 0-based → R's a:b
    if isinstance(default, (int, float)):
        return float(default)
    if isinstance(default, (tuple, list)) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in default):
        return tuple(float(x) for x in default)
    if isinstance(default, (tuple, list)) and default and all(isinstance(x, str) for x in default):
        return tuple(default)
    return Unparsed(repr(default))


def _same(r, py) -> bool:
    if isinstance(r, Choice):
        r = r.items if isinstance(py, tuple) else r.first
    if isinstance(r, Seq):
        if isinstance(py, float):
            # A count: truecell's `dims=30` means the first 30, Seurat's 1:30.
            return r.first == 1 and py == r.last
        if isinstance(py, tuple):
            # 1-based indices, as the plotting functions take them.
            return py == tuple(float(i) for i in range(r.first, r.last + 1))
    if isinstance(r, float) and isinstance(py, float):
        return r == py or math.isclose(r, py, rel_tol=1e-12, abs_tol=0.0)
    if isinstance(r, tuple) and isinstance(py, tuple):
        return len(r) == len(py) and all(_same(a, b) for a, b in zip(r, py))
    return type(r) is type(py) and r == py


def _python_function(dotted: str):
    module, name = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mismatch:
    function: str
    argument: str
    r_default: str
    py_default: str
    kind: str          # "different" | "python requires it"

    @property
    def key(self) -> tuple[str, str]:
        return (self.function, self.argument)

    def __str__(self) -> str:
        return (f"{self.function.split('.')[-1]}({self.argument}): "
                f"Seurat {self.r_default}, truecell {self.py_default} [{self.kind}]")


def load_reference(path: Path = REFERENCE) -> dict:
    return json.loads(Path(path).read_text())


def compare(reference: dict) -> tuple[list[Mismatch], dict]:
    """Every shared argument whose defaults differ, plus what was not compared.

    Not a mismatch: an argument only one side has, a default truecell supplies
    where R has none (a call that runs in R already passes it), and a default
    either side spells in a form this does not evaluate. The last two kinds are
    returned by name in ``stats``: ``"unevaluated"`` holds ``(function,
    argument, R default, truecell default)`` for each default not evaluated, and
    ``"not_ported"`` ``(function, R argument)`` for each Seurat argument with no
    truecell parameter.
    """
    formals = reference["functions"]
    mismatches: list[Mismatch] = []
    stats: dict = {"functions": 0, "compared": 0, "unparsed": 0,
                   "unevaluated": [], "not_ported": [], "collisions": []}
    for dotted, specs in FUNCTIONS.items():
        params = inspect.signature(_python_function(dotted)).parameters
        merged: dict[str, str | None] = {}
        for spec in specs:
            declared = formals.get(spec)
            if isinstance(declared, dict):
                for name, text in declared.items():
                    merged.setdefault(name, text)
        stats["functions"] += 1
        renames = {**RENAMES, **FUNCTION_RENAMES.get(dotted, {})}
        target = {name: renames.get(name, name.replace(".", "_").lower()) for name in merged}
        stats["collisions"] += _collisions(dotted, merged, target, renames, params)
        for r_name, text in merged.items():
            if r_name in ("...", "object") or r_name in IGNORED:
                continue
            py_name = target[r_name]
            if py_name not in params:
                stats["not_ported"].append((dotted, r_name))
                continue
            if _is_alias(r_name, merged, target, renames):
                # A renamed alias beside the formal it renames, as the deprecated
                # `slot` sits beside `layer`: the real formal holds the default.
                continue
            r, py = r_value(text), py_value(params[py_name].default)
            if r is _MISSING:
                continue
            if isinstance(r, Unparsed) or isinstance(py, Unparsed):
                stats["unparsed"] += 1
                stats["unevaluated"].append(
                    (dotted, py_name, text, repr(params[py_name].default)))
                continue
            stats["compared"] += 1
            py_text = repr(params[py_name].default)
            if py is _MISSING:
                mismatches.append(Mismatch(dotted, py_name, text, "(required)", "python requires it"))
            elif not _same(r, py):
                mismatches.append(Mismatch(dotted, py_name, text, py_text, "different"))
    return mismatches, stats


def _is_alias(r_name: str, merged: dict, target: dict, renames: dict) -> bool:
    """``r_name`` is a :data:`DEPRECATED_ALIASES` alias beside the formal it renames."""
    return r_name in DEPRECATED_ALIASES and renames[r_name] == RENAMES.get(r_name) and any(
        other not in renames and target[other] == target[r_name] for other in merged)


def _collisions(dotted: str, merged: dict, target: dict, renames: dict,
                params) -> list[tuple[str, str, tuple[str, ...]]]:
    """truecell parameters that two Seurat arguments map to, other than an alias
    beside its formal. A rename that lands on another formal's name would
    otherwise leave one of the two unread."""
    by_target: dict[str, list[str]] = {}
    for r_name in merged:
        if r_name in ("...", "object") or r_name in IGNORED or target[r_name] not in params:
            continue
        by_target.setdefault(target[r_name], []).append(r_name)
    return [(dotted, py_name, tuple(names)) for py_name, names in sorted(by_target.items())
            if len([n for n in names if not _is_alias(n, merged, target, renames)]) > 1]


def missing_functions(reference: dict) -> list[str]:
    """R functions the reference could not find, and truecell functions that do not exist."""
    problems = [spec for specs in FUNCTIONS.values() for spec in specs
                if not isinstance(reference["functions"].get(spec), dict)]
    for dotted in FUNCTIONS:
        try:
            _python_function(dotted)
        except (ImportError, AttributeError):
            problems.append(dotted)
    return problems


def unexplained(mismatches: list[Mismatch]) -> list[Mismatch]:
    return [m for m in mismatches if m.key not in EQUIVALENT and m.key not in KNOWN_DIVERGENCES]


def stale(mismatches: list[Mismatch]) -> list[tuple[str, str]]:
    live = {m.key for m in mismatches}
    return sorted(k for k in (*EQUIVALENT, *KNOWN_DIVERGENCES) if k not in live)


def unlisted_unevaluated(stats: dict) -> list[tuple[str, str, str, str]]:
    """Defaults this does not evaluate that :data:`UNEVALUATED` does not name."""
    return [u for u in stats["unevaluated"] if (u[0], u[1]) not in UNEVALUATED]


def stale_unevaluated(stats: dict) -> list[tuple[str, str]]:
    """:data:`UNEVALUATED` entries for a default that is now evaluated, or gone."""
    live = {(u[0], u[1]) for u in stats["unevaluated"]}
    return sorted(k for k in UNEVALUATED if k not in live)


def load_not_ported(path: Path = NOT_PORTED) -> dict[str, dict[str, str | None]]:
    """The recorded Seurat arguments with no truecell parameter, with any reason."""
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def not_ported_changes(reference: dict, stats: dict, recorded: dict) -> dict[str, list]:
    """How the live arguments without a counterpart differ from the recorded list.

    ``"new"``: not recorded. ``"unknown"``: recorded for an argument the
    function's Seurat formals do not have. ``"ported"``: recorded, but truecell
    now has the parameter. Each fails the test. A ported entry left in place
    would let a later rename of the parameter pass unread, as the old name would
    still be on the list.
    """
    live = set(stats["not_ported"])
    listed = {(f, a) for f, args in recorded.items() for a in args}
    formals = reference["functions"]
    declared = {f: {a for spec in FUNCTIONS.get(f, ()) if isinstance(formals.get(spec), dict)
                    for a in formals[spec]} for f in recorded}
    gone = listed - live
    return {"new": sorted(live - listed),
            "unknown": sorted(k for k in gone if k[1] not in declared[k[0]]),
            "ported": sorted(k for k in gone if k[1] in declared[k[0]])}


def write_not_ported(stats: dict, path: Path = NOT_PORTED) -> None:
    """Rewrite the list from the live comparison, keeping every recorded reason."""
    recorded = load_not_ported(path)
    out: dict[str, dict[str, str | None]] = {}
    for function, argument in stats["not_ported"]:
        out.setdefault(function, {})[argument] = recorded.get(function, {}).get(argument)
    out = {f: dict(sorted(args.items())) for f, args in sorted(out.items())}
    Path(path).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def refresh(path: Path = REFERENCE) -> None:
    specs = sorted({spec for specs in FUNCTIONS.values() for spec in specs})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(specs, fh)
    subprocess.run(["Rscript", str(ROOT / "tools" / "compare_defaults.R"), fh.name, str(path)],
                   check=True)
    Path(fh.name).unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh", action="store_true",
                        help="re-dump Seurat's formals into tests/data (needs R)")
    parser.add_argument("--all", action="store_true",
                        help="also list the explained differences")
    parser.add_argument("--not-ported", action="store_true",
                        help="list the Seurat arguments truecell has no parameter for")
    parser.add_argument("--write-not-ported", action="store_true",
                        help="rewrite tests/data/seurat_arguments_not_ported.json")
    args = parser.parse_args(argv)
    if args.refresh:
        refresh()
    reference = load_reference()
    mismatches, stats = compare(reference)
    if args.write_not_ported:
        write_not_ported(stats)
    recorded = load_not_ported()
    changes = not_ported_changes(reference, stats, recorded)
    print(f"Seurat {reference['versions']['Seurat']} / "
          f"SeuratObject {reference['versions']['SeuratObject']}: "
          f"{stats['functions']} functions, {stats['compared']} defaults compared, "
          f"{stats['unparsed']} not evaluated, {len(stats['not_ported'])} Seurat "
          f"arguments with no truecell parameter")
    if args.all:
        for function, argument, r_text, py_text in stats["unevaluated"]:
            why = UNEVALUATED.get((function, argument), "(not listed)")
            print(f"  unevaluated {function.split('.')[-1]}({argument}): Seurat {r_text}, "
                  f"truecell {py_text}\n              {why}")
    if args.not_ported:
        for function, argument in stats["not_ported"]:
            reason = recorded.get(function, {}).get(argument)
            print(f"  not ported  {function.split('.')[-1]}({argument})"
                  + (f": {reason}" if reason else ""))
    problems = missing_functions(reference)
    for problem in problems:
        print(f"  NOT FOUND   {problem}")
    for m in mismatches:
        if m.key in EQUIVALENT or m.key in KNOWN_DIVERGENCES:
            if args.all:
                why = EQUIVALENT.get(m.key) or KNOWN_DIVERGENCES[m.key]
                print(f"  explained   {m}\n              {why}")
        else:
            print(f"  UNEXPLAINED {m}")
    for key in stale(mismatches):
        print(f"  STALE       {key[0].split('.')[-1]}({key[1]}) no longer differs; remove its entry")
    for function, argument, r_text, py_text in unlisted_unevaluated(stats):
        print(f"  UNREAD      {function.split('.')[-1]}({argument}): Seurat {r_text}, truecell "
              f"{py_text}; teach r_value() to read it, or say what it is in UNEVALUATED")
    for key in stale_unevaluated(stats):
        print(f"  STALE       {key[0].split('.')[-1]}({key[1]}) is evaluated now; "
              f"remove it from UNEVALUATED")
    for key in changes["new"]:
        print(f"  NEW ARG     {key[0].split('.')[-1]}({key[1]}) has no truecell parameter; map it "
              f"in FUNCTION_RENAMES or record it with --write-not-ported")
    for key in changes["unknown"]:
        print(f"  NO SUCH ARG {key[0].split('.')[-1]}({key[1]}) is listed as not ported but "
              f"Seurat has no such argument; run --write-not-ported")
    for key in changes["ported"]:
        print(f"  PORTED      {key[0].split('.')[-1]}({key[1]}) has a truecell parameter now; "
              f"run --write-not-ported to remove it from the list")
    for function, py_name, r_names in stats["collisions"]:
        print(f"  COLLISION   {function.split('.')[-1]}: {', '.join(r_names)} all map to "
              f"{py_name}; fix FUNCTION_RENAMES")
    bad = (len(unexplained(mismatches)) + len(stale(mismatches)) + len(problems)
           + len(unlisted_unevaluated(stats)) + len(stale_unevaluated(stats))
           + len(changes["new"]) + len(changes["unknown"]) + len(changes["ported"])
           + len(stats["collisions"]))
    print(f"{len(mismatches)} differences, {len(mismatches) - len(unexplained(mismatches))} explained, "
          f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
