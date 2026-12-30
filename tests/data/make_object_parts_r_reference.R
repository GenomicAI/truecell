# Seurat's answers for the helpers that read, set or pick a part of an object, for the
# spatial containers and for Leiden, for tests/test_object_parts_vs_seurat.py.
#
#   Rscript tests/data/make_object_parts_r_reference.R
#
# Written with Seurat 6.0.1. Crop, Overlay and Simplify need the package sf, and FindClusters'
# default Leiden needs leidenbase. renv.lock has neither, so their versions are in `beside`.
suppressPackageStartupMessages({ library(Seurat); library(Matrix); library(jsonlite) })
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
options(Seurat.object.assay.version = "v5", warn = -1)
quiet <- function(x) suppressWarnings(suppressMessages(x))
stops <- function(x) tryCatch({ quiet(x); "no error" }, error = conditionMessage)
levelled <- function(i) list(cells = as.character(i), levels = I(levels(i)))
plain <- function(m) list(rows = I(rownames(m)), cols = I(colnames(m)), values = unname(as.matrix(m)))

# ---- an object with awkward identities -----------------------------------------------------
set.seed(4)
n <- 90; g <- 40
genes <- sprintf("g%02d", 1:g); cells <- sprintf("c%02d", 1:n)
X <- matrix(rpois(n * g, rep(c(.2, 1, 3, 8), each = 10)), g, n, dimnames = list(genes, cells))
X[1, ] <- 0
X[31:35, 1:30] <- X[31:35, 1:30] + rpois(150, 9)
group <- rep(c("10", "2", "B cell", "a"), length.out = n); group[n] <- "rare"
labelled <- ifelse(1:n %% 7 == 0, NA, group)
score <- round(sin(1:n), 6)
sample <- rep(c("s2", "s1"), c(50, 40))
o <- quiet(CreateSeuratObject(as(X, "dgCMatrix")))
o$group <- group; o$labelled <- labelled; o$score <- score; o$sample <- sample
o <- quiet(ScaleData(NormalizeData(o, verbose = FALSE), features = genes[3:30], verbose = FALSE))
set.seed(5)
pca <- matrix(round(rnorm(n * 3), 6), n, 3, dimnames = list(cells, paste0("PC_", 1:3)))
load <- matrix(round(rnorm(20 * 3), 6), 20, 3, dimnames = list(genes[5:24], paste0("PC_", 1:3)))
o[["pca"]] <- quiet(CreateDimReducObject(pca, loadings = load, stdev = c(3, 2, 1), key = "PC_", assay = "RNA"))
snn <- as(crossprod(X[31:40, ] > 8) / 10, "dgCMatrix")
o[["RNA_snn"]] <- quiet(as.Graph(snn)); DefaultAssay(o[["RNA_snn"]]) <- "RNA"
Idents(o) <- "group"

named <- o; Idents(named) <- "labelled"
part <- o; Idents(part, cells = cells[2:3]) <- "new"
numbered <- o; Idents(numbered) <- rep(c(3, 20, 1), 30)
identities <- list(
  start = levelled(Idents(o)), missing = levelled(Idents(named)),
  some = levelled(Idents(part)), numbers = levelled(Idents(numbered)),
  dropped = levelled(Idents(droplevels(subset(o, idents = c("2", "a"))))),
  relevelled = { q <- o; levels(q) <- c("rare", "a", "B cell", "2", "10"); levelled(Idents(q)) },
  reordered = levelled(Idents(ReorderIdent(o, var = "score"))),
  reordered_gene = levelled(Idents(ReorderIdent(o, var = "g32"))),
  reordered_dim = levelled(Idents(ReorderIdent(o, var = "PC_1"))),
  reordered_max = levelled(Idents(ReorderIdent(o, var = "score", afxn = max))))

picked <- list(
  two = WhichCells(o, idents = c("2", "10")), order = WhichCells(o, cells = cells[c(9, 3)]),
  both = WhichCells(o, cells = cells[c(9, 2, 6, 3)], idents = "2"),
  unknown = stops(WhichCells(o, idents = c("2", "zz"))))

s <- quiet(subset(o, idents = c("2", "10")))
b <- quiet(o[genes[c(7, 3)], cells[c(9, 3)]])
subsets <- list(
  cells = colnames(quiet(subset(o, cells = cells[c(9, 3)]))),
  genes = rownames(quiet(subset(o, features = genes[c(7, 3)]))),
  bracket = dimnames(b), levels = I(levels(s)), embeddings = plain(Embeddings(s, "pca")[1:3, ]),
  loadings = rownames(Loadings(quiet(subset(o, features = genes[c(7, 3, 6)])), "pca")))

add <- RenameCells(o, add.cell.id = "x"); new <- RenameCells(o, new.names = paste0("n", 1:n))
renamed <- list(add = colnames(add), new = colnames(new), reduction = rownames(Embeddings(add, "pca")),
                graph = rownames(new[["RNA_snn"]]), repeated = stops(RenameCells(o, new.names = rep("n", n))))

# ---- layers --------------------------------------------------------------------------------
a <- o[["RNA"]]
halves <- quiet(split(a, f = sample))
joined <- quiet(JoinLayers(halves))
b <- a; LayerData(b, layer = "part") <- LayerData(a, "data")[5:9, 3:20]
v <- a; VariableFeatures(v) <- genes[c(9, 2)]
d <- a; DefaultLayer(d) <- "data"
small <- LayerData(a, layer = "data", cells = cells[c(3, 9)], features = genes[c(7, 32)])
dense <- quiet(CastAssay(a, to = "matrix"))
layers <- list(
  whole = Layers(a), halves = sort(Layers(halves)), counts = Layers(halves, search = "counts"),
  joined = sort(Layers(joined)), joined_same = identical(LayerData(joined, "counts")[genes, cells], LayerData(a, "counts")),
  half_cells = Cells(halves, layer = "counts.s1"), all_cells = Cells(halves),
  scaled = Features(a, layer = "scale.data"), all_features = Features(a), small = plain(small),
  part = dimnames(LayerData(b, "part")), with_part = Layers(b), variable = VariableFeatures(v),
  default = DefaultLayer(a), default_set = DefaultLayer(d),
  dense = c(class(LayerData(dense, "counts"))[1], class(LayerData(a, "counts"))[1]),
  keys = unname(Key(o)[c("RNA", "pca")]), names = names(o))
diet <- function(...) {
  d <- quiet(DietSeurat(o, ...))
  list(layers = I(Layers(d)), reductions = I(as.character(Reductions(d))), graphs = I(as.character(names(d@graphs))),
       size = dim(d))
}
diets <- list(plain = diet(), counts = diet(layers = "counts"), kept = diet(dimreducs = "pca", graphs = "RNA_snn"),
              genes = diet(features = genes[c(7, 3)]))
empty <- list(none = IsMatrixEmpty(matrix(0, 0, 0)), missing = IsMatrixEmpty(matrix(NA)),
              no_columns = IsMatrixEmpty(matrix(0, 2, 0)), no_rows = IsMatrixEmpty(matrix(0, 0, 2)),
              zeros = IsMatrixEmpty(matrix(0, 2, 2)), one = IsMatrixEmpty(matrix(0, 1, 1)))
m <- LogMap(paste0("v", 1:5)); m[["a"]] <- c("v4", "v2"); m[["b"]] <- c("v1", "v2")
logmap <- list(a = m[["a"]], b = m[["b"]], both = intersect(m), dropped = rownames(droplevels(m)))
cutoffs <- list(values = c(0, 0, 1, 2, 3, 5, 9), q10 = SetQuantile("q10", c(0, 0, 1, 2, 3, 5, 9)),
                q90 = SetQuantile("q90", c(0, 0, 1, 2, 3, 5, 9)), number = SetQuantile("2.5", 1:3))

# ---- spatial containers --------------------------------------------------------------------
xy <- data.frame(x = c(1, 2, 3, 4, 5, 2.5, 4.2, 3.8), y = c(1, 3, 2, 5, 4, 2, 1.1, 1.6), cell = cells[1:8])
square <- function(x, y, w, h, cell) data.frame(x = x + w * c(-1, 1, 1, -1), y = y + h * c(-1, -1, 1, 1), cell = cell)
# c02 crosses the box (x 1.8 to 4, y 1.5 to 3.5) with no corner in it, c03 has one, c06 is
# inside, c05 only touches its corner, and c04 is away from it.
rings <- do.call(rbind, Map(square, c(1, 2, 3.8, 4.5, 4.5, 2.8), c(1, 2.5, 3.4, 5, 4, 2.2),
                            c(.3, 2.5, .5, .4, .5, .2), c(.3, .2, .4, .4, .5, .3), cells[1:6]))
round_one <- data.frame(x = round(cos(1:24 / 24 * 2 * pi), 6), y = round(sin(1:24 / 24 * 2 * pi), 6), cell = "z")
spots <- data.frame(x = c(1.8, 2.2, 3.9, 4.4, 2.2), y = c(1.5, 2.2, 3.4, 3, 5), gene = c("A", "A", "B", "B", "A"))
points <- CreateCentroids(xy); shapes <- CreateSegmentation(rings); circle <- CreateSegmentation(round_one)
fov <- CreateFOV(xy, type = "centroids", assay = "RNA")
outlined <- CreateFOV(rings, type = "segmentation", assay = "RNA")
marked <- CreateFOV(xy, type = "centroids", molecules = CreateMolecules(spots), assay = "RNA")
where <- function(x) { t <- GetTissueCoordinates(x); list(x = t$x, y = t$y, cell = as.character(t$cell)) }
box <- list(x = c(1.8, 4), y = c(1.5, 3.5))
region <- CreateSegmentation(data.frame(x = c(1.8, 4, 4, 1.8), y = c(1.5, 1.5, 3.5, 3.5), cell = "r"))
crop <- function(f, coords = "tissue") quiet(Crop(f, x = box$x, y = box$y, coords = coords))
in_box <- crop(marked)
both <- list(a = points, b = shapes)
spatial <- list(
  xy = xy, rings = rings, round_one = round_one, spots = spots, box = box,
  radius = Radius(points), theta = Theta(points), given = c(Radius(CreateCentroids(xy, radius = 2)), Theta(CreateCentroids(xy, theta = 45))),
  centres = where(as(shapes, "Centroids")), outline = where(shapes), centroid_places = where(points),
  crop = Cells(crop(fov)), crop_plot = Cells(crop(fov, "plot")), crop_outlines = Cells(crop(outlined)),
  crop_molecules = lapply(names(in_box[["molecules"]]), function(k) dim(in_box[["molecules"]][[k]]@coords)[1]),
  crop_molecule_names = names(in_box[["molecules"]]),
  overlay = Cells(quiet(Overlay(fov, region))), overlay_box = Cells(quiet(Overlay(fov, CreateFOV(xy[c(2, 3, 5), ], type = "centroids")))),
  simplified = where(quiet(Simplify(circle, tol = .1))), boundaries = Boundaries(marked),
  default = DefaultBoundary(marked), molecules = Molecules(marked), feature_names = Features(marked[["molecules"]]))
bundle <- file.path(here, "visium_h5", "spatial")
v2 <- quiet(Read10X_Image(bundle)); sf <- Read10X_ScaleFactors(file.path(bundle, "scalefactors_json.json"))
visium <- list(factors = unclass(sf), image = dim(GetImage(v2, mode = "raw")), corner = v2@image[1:3, 1:4, 1],
               sum = sum(v2@image), spots = where(v2), radius = Radius(v2[["centroids"]]))

# ---- Leiden --------------------------------------------------------------------------------
# Four blocks of 30 cells. Any two cells of blocks 1 and 2, and of 3 and 4, are as likely to
# be linked as two of one block, but more weakly: only the weights tell the four apart.
set.seed(6)
block <- rep(1:4, each = 30); near <- outer((block - 1) %/% 2, (block - 1) %/% 2, "==")
L <- matrix(runif(120^2), 120) < ifelse(near, .5, .03)
W <- L * ifelse(outer(block, block, "=="), 1, .1)
W[lower.tri(W)] <- 0; diag(W) <- 0; W <- W + t(W); diag(W) <- 1
dimnames(W) <- list(sprintf("l%03d", 1:120), sprintf("l%03d", 1:120))
graph <- quiet(as.Graph(as(W, "dgCMatrix"))); bare <- quiet(as.Graph(as((W > 0) * 1, "dgCMatrix")))
found <- function(x, ...) as.integer(as.character(quiet(FindClusters(x, algorithm = 4, resolution = 1, verbose = FALSE, ...))[[1]]))
weighted <- as.integer(leidenbase::leiden_find_partition(
  igraph::graph_from_adjacency_matrix(as(W, "dgCMatrix"), weighted = TRUE), "RBConfigurationVertexPartition",
  edge_weights = as(W, "dgCMatrix")@x, seed = 1, resolution_parameter = 1, num_iter = 10)$membership)
upper <- which(W > 0 & upper.tri(W), arr.ind = TRUE)
leiden <- list(block = block, from = upper[, 1], to = upper[, 2], weight = W[upper],
               leidenbase = found(graph), leidenbase_no_weights = found(bare),
               leidenbase_given_weights = weighted, igraph = found(graph, leiden_method = "igraph"))

out <- list(
  versions = r_versions("igraph"),
  beside = list(sf = as.character(packageVersion("sf")), leidenbase = as.character(packageVersion("leidenbase"))),
  counts = unname(X), group = group, labelled = labelled, score = score, sample = sample, pca = unname(pca), load = unname(load),
  graph = { a <- o[["RNA_snn"]]; list(cells = colnames(a), assay = DefaultAssay(a), corner = unname(as.matrix(a)[1:5, 1:8]), sum = sum(a)) },
  identities = identities, picked = picked, subsets = subsets,
  renamed = renamed, layers = layers, diets = diets, empty = empty, logmap = logmap, cutoffs = cutoffs,
  spatial = spatial, visium = visium, leiden = leiden)
path <- file.path(here, "object_parts_r_reference.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"), path)
cat(sprintf("wrote %s (%.0f KB): Seurat %s\n", basename(path), file.size(path) / 1024, out$versions$Seurat))
str(out[c("identities", "layers", "spatial", "visium", "leiden", "empty", "cutoffs", "logmap")], max.level = 2, vec.len = 6, give.attr = FALSE)
