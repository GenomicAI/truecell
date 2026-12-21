# Visium: the tutorial where Seurat is the one that's wrong

**Dataset** — 10x V1_Mouse_Brain_Sagittal_Anterior, Space Ranger 1.1.0 · 2,695 in-tissue spots (of 4,992 on the slide) × 32,285 genes
**R side** — Seurat 5.5.1 and 6.0.1 · `tutorials/visium_verify.R`
**Python side** — `tutorials/visium_tutorial.py`

---

## What this compares, and why the method changed

The sixteen tutorials before this one shared a rule: Seurat is the reference, and
a difference is truecell's defect until proved otherwise. That rule was right. It
found 29 real defects and it never once cost anything.

Here it would have introduced one.

Seurat builds the Visium field of view like this:

```r
fov <- CreateFOV(coordinates[, c("imagecol", "imagerow")],
                 type = "centroids", radius = scale.factors[["spot"]], ...)
```

and `Read10X_ScaleFactors` fills that field from `spot_diameter_fullres`. A
**diameter** goes into a slot named **radius**. Matching Seurat here means
being wrong by exactly 2×, so this tutorial *reports* the number instead of
asserting it — and proves which reading is correct without consulting either
tool.

---

## Result

**26 of 26 compared anchors match**, 17 of them exactly. Coordinates agree to
`max|dx| = max|dy| = 0` across all 2,695 spots, all four scale factors are
exact, and the tissue image's corner pixel, range and mean match to **1.74e-08** or
better, which is float32 rounding.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| truecell vs Seurat | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| compared anchors matching | **26 of 26** (17 exactly) | **26 of 26** (17 exactly) |
| spots in tissue / on the slide | 2,695 / 4,992 | 2,695 / 4,992 |
| spot coordinates, max\|dx\| = max\|dy\| | **0** | **0** |
| tissue image, corner pixel · mean | **1.68e-08** · 1.74e-08 | **1.68e-08** · 1.74e-08 |
| variable features shared | **2000 / 2000** | **2000 / 2000** |
| `variance.standardized`, head (max relative diff) | 1.0e-14 | 3.8e-14 |
| PCA stdev, head (max relative diff) | 3.2e-15 | 7.8e-15 |
| `Radius()` on the `VisiumV2` (reported, not matched) | `NULL` | a value (method added in 5.6.0) |

![the container works](figures_visium/py_02_spots_on_tissue.png)

---

## The R-side findings

### 1. `spot_diameter_fullres` is a diameter, and Seurat stores it as a radius

The Visium slide settles this. Capture spots sit on a **fixed 100 µm
centre-to-centre grid**, so the measured spacing fixes the pixel scale, and the
rest is arithmetic:

| | |
|---|---|
| measured spot spacing | 137.000 px |
| ⇒ scale | 1.3700 px/µm |
| `spot_diameter_fullres` read as a **diameter** | **65.31 µm** — 65 % of the pitch |
| read as a **radius** | **130.62 µm** — overlaps its neighbour by 31 µm |

![the geometry](figures_visium/py_01_radius_geometry.png)

Capture spots are physically distinct wells. They cannot overlap. That argument
needs no documentation and no reference implementation — and as a corroboration
rather than a premise, read as a diameter the field lands on 10x's 65 µm
reference spot to **1.0047×**.

| radius | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| Seurat | 89.47199235723474 | 89.47199235723474 |
| **truecell** | **44.73599617861737** | **44.73599617861737** |

Ratio **2.000000**. truecell keeps its value, and
`test_truecell_radius_is_half_seurats_on_purpose` pins the divergence so a later
"parity fix" cannot quietly introduce the bug.

### 2. `Radius()` returned `NULL` on a `VisiumV2` (fixed in Seurat 5.6)

```r
> Radius(img)                              # Seurat 5.5.1
NULL
> Radius(img@boundaries[["centroids"]])
[1] 89.47199
```

On 5.5.1, `methods("Radius")` listed Centroids, STARmap, SlideSeq, SpatialImage and
**VisiumV1** — there was no `Radius.VisiumV2`. The value was stored and reachable
one level down, but the accessor on Seurat 5's own current-generation Visium class
returned nothing. Seurat 5.6.0 added the method
([satijalab/seurat#10454](https://github.com/satijalab/seurat/pull/10454)); on
6.0.1 `Radius(img)` returns a rescaled value rather than the stored
`89.47199`. truecell's `VisiumV2.radius()` answered all along, and returns the
stored value.

---

## What the work found on truecell's side

### The tissue image depended on which package you had installed

`_imread` tried matplotlib and fell back to Pillow. Those do not agree:

| backend | dtype | range |
|---|---|---|
| matplotlib | float32 | 0.0667 – 0.7490 |
| Pillow | uint8 | 17 – 191 |
| R `png::readPNG` | double | 0.0667 – 0.7490 |

**255× apart, with different dtypes, from the same file** — and neither
matplotlib nor Pillow is a declared dependency of truecell, so which branch ran
was environment luck. Plotting hid it completely, because `imshow` accepts both.

Normalised to float in [0, 1]. Both backends now return bit-identical arrays,
and the image anchors match Seurat to float32 rounding. The guard that matters is not a dtype
assertion on one backend — that passes either way — but
`test_both_image_backends_return_the_same_array`, which reads the file twice and
compares, plus a third test confirming the Pillow branch is actually reached.

### Three defaults that silently disagreed with Seurat

Breaking change, made deliberately:

| | before | now | Seurat |
|---|---|---|---|
| in-tissue filter | `filter_by_tissue=False` | **`True`** | `filter.matrix = TRUE` |
| image resolution | `hires` | **`lowres`** | `tissue_lowres_image.png` |
| image key | `"spatial"` | **`"slice1"`** | `slice1` |

The last one is the one users hit: `obj.images["slice1"]` — what every ported
Seurat script writes — used to raise `KeyError`.

The filter default was invisible on this bundle, because
`filtered_feature_bc_matrix` already excludes off-tissue spots, so both tools
answered 2,695 for different reasons. Point truecell at `raw_feature_bc_matrix`
and they part, 4,992 against 2,695.

The old behaviour is still reachable:

```python
load_visium(path, image_resolution="hires", filter_by_tissue=False,
            slice_name="spatial")
```

### `GetTissueCoordinates` now returns Seurat's frame

R returns `x, y, cell` *and* sets the rownames to the cells. truecell returned
`x, y` with cell on the index — the pandas idiom, no information lost, but not
the same frame, and `coords$cell` ported from R would fail on it. Both now.

---

## The loess, which was the one real residual

Until vst's loess was ported, `variance.standardized` differed, the two tools
selected **1995 of the same 2000** variable features, and the PCA that followed
differed by 1.9e-3. Re-running that PCA on Seurat's own 2000 features brought
it to 2.49e-05 when the tutorial was written (fec3832, 20 Jul 2026), and to
4.0e-15 at e2e2f8d, the commit just before #165 (re-run against the 21 Dec Seurat
6.0.1 reference), which showed the decomposition was fine and the gap was the
five features upstream of it. The out-of-core tutorial traces that gap to the
loess: truecell fitted every point directly, while R interpolates over a
kd-tree.

With `_loess_interpolate` porting R's surface, the chain closes:

| | before | now, Seurat 5.5.1 | now, Seurat 6.0.1 |
|---|---|---|---|
| `variance.standardized`, head | reported only | **1.0e-14** (matched) | **3.8e-14** (matched) |
| variable features shared | 1995 / 2000 | **2000 / 2000** | **2000 / 2000** |
| PCA stdev, head | 1.9e-3, reported only | **3.2e-15** (matched) | **7.8e-15** (matched) |

Both former residuals are now matched anchors at 1e-12, which is the 24 → 26.

---

## Reproducing

```bash
# Python side — downloads the bundle (~64 MB) and writes anchors
python tutorials/visium_tutorial.py

# R side
Rscript tutorials/visium_verify.R

# compare
python tutorials/visium_tutorial.py --report

# figures
python tutorials/generate_visium_plots.py
```

The dataset is fetched as the **raw Space Ranger output**, not through
SeuratData. A loader can only be tested against the files it is meant to read,
and the curated `.rda` carries a built object with no `spatial/` directory. This
is Space Ranger 1.1.0, so positions arrive as the headerless
`tissue_positions_list.csv` — the older of the two layouts both
`Read10X_Image` and `load_visium` have to handle.

---

## A note on measurement

`visium_verify.R` serialises with **`digits = 22`**, not `digits = NA`:

```
digits=NA  -> 89.4719923572347    round-trips: FALSE
digits=22  -> 89.47199235723474   round-trips: TRUE
```

`NA` writes 15 significant digits, which does not round-trip a double. The 4.26e-14
gap that leaves is larger than several residuals under test. In the out-of-core
tutorial that floor produced three "findings" that were not real, and the fix
applied then — moving from `round(x, 10)` to `digits = NA` — was an improvement
rather than a cure. `lazy_bpcells_verify.R` still carries it; every tolerance
there sits well above 1e-14 so no conclusion changes, but it is worth correcting.

The first run of this comparison reported the scale factors as differing, for
precisely that reason. They are exact. The tutorial now compares against the
source `scalefactors_json.json` rather than against R's re-serialisation of it.
