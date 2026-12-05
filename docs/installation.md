# Installation

**Python 3.12 or newer.** CI tests 3.12, 3.13 and 3.14; 3.15 is checked weekly, with caveats below.

## From PyPI

```bash
pip install truecell
```

That gets the core: the object model, preprocessing, PCA and marker detection,
on `numpy`, `scipy`, `pandas` and `packaging` alone. Everything heavier is an
extra, and everything heavier is imported lazily — a base install imports and
runs without matplotlib, scikit-learn or umap-learn anywhere on the system.

| Extra | Adds | You need it for |
|---|---|---|
| `analysis` | statsmodels, scikit-learn, numba, umap-learn, igraph, leidenalg, matplotlib, seaborn, scikit-misc | Clustering, UMAP/t-SNE, every plot, and the `LR`/`poisson`/`mast` DE tests (`negbinom` runs on the core install) |
| `anndata` | anndata | `as_anndata` / `from_anndata` |
| `integration` | harmonypy | `run_harmony`, and `integrate_layers(method="harmony")` |
| `deseq2` | pydeseq2 | `find_markers(test_use="deseq2", ...)` |
| `all` | all of the above, plus the dev tooling | Running the test suite |

```bash
pip install "truecell[analysis]"      # what most analyses want
pip install "truecell[all]"           # everything
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install "truecell[analysis]"
```

On an Apple Silicon Mac, install into an arm64 Python. numba, which `[analysis]`
needs, publishes no Intel macOS wheels. If truecell crashes, see
[Troubleshooting](troubleshooting.md).

## An install that does not change

`pip install truecell` takes the newest release of every dependency that meets
truecell's minimum versions. The scientific Python libraries all work this way,
which is what lets truecell share an environment with scanpy or anndata, but it
means a new numpy or pandas reaches you the day it is released. Two CI jobs watch
for that: one installs the newest of everything each week and runs the test
suite, and one does the same with the oldest versions the minimums allow, so a
break is usually found here first and fixed in a patch release.

For an analysis you want to re-run unchanged, install the exact versions a
release was tested with. Each release from 2.1.0 on carries a `constraints.txt`,
its `uv.lock` exported for pip. Put the release in both places:

```bash
pip install "truecell[analysis]==X.Y.Z" \
    -c https://raw.githubusercontent.com/GenomicAI/truecell/vX.Y.Z/constraints.txt
```

A constraints file only fixes the version of whatever gets installed and adds
nothing of its own, so the same file works with any set of extras. `uv pip
install` takes `-c` too. Record what you ran with `truecell.show_versions()`.

## From source

A source checkout gets you `main`, including anything merged since the latest
[PyPI release](https://pypi.org/project/truecell/). [The changelog](CHANGELOG.md)
lists that work under **Unreleased**.

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv sync --all-extras --locked
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

`uv sync --locked` installs the exact versions in `uv.lock` — the same ones CI
tests against. Use it rather than `uv pip install -e ".[all]"`, which resolves
fresh against the `>=` floors and can hand you a different scientific stack than
the one the committed tutorial figures were drawn with. UMAP is the visible
case: its layout moves across an umap-learn/scikit-learn/NumPy step even when
every number the tutorial checks is unchanged, because clustering runs off the
SNN graph and the embedding is only ever displayed.

A source checkout is also what the [tutorials](tutorials/README.md) expect: each
one is a script in `tutorials/` next to the R script it is checked against.

## Why the floor is 3.12

`requires-python` tracks [SPEC 0](https://scientific-python.org/specs/spec-0000/)
— three years past each Python release — because numpy, scipy, pandas and
scikit-learn are what actually constrain this package, and that is the calendar
they keep. It is stricter than CPython's own EOL schedule, which would have held
3.11 until October 2027.

Published releases stay installable on the versions they declared: on 3.10 or
3.11, `pip` resolves to **0.2.0**, the last release with `>=3.10`. Nothing breaks
retroactively.

**3.14** works with everything, including `truecell[integration]`. It needs
`harmonypy` 2.1.0, the first release with cp314 wheels (2.0.0 and earlier stop at
cp313, so a 3.14 install built them from source, needing BLAS and a CMake-fetched
armadillo, or let the resolver backtrack to harmonypy 0.2.0 and its torch/CUDA
stack). The `integration` extra now asks for 2.1.0 on 3.14 and later, and nothing
changes on 3.12 and 3.13.

**3.15** runs the core and `truecell[analysis]`, and a weekly job installs both
from freshly resolved dependencies and runs the test suite. Three things are not
there yet:

- the `anndata` and `deseq2` extras, because `h5py` has no 3.15 wheel;
- the `integration` extra, because `harmonypy` has none either, so it builds from
  source (BLAS and CMake) where it builds at all;
- the lock, `uv.lock` and `constraints.txt`: about twenty of the locked versions,
  numpy, scipy, pandas and scikit-learn among them, have no 3.15 wheel, so a
  pinned install is not possible. Install without `-c constraints.txt`.

## R, for the comparisons

Nothing in `truecell` needs R. The R side is only for reproducing the
[fidelity checks](fidelity.md) yourself — each tutorial ships a `*_verify.R`
that runs the same analysis under Seurat and writes the numbers the Python
script compares against.

```r
install.packages("Seurat")            # 5.5.1 is what the references were taken on
install.packages("remotes")
remotes::install_github("satijalab/seurat-data")
```

Four tutorials need more: `harmony` for integration, `MAST` and `DESeq2`
(Bioconductor) for two of the DE tests, and `BPCells` for the out-of-core
comparison.

Two packages change what Seurat computes just by being installed. The references
were taken **with** `presto`, which Seurat's Wilcoxon test uses when it finds it,
and **without** `glmGamPoi`, which `SCTransform` would otherwise switch to. Match
both, or expect Seurat's side of those comparisons to move.
