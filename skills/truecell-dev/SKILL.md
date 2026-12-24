---
name: truecell-dev
description: Use when contributing to the truecell package itself rather than using it — running the test suite, ruff and mypy, building the docs site, writing or re-running a tutorial's R-comparison, adding a declared band, and the repo's release and changelog conventions. Carries the project's verification standard, which is stricter than "the tests pass".
---

# Developing truecell

For working **on** the package. To use it, load `truecell` instead.

Repo: <https://github.com/GenomicAI/truecell> · Python 3.12+ · hatchling · MIT.

## Setup

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv sync --all-extras --locked
source .venv/bin/activate
```

**`--locked`, not `uv pip install -e ".[all]"`.** The lock is what CI installs
and what the committed tutorial figures were drawn with; resolving fresh gives
you a different scientific stack and the figures move for reasons no anchor
reports. Regenerate figures only from a locked environment.

`[all]` = analysis + anndata + integration + deseq2 + dev + docs. The docs
toolchain is in it **on purpose**: `tests/test_docs.py` builds the site with
`--strict`, and that check can only run if mkdocs is in the same environment CI
tests in.

## Layout

| Path | What |
|---|---|
| `truecell/` | The package. `spatial/`, `compat/`, `mixins/` are subpackages. |
| `tests/` | The test modules. `test_doc_examples.py` runs every Python example in the README, `docs/` and the skills, and checks the vignettes' and the guided tour's calls against the signatures; `test_api_page_examples.py` runs those of `docs/api/`. An example that expects a new name needs it in `PAGES` in `test_doc_examples.py`. |
| `tutorials/` | 18 vignettes + their Python and R scripts + `figures_*/`. Also the R-comparison apparatus. |
| `docs/` | MkDocs site. `docs/tutorials` is a **symlink** to `../tutorials`. |
| `tools/` | Build-time helpers: `griffe_sphinx_roles.py`, `mkdocs_html_relpaths.py`. Plus `find_dead_args.py` — an AST sweep for parameters never read in their own function body, or read only to be handed to a helper that never reads them; run it before trusting a signature. Every hit needs triage (dispatch adapters and protocol methods are legitimately unused). And `run_docs_snippet.py`, which runs the Python block on `docs/index.md` as published, for the macOS canary. And `compare_defaults.py`, which compares every ported default with Seurat's formals (dumped by `compare_defaults.R` into `tests/data/seurat_formals.json`); `tests/test_default_parity.py` runs it without R. A default it cannot evaluate must be named in its `UNEVALUATED` table, and a Seurat argument truecell has no parameter for must be mapped in `FUNCTION_RENAMES` or listed in `tests/data/seurat_arguments_not_ported.json` (`--write-not-ported` rewrites it, keeping the reasons); a new one of either fails the test, and so does a listed argument truecell has since ported, until `--write-not-ported` removes it. |
| `.github/workflows/` | `ci.yml`, `docs.yml`, `macos-canary.yml`. |

## The checks

```bash
pytest tests/ -q          # 6046 passed, 42 skipped in CI at ac18cf2 (3.0.0)
ruff check truecell       # what CI runs: 538 findings at ac18cf2
ruff check .              # the whole repo (tests/ and tutorials/ ignore E402 by scope)
mypy                      # 2 errors in 1 file at ac18cf2, 66 source files
mkdocs build --strict     # the docs check CI runs
```

Neither ruff nor mypy is clean, so a total says little. Compare the files you
changed against `git show main:<file>`.

Scope is pinned in `pyproject.toml` (`[tool.mypy] files = ["truecell"]`), so a bare
`mypy` checks exactly what CI checks. `ruff` takes scope from the command line —
`ruff check truecell` and `ruff check .` are both correct and easy to confuse when
comparing counts.

`E402` is ignored for `tests/*` and `tutorials/*` by scope: each file bootstraps
`sys.path` before importing truecell so it runs straight from a clone, which puts
every later import below a statement. That is one deliberate line per file, not
121 scattered `# noqa`s.

## CI

`ci.yml` — matrix `3.12` / `3.13` / `3.14`. 3.12 is the floor `requires-python`
declares, and the bottom leg is the only thing that proves the floor still works.
3.14 needed `harmonypy` 2.1.0, the first release with cp314 wheels; before it a
3.14 leg built harmonypy from source or backtracked to 0.2.0 and its torch stack.
`pyproject.toml` asks for 2.1.0 only on 3.14 and later, so `uv.lock` carries both
versions and 3.12 and 3.13 install what they always did.

A push to `main` runs the full suite only when it has something new to test
(`tools/ci_scope.sh`). A merge whose files are the ones its pull request passed with
runs nothing again, and a push of documentation alone runs the tests that read the
documentation. A pull request, the weekly run and a manual run always run everything.

3.15 is not supported yet: about twenty locked versions (numpy, scipy, pandas,
scikit-learn, numba) and h5py and harmonypy have no 3.15 wheel, so there is no
`--locked` install to test.

The floor tracks [SPEC 0](https://scientific-python.org/specs/spec-0000/) —
numpy/scipy/pandas/scikit-learn's own three-year window — not CPython's longer
EOL calendar.

ruff and mypy run **advisory** in CI (`|| true`), so neither can fail a PR. The
job log carries their counts; read them there, and keep a change from adding to
them.

A separate `build` job builds the sdist and wheel, runs `twine check`, then
installs the wheel **clean into `/tmp`** and asserts `truecell.__version__` matches
`pyproject.toml`. That catches what the editable test job cannot: whether the
wheel is complete, whether a plain `pip install truecell` works without the
optional scientific stack, and whether the metadata version is right.

Two jobs run tutorials on the real PBMC 3k data. `tutorials` runs the pbmc3k smoke
tests from the editable install, and a skip fails it. `wheel-tutorials` installs the
built wheel into a fresh venv pinned to `uv.lock`, copies `tutorials/` out of the
checkout with `git archive`, and runs `pbmc3k_tutorial.py` and
`pbmc3k_de_tutorial.py` there, so only the wheel can answer `import truecell`. It
exists because the 1.2.0 DE tutorial imported `tutorials.bands` without a
`sys.path` bootstrap, which works only from an editable install.
`tests/test_tutorial_bootstrap.py` reads every tutorial for that mistake.

`macos-canary.yml` runs the Python block on `docs/index.md` on macOS 15 arm64,
under `-X faulthandler`, in four environments: pip, `uv sync --locked`,
conda-forge, and conda-forge's numba with pip for everything else. It runs
weekly, on demand, and on a pull request that changes what it runs; it is not a
required check. `tools/run_docs_snippet.py` reads the block out of the page, so
the canary always runs what the site shows. It exists because a reviewer's run
of that block died in `run_umap` with a segmentation fault that no configuration
tried locally reproduced. When it fails, read `show_versions()` in the leg's log
before the traceback: the threading layer and the OpenMP runtimes are the
likeliest difference between a red leg and a green one.

A leg with **zero steps and no runner** is not a result: GitHub had no macOS
arm64 runner free and cancelled it after about 15 minutes. `macos-canary-retry.yml`
re-runs only such legs, 30 minutes later, up to three times; a leg that ran and
failed is never re-run.

`docs.yml` builds with `--strict` and deploys to Pages.

`main` is protected. A PR needs four passing checks: `test (3.12)`,
`test (3.13)`, `Build and verify the distributions`, `Build the site`.
`test (3.14)` runs on every PR but is not (yet) a required check.

## The fidelity apparatus

This is what the repo is actually built around. Each tutorial is **three files**:

| File | Role |
|---|---|
| `tutorials/<name>_tutorial.py` | Runs the analysis in Python, writes a numeric handoff |
| `tutorials/<name>_verify.R` | Runs the same analysis under real Seurat, writes its own |
| `tutorials/<name>_vignette.md` | The write-up, both sides' code, the comparison |

```bash
python tutorials/pbmc3k_de_tutorial.py       # writes the handoff
Rscript tutorials/pbmc3k_de_verify.R         # reads it, writes R's answers
python tutorials/pbmc3k_de_tutorial.py --report   # compares; exits non-zero if it should
```

**Order matters and the tools enforce it.** Python first — it writes the handoff
R reads. References were taken on **Seurat 5.5.1** and re-run on **6.0.1** (December 2026). Data caches to
`~/.truecell_data/` (~770 MB for the full set).

**Every R output names its versions.** A `*_verify.R` sources `tutorials/r_versions.R`,
calls `begin_r_outputs(FIG)` before it writes anything and `write_r_versions(FIG, ...)`
after its last file; that leaves `r_versions.json` beside the `r_*` files. The Python
side calls `check_r_versions` (`tutorials/r_versions.py`) before it compares: it prints
the Seurat it compares with, and stops when the record is missing, has no version, names
a Seurat other than 5.5.1 or 6.0.1, or is about another run's files. A
`tests/data/make_*.R` puts `versions = r_versions()` in its JSON, with the names of any
other packages the numbers depend on. `tests/test_reference_versions.py` fails on a JSON
under `tests/data` without that block, or with a version that is not `renv.lock`'s. After
updating an R package, run `Rscript tools/make_renv_lock.R` and regenerate the references.

Two datasets (`ifnb`, `panc8`) exist only as curated SeuratData `.rda` objects
and need a one-time bridge so both languages read byte-identical counts:

```bash
Rscript tutorials/export_seuratdata.R ifnb     # ~394 MB, first run only
Rscript tutorials/export_seuratdata.R panc8    # ~117 MB
```

### Anchors, not vibes

Each comparison declares specific quantities. An **anchor** is one named number
that must match, at a stated tolerance or exactly. "91 of 91 anchors match, 82
of them with no tolerance" is checkable line by line; "the object model works" is not.

Two comparison designs, chosen deliberately: some tutorials pin nothing (both
sides run their own pipeline end to end — what a user experiences); others pin
the cells and features and hand them to R, so a difference in an earlier stage
cannot pose as a difference in the one under test.

### Bands

Every tutorial script has a `BANDS` table, built from `tutorials/bands.py`: one `Band`, a
range **and the reason for it**, per number it publishes. `--report` hands the measured
numbers to `enforce_bands`, which prints a verdict per band and exits non-zero when one is
outside its band or missing. A number printed without a band needs a line in the script's
`NOT_BANDED`, with the reason. `tests/test_tutorial_bands.py` tries a value just outside
every band of every script; when a published number changes, update
`tests/data/tutorial_report_values.json` with it.

Six rules, all load-bearing:

- **A band on a number that moves came from a sweep, not one run.** The JackStraw
  band is 60 seeds. Set the limit a little outside the sweep's extreme and quote the
  sweep in the reason.
- **A number no seed moves gets the narrowest band its cause allows**: one value for a
  count, `rounding()` where only rounding is left, else the measured value and the cause.
- **Never widen a band to make a run pass.** Find out why the number moved, sweep again,
  and write the new sweep down.
- **A missing measurement fails.** `Band.holds(nan)` is `False` — a measurement
  that quietly vanished is exactly how a stale reference goes unnoticed.
- **Band how much was compared.** A join or a finite-values filter drops lost rows and
  NaNs without a word. Count with `in_both(...)` before that, and band the count with
  `compared(total, what)`. Use `np.max`, not pandas' or Python's `max`, which skip a NaN.
- **A correlation needs a difference beside it.** Every value times 1.3, or p to the power
  0.99, leaves the correlation at 1.

`bands.py` also carries `StaleReferenceError` and the handoff guards. Those exist
because a Python run from 25 July was compared against R files from 19 July,
taken on a *different* cluster assignment, and printed a full parity table
showing `wilcox` at 48 of 50. Against a matching R run it is 50 of 50. **The
regression was in the reference.** Re-run Python and then R before trusting any
report.

### Tutorial tests

```bash
pytest tests/test_tutorial_marker_tables.py                      # fast, no data, in CI
TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py -v   # real runs, needs cached data
```

The second is **opt-in rather than skip-when-missing**, so a skip always means
nobody asked, never that it passed. Run it before cutting a release — a green
unit suite says nothing about whether the tutorials still work end to end.

The `tutorials` CI job covers **part of the PBMC 3k slice** (12 of its 14 tests,
dataset cached, a skip counts as a failure). `lazy_bpcells` and `pbmc3k_de` are
held out for runtime, so out-of-core and the DE tutorial are verified *only* by
the command above. Everything needing one of the other eight datasets — ~200 MB
in total — still runs nowhere but a developer's machine, so
the pre-release run above is not optional. The rule exists because it was
skipped: 1.0.0 shipped with the platelet cluster captioned "DC" in the pbmc3k
headline figure, under a guard that was correct and had never executed.

## The verification standard

Higher than "the tests pass", and it is why the port's claims hold up.

- **Test the integration, not the component.** Green suites here have repeatedly
  contained checks that were doing nothing.
- **Mutation-test every new guard.** Break the thing on purpose and confirm the
  test goes red. A guard that has never failed is a hypothesis.
- **A documented caveat is where a defect hides.** Twice a genuine bug sat behind
  a comment explaining it as an expected language difference — the SCTransform
  model was one, JackStraw's null another. A "known difference" nobody has
  measured is not a finding.
- **A fix can make the headline number worse and still be the fix.** Sketching's
  `project_data` scored *above* Seurat while broken. A divergence that flatters
  the port is a reason to look harder.
- **Prove RNG differences distribution-against-distribution** over matched seeds.
  Single-run pairs were actively misleading on the sketch composition.
- **Read CI logs for counts, not for green ticks.**

The tutorials are the debugging apparatus, not a showcase: across the suite they
have found and fixed 55+ defects, including one in R Seurat itself (the Visium
radius).

## Docs

```bash
mkdocs serve            # watches docs/, truecell/ and tools/
mkdocs build --strict
```

- `docs/tutorials` is a **symlink** to `../tutorials`, so one copy of each
  vignette serves both the site and the repo page. That is also why
  `exclude_docs` in `mkdocs.yml` filters the tutorial working directory's
  intermediates (CSV/JSON/npy/stores).
- The `toc` slugify is set to **GitHub's**, not python-markdown's, so
  cross-vignette heading links work in both places.
- `tools/mkdocs_html_relpaths.py` is a build hook that re-anchors raw-HTML
  `<img src>` paths the way MkDocs already re-anchors Markdown-syntax ones. The
  vignettes put the R and Python figures side by side in HTML tables, which
  MkDocs passes through untouched. Keep figure paths **relative to the source
  file** — a `../` that reaches out of `tutorials/` fixes the site and breaks
  GitHub, and `tests/test_docs.py` fails on it.
- mkdocstrings reads annotations **statically** through griffe, so the 19
  `if TYPE_CHECKING` annotations (matplotlib's `Figure`, `Neighbor`, `Truecell`)
  render and cross-link even though `typing.get_type_hints()` raises `NameError`
  on all of them.

## Conventions

- **Docstrings are NumPy style** (`Parameters ----------`), and they are the
  primary API documentation — the site renders them. Record the *decision*: which
  of Seurat's code paths a function follows, where a default was chosen to agree
  with `Seurat::` rather than the wider Python ecosystem, and where the two
  genuinely differ.
- **Comments explain why, not what.** The existing ones are long where the reason
  is non-obvious; match that.
- **`CHANGELOG.md` is the authority on what shipped**, `ROADMAP.md` on what is
  planned. They are not the same thing — a milestone landing on `main` is not a
  release. `tests/test_packaging.py` cross-checks release tags against the
  changelog, which is why CI checks out with `fetch-depth: 0`.
- One PR per coherent change, with the changelog entry in it.
