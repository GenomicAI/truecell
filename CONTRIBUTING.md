# Contributing to Truecell

Truecell is a Python port of R Seurat, and people draw biological conclusions from its
results. A change can look right in the code and still be wrong for the data, so we ask
for some knowledge of the field as well as of Python.

## Who can contribute

We accept issues and pull requests from people with a background in biology,
bioinformatics or single-cell analysis. It does not have to be a degree: published work,
analysis code on your profile, or a clear account of the data you are working with is
enough.

If we cannot see that background in your GitHub profile or in what you write, we may close
an issue or a pull request without a comment. Contributions made by scanning the issue list
with an AI tool, without knowing the subject, are closed too. Using an AI tool to help you
is fine, as long as you understand the change and can answer questions about it.

A security problem is different: anyone can report one. See
[SECURITY.md](https://github.com/GenomicAI/truecell/blob/main/SECURITY.md).

## Reporting a problem

Open an issue with the bug form. The most useful report has:

- a short example that runs, on made-up or public data;
- what you got, and what you expected;
- what Seurat gives for the same data, with its version, if the two differ;
- the output of `truecell.show_versions()`.

**Never post patient data or unpublished data**, not even a few cells.

Check [Differences from Seurat](https://genomicai.github.io/truecell/fidelity/) first: some
differences are deliberate.

## Before you write code

1. Pick an open issue, or open one and wait for a maintainer to agree with it. The
   [roadmap](https://genomicai.github.io/truecell/ROADMAP/) says what comes next.
2. Comment on the issue to claim it.
3. Small related issues can share one pull request, with one commit for each. Unrelated
   changes go in separate ones.

## Setting up

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv sync --all-extras --locked
source .venv/bin/activate
```

Use `--locked`: the tests and the tutorial figures depend on those exact versions.

## What a pull request needs

- **A test that fails without your change.** Break the fix on purpose and check that the
  test notices.
- **Seurat's results by default.** If a change claims to match Seurat, compare it with a real
  Seurat run and give the version. Behaviour that Seurat does not have is optional. A
  deliberate difference goes in `docs/fidelity.md`.
- **No change to default results without agreement.** Such a change waits for a major
  release.
- **A `CHANGELOG.md` entry** under *Unreleased*, for anything a user can notice.
- **Your own work.** Say where any code or method comes from. Code under a licence that does
  not fit MIT, such as the GPL, cannot be copied or translated into Truecell.
- **The checks passing.** Run these before you open it, and push once when you are finished:

```bash
pytest tests/ -q
ruff check truecell
mypy
mkdocs build --strict
```

`ruff` and `mypy` have some old findings. Do not add new ones.

A maintainer reviews and merges every pull request. By contributing you agree that your work
is released under the [MIT License](https://github.com/GenomicAI/truecell/blob/main/LICENSE),
and to follow the
[Code of Conduct](https://github.com/GenomicAI/truecell/blob/main/CODE_OF_CONDUCT.md).
