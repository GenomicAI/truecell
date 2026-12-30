"""Packaging and release metadata (v0.10.0).

Nothing here tests behaviour. These guard the seams where one fact is written
down twice — pyproject.toml, the installed distribution's metadata, the git
tags, and CHANGELOG.md — and can drift apart without a single behavioural test
noticing.
"""

from __future__ import annotations

import re
import subprocess
import tarfile
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
from packaging.version import InvalidVersion, Version

import truecell

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

FALLBACK_VERSION = "0.0.0+unknown"

# "## [0.2.0] - 2026-07-05" or "## [Unreleased]" -> ("0.2.0", "2026-07-05") / ("Unreleased", "")
_HEADING = re.compile(r"^## \[([^\]]+)\](?:\s+-\s+(\d{4}-\d{2}-\d{2}))?\s*$", re.M)


def _changelog_headings() -> list[tuple[str, str]]:
    return _HEADING.findall(CHANGELOG.read_text())


# ----------------------------------------------------------------------
# __version__
# ----------------------------------------------------------------------


def test_version_agrees_with_the_installed_distribution():
    """``__version__`` and the distribution metadata report the same string.

    Note what this does *not* pin, despite being the obvious place to look for
    it: hard-code ``__version__ = "0.2.0"`` again and this still passes, because
    the literal and the metadata agree. The *mechanism* is pinned by
    ``test_version_falls_back_when_the_distribution_is_missing`` — a literal
    cannot fall back. Kept for the case where the two genuinely disagree.
    """
    from importlib.metadata import version

    assert truecell.__version__ == version("truecell")


def test_version_is_pep440():
    assert Version(truecell.__version__)


def test_version_matches_pyproject():
    """Catches a stale editable install — a hazard the metadata lookup introduced.

    ``__version__`` resolves through the *installed* dist-info, which is a
    snapshot written at install time: the directory is literally named
    ``truecell-<version>.dist-info``. Editing pyproject.toml does not rewrite it,
    so an editable install keeps reporting the old number until someone
    reinstalls (verified: pyproject at 9.9.9 still imported as 0.2.0). The
    hard-coded string this replaced could not drift this way, so the single
    source of truth is only worth having if something checks it is still single.
    """
    declared = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert truecell.__version__ == declared, (
        f"__version__ is {truecell.__version__!r} but pyproject.toml declares "
        f"{declared!r}. The installed metadata is stale — reinstall with "
        f"`uv pip install -e .`"
    )


def test_version_falls_back_when_the_distribution_is_missing():
    """A source tree on sys.path with nothing installed must still import.

    Load-bearing well beyond the fallback: this is the *only* test in the suite
    that fails if ``__version__`` reverts to a hard-coded literal, since a
    literal cannot fall back (verified by mutation). Don't drop it as a slow
    edge case — it is what holds pyproject.toml as the single source of truth.

    Subprocessed because the lookup runs once, at import. The in-process
    alternative is ``importlib.reload`` on a 50-module package mid-suite, which
    rebinds every class object and breaks ``isinstance`` in whatever runs next.
    """
    code = textwrap.dedent(
        f"""
        import importlib.metadata

        def _missing(name):
            raise importlib.metadata.PackageNotFoundError(name)

        importlib.metadata.version = _missing

        import truecell
        assert truecell.__version__ == {FALLBACK_VERSION!r}, truecell.__version__
        print("ok")
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_the_fallback_version_is_itself_pep440():
    """So ``Version(truecell.__version__)`` parses on that path too, and sorts low."""
    assert Version(FALLBACK_VERSION) < Version("0.1.0")


# ----------------------------------------------------------------------
# CHANGELOG.md
# ----------------------------------------------------------------------


def test_changelog_exists_and_leads_with_unreleased():
    assert CHANGELOG.is_file(), "CHANGELOG.md is missing from the repo root"
    headings = [name for name, _ in _changelog_headings()]
    assert headings, "CHANGELOG.md has no `## [version]` headings"
    assert headings[0] == "Unreleased", "`## [Unreleased]` must come first"


def test_changelog_documents_the_current_version():
    """Whatever ``pip install truecell`` reports has to be findable in the changelog."""
    headings = [name for name, _ in _changelog_headings()]
    assert truecell.__version__ in headings, (
        f"__version__ is {truecell.__version__!r} with no `## [{truecell.__version__}]` "
        f"section; the changelog has {headings}"
    )


def test_changelog_releases_are_valid_versions_in_descending_order():
    versions = []
    for name, _ in _changelog_headings():
        if name == "Unreleased":
            continue
        try:
            versions.append(Version(name))
        except InvalidVersion:
            pytest.fail(f"`## [{name}]` is not a PEP 440 version")
    assert versions == sorted(versions, reverse=True), "releases are out of order"


def test_changelog_releases_are_dated():
    for name, date in _changelog_headings():
        if name != "Unreleased":
            assert date, f"`## [{name}]` is missing its `- YYYY-MM-DD` date"


def test_every_tagged_release_is_in_the_changelog():
    """A tag with no entry is a release nobody wrote down."""
    try:
        proc = subprocess.run(
            ["git", "tag", "--list", "v*"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
    except OSError:  # pragma: no cover - git absent
        pytest.skip("git is not available")
    if proc.returncode != 0:  # pragma: no cover - not a checkout
        pytest.skip("not a git checkout")

    tagged = {tag[1:] for tag in proc.stdout.split() if tag.startswith("v")}
    if not tagged:  # pragma: no cover - shallow clone with no tags
        pytest.skip("no release tags visible")

    documented = {name for name, _ in _changelog_headings()}
    missing = sorted(tagged - documented)
    assert not missing, f"tagged but undocumented in CHANGELOG.md: {missing}"


# ----------------------------------------------------------------------
# Supported Python versions
# ----------------------------------------------------------------------
#
# One decision — which Pythons we support — is written down in four places that
# no other test reads together: `requires-python`, the trove classifiers,
# ruff's `target-version`, and the CI matrix. Each is independently plausible
# when wrong, and the failure modes are quiet in different directions.
# Classifiers are pure metadata, so a stale one misinforms PyPI forever without
# breaking a build. A CI matrix that has moved past the declared floor stops
# testing the floor, which is the one version most likely to break. A ruff
# target below the floor silently disables the modernisation lint the floor
# just earned. Nothing here would have caught the 3.10/3.11 drop being applied
# to three of the four.


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def _classifier_versions() -> list[Version]:
    """Minor versions from the `Programming Language :: Python :: X.Y` trove tags."""
    out = []
    for entry in _pyproject()["project"]["classifiers"]:
        match = re.fullmatch(r"Programming Language :: Python :: (\d+\.\d+)", entry)
        if match:  # the bare `:: 3` tag carries no minor version, so it is skipped
            out.append(Version(match.group(1)))
    return sorted(out)


def _requires_python_floor() -> Version:
    spec = _pyproject()["project"]["requires-python"]
    match = re.fullmatch(r">=\s*(\d+\.\d+)", spec.strip())
    assert match, f"requires-python is {spec!r}; this test assumes a bare `>=X.Y` floor"
    return Version(match.group(1))


def _ci_matrix_versions() -> list[Version]:
    """The `python-version:` matrix, read out of the workflow YAML.

    Parsed with a regex rather than PyYAML deliberately: PyYAML is not a
    declared dependency of this package. It arrives transitively today, so
    importing it would pass now and start skipping this test the day that
    transitive edge disappears — the exact silent-drift failure this section
    exists to prevent.
    """
    text = CI_WORKFLOW.read_text()
    match = re.search(r"^\s*python-version:\s*\[(.+?)\]\s*$", text, re.M)
    assert match, "no `python-version: [...]` matrix found in ci.yml"
    return sorted(Version(v.strip().strip("\"'")) for v in match.group(1).split(","))


def test_classifiers_match_the_ci_matrix():
    """Every version we claim to support is tested, and vice versa.

    The two drift in opposite directions and both are quiet. A classifier with
    no matrix leg is a support claim nothing backs; a matrix leg with no
    classifier means PyPI under-sells what already works.
    """
    classifiers = _classifier_versions()
    matrix = _ci_matrix_versions()
    assert classifiers == matrix, (
        f"pyproject classifiers list {[str(v) for v in classifiers]} but the CI "
        f"matrix tests {[str(v) for v in matrix]}"
    )


def test_requires_python_floor_is_the_lowest_tested_version():
    """The declared floor is exercised, not just asserted.

    If the matrix moves above `requires-python`, pip still installs on the floor
    while nothing runs there — the failure surfaces as a user's traceback rather
    than a red build.
    """
    floor = _requires_python_floor()
    lowest = _ci_matrix_versions()[0]
    assert floor == lowest, (
        f"requires-python declares >={floor} but the lowest CI leg is {lowest}; "
        f"the floor is either untested or understated"
    )


def test_ruff_target_version_matches_the_floor():
    """ruff's `target-version` is the same floor, spelled ruff's way.

    Set below the floor it suppresses valid modernisation lint; above it, ruff
    can suggest syntax that does not parse on a version we still ship to.
    """
    floor = _requires_python_floor()
    target = _pyproject()["tool"]["ruff"]["target-version"]
    expected = f"py{floor.major}{floor.minor}"
    assert target == expected, (
        f"requires-python declares >={floor} (ruff `{expected}`) but "
        f"[tool.ruff] target-version is {target!r}"
    )


# ----------------------------------------------------------------------
# the sdist
# ----------------------------------------------------------------------
# The sdist was once whatever happened to be on the build machine's disk.
# `docs/tutorials` is a symlink to `tutorials/`, hatchling follows it, and the
# tutorials write their intermediates into the directory they live in, so a
# build run after a tutorial shipped BPCells stores and `.lazy` matrices --
# 63 MB against a 0.24 MB wheel, from the same commit that otherwise produces
# 0.5 MB. `.gitignore` did not help: hatchling applies it, but its tutorial
# patterns start at `tutorials/`, and the files arrived as `docs/tutorials/...`.
#
# This builds one and looks inside it. Asserting on the config instead would
# pass just as happily against a broken artifact, which is the thing that
# actually shipped.


def test_the_sdist_carries_the_package_and_not_the_tutorial_data(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"`python -m build` unavailable: {proc.stderr.strip()[-200:]}")

    tarballs = list(tmp_path.glob("*.tar.gz"))
    assert len(tarballs) == 1, f"expected one sdist, got {[t.name for t in tarballs]}"

    # Names from every entry but directories, so a symlink is checked too (the
    # sdist once carried docs/CHANGELOG.md and docs/ROADMAP.md as symlinks);
    # sizes from the regular files.
    with tarfile.open(tarballs[0]) as tar:
        entries = [m for m in tar.getmembers() if not m.isdir()]
    members = [m for m in entries if m.isfile()]
    names = ["/".join(m.name.split("/")[1:]) for m in entries]

    assert any(n == "truecell/__init__.py" for n in names), "the package itself is missing"
    assert any(n.startswith("tests/") for n in names), "the tests are missing"

    # Every entry must be one this test allows: the include list in
    # pyproject.toml, mirrored here, plus PKG-INFO and .gitignore, which
    # hatchling adds itself. The payload that ran away was the figures plus
    # whatever the tutorials had last written next to them, and it came in as
    # `docs/tutorials/...` (the symlink), never as `tutorials/...`, so a check
    # for `tutorials/` alone could not fire.
    top_level = {
        "pyproject.toml", "README.md", "LICENSE", "CHANGELOG.md", "ROADMAP.md",
        "PKG-INFO", ".gitignore",
    }
    strays = [n for n in names if not n.startswith(("truecell/", "tests/")) and n not in top_level]
    assert not strays, (
        f"{len(strays)} file(s) in the sdist outside the files this test allows (the "
        f"include list, mirrored here), e.g. {strays[:3]} — anchor the pattern that took "
        "them with a leading `/`, or, if they are meant to ship, add them here too"
    )

    # A ceiling, well below the 201 MB this test was written after; files
    # outside the include list are caught by name above. The sdist grows on
    # purpose: each fix checked against R adds its reference data under
    # tests/data (12.3 of the 16.3 MB on 28 Dec 2026). 8 MB stopped fitting
    # #232 and #234, 16 MB the SCTransform references of #482 to #488, and 20 MB
    # the plot options of #535 to #537.
    total = sum(m.size for m in members)
    assert total < 22 * 1024 * 1024, (
        f"sdist unpacks to {total / 1048576:.1f} MB; it was 201 MB when the "
        "tutorial directory was being followed"
    )
