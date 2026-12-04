"""``constraints.txt``: the exact versions a release was tested with, for pip.

The package declares ``>=`` floors, as libraries in the scientific Python stack do,
so a fresh ``pip install`` gets the newest dependencies. For an install that does
not change, a user passes this file:

    pip install "truecell[analysis]==X.Y.Z" -c https://raw.githubusercontent.com/GenomicAI/truecell/vX.Y.Z/constraints.txt

It is ``uv.lock`` exported for the runtime extras. These tests keep the two in step,
so a re-lock without a re-export fails here instead of publishing stale pins, and
keep every runtime dependency pinned. CI's wheel job installs with this file.
"""
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_EXTRAS = ("analysis", "anndata", "integration", "deseq2")


def _pins():
    text = (ROOT / "constraints.txt").read_text()
    return {canonicalize_name(n): v for n, v in re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", text, re.MULTILINE)}


def _lock():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    out = {}
    for package in lock["package"]:
        out.setdefault(canonicalize_name(package["name"]), set()).add(package["version"])
    return out


def test_every_pin_is_the_locked_version():
    lock = _lock()
    stale = {name: (pin, sorted(lock.get(name, ()))) for name, pin in _pins().items()
             if pin not in lock.get(name, ())}
    assert not stale, ("constraints.txt disagrees with uv.lock; re-export it with the command "
                       f"in its header: {stale}")


def test_every_runtime_dependency_is_pinned():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    requirements = list(project["dependencies"])
    for extra in RUNTIME_EXTRAS:
        requirements += project["optional-dependencies"][extra]
    names = {canonicalize_name(Requirement(r).name) for r in requirements}
    missing = sorted(names - set(_pins()))
    assert not missing, f"not pinned in constraints.txt: {missing}"


def test_the_dev_tooling_is_not_pinned_for_users():
    """Users install the runtime extras; pinning ruff or mkdocs would only add noise."""
    assert not {"ruff", "mypy", "mkdocs", "pytest"} & set(_pins())


def test_the_header_says_how_to_regenerate_it():
    head = (ROOT / "constraints.txt").read_text().splitlines()[:3]
    assert any("uv export --frozen" in line and "--extra deseq2" in line for line in head)
