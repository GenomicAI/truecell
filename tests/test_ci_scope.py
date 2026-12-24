"""`tools/ci_scope.sh` decides which tests a push to main can go without.

A wrong answer here is quiet: CI is green because nothing ran. So every case that is
not plainly safe has to come out as ``full``.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ci_scope.sh"
pytestmark = pytest.mark.skipif(
    not SCRIPT.exists() or not shutil.which("bash") or not shutil.which("git"),
    reason="needs a checkout, bash and git")

CODE, DOC = "truecell/a.py", "docs/a.md"


class Repo:
    """A small repository, with a `gh` that reports one pull request run per SHA given."""

    def __init__(self, path):
        self.path, self.bin = path / "repo", path / "bin"
        self.path.mkdir()
        self.bin.mkdir()
        self.git("init", "-q", "-b", "main")
        self.write(CODE, "1")
        self.write(DOC, "1")
        self.start = self.commit()
        self.ci()

    def git(self, *args):
        who = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *who, *args], cwd=self.path, check=True, text=True,
                              capture_output=True).stdout.strip()

    def write(self, name, text):
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def branch(self, name, text):
        self.git("checkout", "-q", "-b", "work")
        self.write(name, text)
        head = self.commit()
        self.git("checkout", "-q", "main")
        return head

    def merge(self):
        self.git("merge", "-q", "--no-ff", "-m", "merge", "work")

    def ci(self, passed="none", fails=False):
        """`gh` counts a run only for this SHA, and only when asked for a passed PR run."""
        gh = self.bin / "gh"
        gh.write_text("#!/usr/bin/env bash\n" + ("exit 1\n" if fails else
                      f'case "$2" in *head_sha={passed}"&event=pull_request&status=success"*) '
                      "echo 1;; *) echo 0;; esac\n"))
        gh.chmod(0o755)

    def scope(self, before=None):
        env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
               "GITHUB_REPOSITORY": "owner/repo"}
        out = subprocess.run(["bash", str(SCRIPT), self.start if before is None else before],
                             cwd=self.path, env=env, text=True, capture_output=True, check=True)
        return out.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_a_merge_of_files_that_passed_needs_nothing(repo):
    head = repo.branch(CODE, "2")
    repo.merge()
    repo.ci(passed=head)
    assert repo.scope() == "none"


def test_a_merge_whose_pull_request_did_not_pass_runs_everything(repo):
    repo.branch(CODE, "2")
    repo.merge()
    assert repo.scope() == "full"


def test_a_merge_that_combines_two_changes_runs_everything(repo):
    """The branch passed, but main had moved: nobody tested the two together."""
    head = repo.branch(CODE, "2")
    repo.write("truecell/b.py", "1")
    repo.commit()
    repo.merge()
    repo.ci(passed=head)
    assert repo.scope() == "full"


def test_everything_runs_when_github_does_not_answer(repo):
    repo.branch(CODE, "2")
    repo.merge()
    repo.ci(fails=True)
    assert repo.scope() == "full"


@pytest.mark.parametrize("name", [DOC, "docs/assets/logo.svg", "README.md", "tutorials/README.md",
                                  "skills/truecell/SKILL.md", "mkdocs.yml", "CITATION.cff"])
def test_a_documentation_push_runs_the_documentation_tests(repo, name):
    repo.write(name, "2")
    repo.commit()
    assert repo.scope() == "docs"


@pytest.mark.parametrize("name", [CODE, "tests/test_a.py", "pyproject.toml", "uv.lock",
                                  ".github/workflows/ci.yml", "tools/ci_scope.sh",
                                  "tutorials/a_tutorial.py", "truecell/docs/a.py", "a.md.py"])
def test_a_push_with_anything_else_runs_everything(repo, name):
    repo.write(name, "2")
    repo.write(DOC, "2")
    repo.commit()
    assert repo.scope() == "full"


def test_code_in_an_earlier_commit_of_the_push_counts(repo):
    repo.write(CODE, "2")
    repo.commit()
    repo.write(DOC, "2")
    repo.commit()
    assert repo.scope() == "full"


def test_a_push_that_changes_no_file_runs_everything(repo):
    repo.git("commit", "-q", "--allow-empty", "-m", "x")
    assert repo.scope() == "full"


def test_a_module_moved_into_docs_is_not_a_documentation_push(repo):
    repo.write(CODE, "a line\n" * 20)
    before = repo.commit()
    repo.git("mv", CODE, "docs/a.py")
    repo.commit()
    assert repo.scope(before) == "full"


@pytest.mark.parametrize("before", ["", "0" * 40, "not-a-commit"])
def test_everything_runs_when_the_commit_before_is_unknown(repo, before):
    repo.write(DOC, "2")
    repo.commit()
    assert repo.scope(before) == "full"
