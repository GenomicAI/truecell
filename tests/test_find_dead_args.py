"""Tests for tools/find_dead_args.py helper-forwarding detection (issue #214)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("find_dead_args", ROOT / "tools" / "find_dead_args.py")
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)


def test_reports_unused_seed_forwarded_to_private_helpers():
    findings = _mod.find_dead_args(ROOT / "truecell")
    reported = {(f["func"], f["param"]) for f in findings}
    assert ("find_neighbors", "seed") in reported
    assert ("find_integration_anchors", "seed") in reported
    assert ("find_transfer_anchors", "seed") in reported


def test_does_not_flag_param_used_in_private_helper(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(
        "def _used_helper(x):\n"
        "    return x + 1\n\n"
        "def _dead_helper(y):\n"
        "    return 42\n\n"
        "def public_fn(a, b):\n"
        "    return _used_helper(a) + _dead_helper(y=b)\n"
    )
    findings = _mod.find_dead_args(pkg)
    reported = {(f["func"], f["param"]) for f in findings}
    assert ("_dead_helper", "y") in reported
    assert ("public_fn", "b") in reported
    assert ("public_fn", "a") not in reported
    assert ("_used_helper", "x") not in reported
