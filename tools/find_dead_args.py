"""Find parameters that are never read inside their own function body.

Mechanical detection only -- every hit needs triage, because several patterns
are legitimately "unused": abstract stubs, signature-compatible overrides,
callbacks with a fixed protocol, and params consumed by `locals()`.

Also follows parameter values passed directly into private helper functions
(within the same module or imported from another module under `ROOT`) whose
corresponding parameter is itself unused.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "truecell"

SKIP_NAMES = {"self", "cls"}


class Scope:
    """Names loaded anywhere in a function body, including nested scopes."""

    def __init__(self, node):
        self.loaded: set[str] = set()
        self.uses_locals = False
        self.has_star_kwargs = bool(node.args.kwarg)
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                self.loaded.add(child.id)
            elif isinstance(child, ast.Call):
                f = child.func
                if isinstance(f, ast.Name) and f.id in ("locals", "vars", "eval", "exec"):
                    self.uses_locals = True
            # A nonlocal/global reference counts as a use.
            elif isinstance(child, (ast.Nonlocal, ast.Global)):
                self.loaded.update(child.names)


def params_of(node):
    a = node.args
    out = []
    for group in (a.posonlyargs, a.args, a.kwonlyargs):
        out.extend((p.arg, p) for p in group)
    if a.vararg:
        out.append((a.vararg.arg, a.vararg))
    if a.kwarg:
        out.append((a.kwarg.arg, a.kwarg))
    return out


def _positional_param_names(node) -> list[str]:
    a = node.args
    return [p.arg for p in a.posonlyargs] + [p.arg for p in a.args]


def body_is_stub(node) -> bool:
    """`...`, `pass`, a bare docstring, or `raise NotImplementedError`."""
    body = [s for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str))]
    if not body:
        return True
    if len(body) == 1:
        s = body[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
        if isinstance(s, ast.Raise):
            return True
    return False


def decorator_names(node):
    out = []
    for d in node.decorator_list:
        if isinstance(d, ast.Name):
            out.append(d.id)
        elif isinstance(d, ast.Attribute):
            out.append(d.attr)
        elif isinstance(d, ast.Call):
            f = d.func
            out.append(f.id if isinstance(f, ast.Name) else getattr(f, "attr", "?"))
    return out


def _resolve_import_module(path: Path, root: Path, module: str | None, level: int) -> Path | None:
    if level > 0:
        base = path.parent
        for _ in range(level - 1):
            base = base.parent
        if module:
            rel = base.joinpath(*module.split("."))
        else:
            rel = base
    elif module:
        parts = module.split(".")
        if parts[0] != root.name:
            return None
        rel = root.parent.joinpath(*parts)
    else:
        return None
    py_file = rel.with_suffix(".py")
    if py_file.is_file():
        return py_file
    init_file = rel / "__init__.py"
    if init_file.is_file():
        return init_file
    return None


def _collect_private_imports(tree: ast.AST, path: Path, root: Path) -> dict[str, tuple[Path, str]]:
    """Map local alias -> (target_file, original_name) for imported private helpers."""
    mapping: dict[str, tuple[Path, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = _resolve_import_module(path, root, node.module, node.level)
            if target is None:
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    local = alias.asname or alias.name
                    mapping[local] = (target, alias.name)
    return mapping


def _name_loads_in_dead_helper_args(
    fn_node: ast.AST,
    path: Path,
    private_imports: dict[str, tuple[Path, str]],
    private_defs: dict[tuple[Path, str], ast.FunctionDef | ast.AsyncFunctionDef],
    dead_params: dict[tuple[Path, str], set[str]],
) -> set[int]:
    """Return AST node ids of ast.Name loads passed directly into dead params of private helpers."""
    dead_load_ids: set[int] = set()
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        callee_name = node.func.id
        if not callee_name.startswith("_"):
            continue
        key = (path, callee_name)
        if key not in private_defs and callee_name in private_imports:
            key = private_imports[callee_name]
        helper = private_defs.get(key)
        if helper is None:
            continue
        helper_dead = dead_params.get(key, set())
        if not helper_dead:
            continue
        pos_names = _positional_param_names(helper)
        for idx, arg_node in enumerate(node.args):
            if isinstance(arg_node, ast.Name) and isinstance(arg_node.ctx, ast.Load):
                if idx < len(pos_names) and pos_names[idx] in helper_dead:
                    dead_load_ids.add(id(arg_node))
        for kw in node.keywords:
            if kw.arg and kw.arg in helper_dead:
                if isinstance(kw.value, ast.Name) and isinstance(kw.value.ctx, ast.Load):
                    dead_load_ids.add(id(kw.value))
    return dead_load_ids


def _live_loads(fn_node: ast.AST, dead_load_ids: set[int]) -> set[str]:
    """Names loaded in fn_node outside of dead_load_ids."""
    loaded: set[str] = set()
    for child in ast.walk(fn_node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            if id(child) not in dead_load_ids:
                loaded.add(child.id)
        elif isinstance(child, (ast.Nonlocal, ast.Global)):
            loaded.update(child.names)
    return loaded


def find_dead_args(root: Path = ROOT) -> list[dict]:
    parsed: list[tuple[Path, ast.Module, dict, dict[str, tuple[Path, str]]]] = []
    private_defs: dict[tuple[Path, str], ast.FunctionDef | ast.AsyncFunctionDef] = {}

    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        parent_class = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        parent_class[child] = node.name
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_"):
                if not body_is_stub(node):
                    private_defs[(path, node.name)] = node
        private_imports = _collect_private_imports(tree, path, root)
        parsed.append((path, tree, parent_class, private_imports))

    # Fixed-point propagation of dead parameters across private helpers.
    private_dead: dict[tuple[Path, str], set[str]] = {k: set() for k in private_defs}
    imports_by_path = {path: imp for path, _, _, imp in parsed}
    changed = True
    while changed:
        changed = False
        for key, node in private_defs.items():
            path, _ = key
            scope = Scope(node)
            if scope.uses_locals:
                continue
            dead_load_ids = _name_loads_in_dead_helper_args(
                node, path, imports_by_path[path], private_defs, private_dead
            )
            live = _live_loads(node, dead_load_ids)
            for name, _ in params_of(node):
                if name in SKIP_NAMES or name.startswith("_"):
                    continue
                if name not in live and name not in private_dead[key]:
                    private_dead[key].add(name)
                    changed = True

    findings = []
    for path, tree, parent_class, private_imports in parsed:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if body_is_stub(node):
                continue
            scope = Scope(node)
            if scope.uses_locals:
                continue
            dead_load_ids = _name_loads_in_dead_helper_args(
                node, path, private_imports, private_defs, private_dead
            )
            live = _live_loads(node, dead_load_ids)
            for name, _ in params_of(node):
                if name in SKIP_NAMES or name.startswith("_"):
                    continue
                if name in live:
                    continue
                via_helper = name in scope.loaded
                findings.append({
                    "file": str(path.relative_to(root.parent)),
                    "line": node.lineno,
                    "func": node.name,
                    "cls": parent_class.get(node, ""),
                    "param": name,
                    "public_fn": not node.name.startswith("_"),
                    "decorators": decorator_names(node),
                    "has_kwargs": scope.has_star_kwargs,
                    "via_helper": via_helper,
                })
    return findings


def main() -> None:
    findings = find_dead_args(ROOT)
    print(f"{len(findings)} unused parameters\n")
    pub = [f for f in findings if f["public_fn"] and not f["cls"]]
    meth = [f for f in findings if f["public_fn"] and f["cls"]]
    priv = [f for f in findings if not f["public_fn"]]

    for title, group in (("PUBLIC MODULE-LEVEL FUNCTIONS", pub),
                         ("PUBLIC METHODS", meth),
                         ("PRIVATE / HELPERS", priv)):
        print(f"=== {title} ({len(group)}) ===")
        for f in group:
            where = f"{f['cls']}.{f['func']}" if f["cls"] else f["func"]
            extra = []
            if f.get("via_helper"):
                extra.append("forwarded only to unused helper param")
            if f["has_kwargs"]:
                extra.append("**kwargs present")
            if f["decorators"]:
                extra.append("@" + ",@".join(f["decorators"]))
            print(f"  {f['file']}:{f['line']:>5}  {where}({f['param']})"
                  + (f"   [{'; '.join(extra)}]" if extra else ""))
        print()


if __name__ == "__main__":
    main()
