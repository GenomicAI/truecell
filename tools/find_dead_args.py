"""Find parameters that are never read inside their own function body.

Mechanical detection only -- every hit needs triage, because several patterns
are legitimately "unused": abstract stubs, signature-compatible overrides,
callbacks with a fixed protocol, and params consumed by `locals()`.

A parameter whose only reads hand it to a module-level helper that never reads
it either is reported as well, marked with the helper it is passed to (#214:
`find_neighbors(seed)` handed `seed` to `_build_knn`, which ignored it). The
search follows such hand-offs through any number of helpers. A helper is found
by its bare name, so a call through an attribute, or to a name defined more
than once in the package, counts as a real read.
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


def _hand_off(name_node, parents):
    """``(helper name, slot)`` if this read only passes the value to a call, else None.

    ``slot`` is a positional index or a keyword name. A position after a
    ``*args`` in the call cannot be mapped to a parameter, so it is a real read.
    """
    parent = parents.get(name_node)
    if isinstance(parent, ast.keyword) and parent.arg is not None:
        call = parents.get(parent)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            return call.func.id, parent.arg
        return None
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) \
            and name_node in parent.args:
        i = parent.args.index(name_node)
        if any(isinstance(a, ast.Starred) for a in parent.args[:i]):
            return None
        return parent.func.id, i
    return None


def _param_at(helper, slot):
    """The name of ``helper``'s parameter that receives ``slot``, or None."""
    a = helper.args
    if isinstance(slot, int):
        positional = a.posonlyargs + a.args
        return positional[slot].arg if slot < len(positional) else None
    if slot in {p.arg for p in a.args + a.kwonlyargs}:
        return slot
    return None


def scan(root=ROOT):
    """Every unused parameter under ``root``, as a list of dicts."""
    root = Path(root)
    functions = []          # (path, node, class name)
    helpers: dict[str, list] = {}   # module-level function name -> its nodes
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
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                helpers.setdefault(node.name, []).append(node)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append((path, node, parent_class.get(node, "")))

    # dead[node] maps each unused parameter to the helpers it is handed to
    # ([] when it is not read at all).
    dead: dict = {}
    reads: dict = {}
    for _path, node, _cls in functions:
        if body_is_stub(node):
            continue
        scope = Scope(node)
        if scope.uses_locals:
            continue
        dead[node] = {}
        parents = {c: p for p in ast.walk(node) for c in ast.iter_child_nodes(p)}
        names = [c for c in ast.walk(node)
                 if isinstance(c, ast.Name) and isinstance(c.ctx, ast.Load)]
        for name, _arg in params_of(node):
            if name in SKIP_NAMES or name.startswith("_"):
                continue
            if name not in scope.loaded:
                dead[node][name] = []
            else:
                reads[(node, name)] = [_hand_off(n, parents) for n in names if n.id == name]

    # Follow hand-offs until nothing changes: a parameter is dead when every
    # read passes it to a helper parameter that is itself dead.
    changed = True
    while changed:
        changed = False
        for (node, name), uses in reads.items():
            # No plain read at all means a `nonlocal`/`global` one: a real use.
            if name in dead[node] or not uses:
                continue
            via = []
            for use in uses:
                if use is None or len(helpers.get(use[0], [])) != 1:
                    break
                helper = helpers[use[0]][0]
                target = _param_at(helper, use[1])
                if target is None or target not in dead.get(helper, {}):
                    break
                via.append(f"{helper.name}({target})")
            else:
                dead[node][name] = sorted(set(via))
                changed = True

    findings = []
    for path, node, cls in functions:
        for name, via in dead.get(node, {}).items():
            findings.append({
                "file": str(path.relative_to(root.parent)),
                "line": node.lineno,
                "func": node.name,
                "cls": cls,
                "param": name,
                "public_fn": not node.name.startswith("_"),
                "decorators": decorator_names(node),
                "has_kwargs": bool(node.args.kwarg),
                "passed_to": via,
            })
    return findings


def main():
    findings = scan()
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
            if f["passed_to"]:
                extra.append("only passed to " + ", ".join(f["passed_to"]))
            if f["has_kwargs"]:
                extra.append("**kwargs present")
            if f["decorators"]:
                extra.append("@" + ",@".join(f["decorators"]))
            print(f"  {f['file']}:{f['line']:>5}  {where}({f['param']})"
                  + (f"   [{'; '.join(extra)}]" if extra else ""))
        print()


if __name__ == "__main__":
    main()
