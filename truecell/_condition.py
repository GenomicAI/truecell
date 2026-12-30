"""Conditions on cells, as ``subset(obj, subset = nFeature_RNA > 200)`` takes them in Seurat."""
from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ._utils import ident_name, ident_names, named_values

_TOKEN = re.compile(r"""\s*(?:
    (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>`[^`]+`|[^\W\d][\w.]*|\.[^\W\d][\w.]*)
  | (?P<text>"[^"]*"|'[^']*')
  | (?P<sign><=|>=|==|!=|&&|\|\||[-+*/()<>!&|~,\[\]])
)""", re.VERBOSE)
_WORDS = {"&": " and ", "&&": " and ", "|": " or ", "||": " or ", "!": " not ", "~": " not ",
          "TRUE": "True", "FALSE": "False"}
_KEPT = {"and", "or", "not", "in", "True", "False"}
_COMPARE: dict[type, Callable] = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne}
_ARITHMETIC: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_HELP = ("A condition compares metadata columns and genes with values, such as "
         "'nFeature_RNA > 200 & percent.mt < 5' or 'cell_type in [\"B\", \"T\"]'. A name with "
         "other characters than letters, digits, '.' and '_' goes in backticks: '`HLA-A` > 1'.")


def _stop(condition: str, why: str) -> ValueError:
    return ValueError(f"Cannot read the condition {condition!r}: {why}. {_HELP}")


def _parse(condition: str) -> tuple[ast.expr, dict[str, str]]:
    """The condition as a syntax tree, and the name each placeholder in it stands for.

    ``&``, ``|`` and ``!`` bind less tightly than a comparison in R, unlike in Python, so they
    become ``and``, ``or`` and ``not``, which bind as in R.
    """
    names: dict[str, str] = {}
    out, at = [], 0
    text = condition.rstrip()
    while at < len(text):
        found = _TOKEN.match(text, at)
        if found is None:
            raise _stop(condition, f"{text[at:].strip()[:10]!r} is not understood")
        at = found.end()
        token = found[found.lastgroup or 0]
        if found.lastgroup == "text":
            out.append(repr(token[1:-1]))
        elif found.lastgroup == "name" and token not in _WORDS and token not in _KEPT:
            name = token.strip("`")
            out.append(names.setdefault(name, f"v{len(names)}"))
        else:
            out.append(_WORDS.get(token, token))
    try:
        tree = ast.parse(" ".join(out).strip(), mode="eval").body
    except SyntaxError:
        raise _stop(condition, "it is not complete or not well formed") from None
    return tree, {placeholder: name for name, placeholder in names.items()}


def _is_text(value: Any) -> bool:
    if isinstance(value, pd.Series):
        return not pd.api.types.is_numeric_dtype(value.dtype)
    return isinstance(value, str)


def _as_logical(value: Any) -> pd.Series | None:
    """``value`` as true, false or missing, or ``None`` when it is something else."""
    if not isinstance(value, pd.Series):
        return None
    if value.dtype == "boolean" or value.dtype == bool:
        return value.astype("boolean")
    if _is_text(value):
        known = value.dropna()
        if len(known) and all(isinstance(v, (bool, np.bool_)) for v in known):
            return value.astype(object).where(value.notna(), None).astype("boolean")
    return None


def _compare(compare: Callable, left: Any, right: Any, condition: str) -> pd.Series:
    column = left if isinstance(left, pd.Series) else right
    if not isinstance(column, pd.Series):
        raise _stop(condition, "a comparison needs a metadata column or a gene")
    if _is_text(left) or _is_text(right):
        # As R compares a factor or text with anything: by name.
        if compare not in (operator.eq, operator.ne):
            raise _stop(condition, "text can be equal or not, but not more or less")
        left, right = (pd.Series(named_values(side), index=side.index, dtype=object)
                       if isinstance(side, pd.Series) else ident_name(side)
                       for side in (left, right))
    result = pd.Series(compare(left, right), index=column.index).astype("boolean")
    for side in (left, right):
        if isinstance(side, pd.Series):
            result = result.mask(side.isna())
    return result


def cells_where(condition: str, fetch: Callable[[str], pd.Series]) -> np.ndarray:
    """Which cells meet ``condition``; ``fetch(name)`` gives a column or a gene of the cells.

    A cell with a missing value is out, unless the rest of the condition decides without it,
    as in R: ``NA | TRUE`` is true.
    """
    tree, names = _parse(condition)
    columns: dict[str, pd.Series] = {}

    def value(node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            name = names[node.id]
            if name not in columns:
                columns[name] = fetch(name)
            return columns[name]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            return _ARITHMETIC[type(node.op)](number(node.left), number(node.right))
        return logical(node)

    def number(node: ast.expr) -> Any:
        found = value(node)
        if _is_text(found) or isinstance(found, (list, tuple)):
            raise _stop(condition, "text cannot be used in arithmetic")
        return found

    def logical(node: ast.expr) -> pd.Series:
        if isinstance(node, ast.BoolOp):
            parts = [logical(part) for part in node.values]
            total = parts[0]
            for part in parts[1:]:
                total = total & part if isinstance(node.op, ast.And) else total | part
            return total
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return ~logical(node.operand)
        if isinstance(node, ast.Compare):
            total, left = None, value(node.left)
            for kind, other in zip(node.ops, node.comparators):
                if isinstance(kind, (ast.In, ast.NotIn)):
                    part = among(left, other)
                    part = ~part if isinstance(kind, ast.NotIn) else part
                    right = None
                else:
                    right = value(other)
                    part = _compare(_COMPARE[type(kind)], left, right, condition)
                total, left = part if total is None else total & part, right
            assert total is not None                    # a comparison has at least one part
            return total
        found = _as_logical(value(node)) if isinstance(node, ast.Name) else None
        if found is None:
            raise _stop(condition, "it must be true or false for each cell")
        return found

    def among(column: Any, node: ast.expr) -> pd.Series:
        if not isinstance(node, (ast.List, ast.Tuple)) or not isinstance(column, pd.Series):
            raise _stop(condition, "'in' needs a column before it and a list after it")
        chosen = set(ident_names([value(item) for item in node.elts]))
        named = pd.Series(named_values(column), index=column.index, dtype=object)
        return named.isin(chosen).astype("boolean")     # missing is in no list, as in %in%

    return logical(tree).fillna(False).to_numpy(dtype=bool)
