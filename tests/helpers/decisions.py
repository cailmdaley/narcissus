"""Parse Narcissus's ``@sc`` tags, ASTRA ``Values:`` pins, pytest markers, and ``CONTRACTS``.

Static AST-only verification (never imports or executes target modules):

* ``load_record(path)`` loads ``astra.yaml`` and expands local ``analyses.<id>.path``
  sub-analyses without following upward parent back-references (e.g. ``root: {path: ../..}``).
* ``scan_tags(root)`` collects ``@sc`` citations and local contracts from Python
  module-level comments, docstrings, and ``CONTRACTS`` files.
* ``value_errors(tags, record, root)`` resolves every ``Values: <ref> = <val>; ... .``
  entry against the AST of the tagged sites for that decision:
  - ``NAME`` or ``suffix.py#NAME``: top-level assignment / annotated assignment.
  - ``NAME[key]``: key lookup inside a top-level ``dict(...)`` or ``{...}`` literal.
  - ``Class.attr``: class body assignment / annotated field default.
  - ``func::param``: function positional or keyword-only default argument.
* ``decision_marker_errors(root, record)`` checks ``pytest.mark.decision(...)`` links
  in ``tests/test_*.py`` (decorators and module-level ``pytestmark``).
* ``import_violations(root)`` enforces ``forbid:`` and ``only:`` rules declared in
  ``src/narcissus/CONTRACTS``.

CLI usage from repository root::

    python -m tests.helpers.decisions src/narcissus/fields/lensing.py:1140
    python -m tests.helpers.decisions --decision spin2_convention
    python -m tests.helpers.decisions --all
    python -m tests.helpers.decisions --check
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import json
import re
import shlex
import sys
import tokenize
import warnings
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".felt", "site"}
_TAG_START = re.compile(r"^\s*@sc\b")
_TAG_LINE = re.compile(r"^\s*@sc(?:\s+\[([^\]]*)\])?(?:\s+([\w][\w.-]*))?\s*$")
_COMMENT_TAG = re.compile(r"^\s*#\s*(@sc\b.*)$")
_META_ITEM = re.compile(r"^([A-Za-z_][\w.-]*):([^,\s]+)$")
_VALUES_RE = re.compile(r"\bValues:\s*")
_FORBID_RE = re.compile(r"^\s*forbid:\s*(\S+)\s*->\s*(\S+)\s*$")
_ONLY_RE = re.compile(r"^\s*only:\s*(\S+)\s+may import\s+([^,\s]+(?:\s*,\s*[^,\s]+)*)\s*$")
_ONLY_IMPORTER_RE = re.compile(
    r"^\s*only:\s*(\S+)\s+may be imported by\s+(\S+(?:\s*,\s*\S+)*)\s*$"
)


@dataclass(frozen=True)
class Site:
    """Code location governed by an ``@sc`` tag."""

    path: str
    start: int
    end: int
    kind: str
    symbol: str = ""
    scope: str = ""


@dataclass(frozen=True)
class Tag:
    """One parsed ``@sc`` tag and the site it governs."""

    path: str
    line: int
    decisions: tuple[str, ...]
    ident: str | None
    meta: dict[str, tuple[str, ...]]
    prose: str
    site: Site | None


@dataclass(frozen=True)
class DecisionMarker:
    """One ``pytest.mark.decision(...)`` reference inside ``tests/``."""

    decision: str
    path: str
    line: int


@dataclass(frozen=True)
class DottedName:
    """Static representation of a dotted enum/attribute reference like ``Spin2Convention.IAU``."""

    name: str


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_record(path: Path, _visited: set[Path] | None = None) -> dict[str, Any]:
    """Load an ASTRA 0.1 record, expanding local downward ``path`` sub-analyses."""
    target = Path(path)
    if target.is_dir():
        target = target / "astra.yaml"
    resolved = target.resolve()
    visited = set() if _visited is None else set(_visited)
    if resolved in visited:
        return {}
    visited.add(resolved)
    doc = load_yaml(target)
    if not isinstance(doc, dict):
        return {}
    analyses = doc.get("analyses")
    if isinstance(analyses, dict):
        expanded: dict[str, Any] = {}
        parent_dir = target.parent.resolve()
        for name, entry in analyses.items():
            if isinstance(entry, dict) and "path" in entry and "url" not in entry:
                child = (parent_dir / entry["path"] / "astra.yaml").resolve()
                if child in visited or not child.parent.is_relative_to(parent_dir):
                    expanded[name] = entry
                elif not child.is_file():
                    raise FileNotFoundError(f"Declared sub-analysis {name!r} missing: {child}")
                else:
                    expanded[name] = load_record(child, visited)
            else:
                expanded[name] = entry
        doc = {**doc, "analyses": expanded}
    return doc


def iter_decisions(record: dict[str, Any], prefix: str = "") -> dict[str, dict[str, Any]]:
    """Return ``{decision_id: decision_dict}`` across root and expanded sub-analyses."""
    out: dict[str, dict[str, Any]] = {}
    for ident, value in (record.get("decisions") or {}).items():
        full = f"{prefix}.{ident}" if prefix else str(ident)
        out[full] = value if isinstance(value, dict) else {}
    for name, sub in (record.get("analyses") or {}).items():
        if isinstance(sub, dict) and ("decisions" in sub or "analyses" in sub):
            sub_prefix = f"{prefix}.{name}" if prefix else str(name)
            out.update(iter_decisions(sub, sub_prefix))
    return out


def decision_ids(record: dict[str, Any]) -> set[str]:
    return set(iter_decisions(record))


def _parse_tag_payload(payload: str, rel_path: str, line: int) -> tuple[dict[str, Any] | None, str | None]:
    if not _TAG_START.match(payload):
        return None, None
    match = _TAG_LINE.fullmatch(payload.strip())
    if not match:
        return None, f"{rel_path}:{line}: malformed @sc tag: {payload.strip()}"
    meta_text, ident = match.groups()
    meta: dict[str, list[str]] = {}
    if meta_text is not None:
        parts = [p.strip() for p in meta_text.split(",")]
        if not parts or any(not _META_ITEM.fullmatch(p) for p in parts):
            return None, f"{rel_path}:{line}: malformed @sc metadata: {meta_text!r}"
        for part in parts:
            key, val = part.split(":", 1)
            if key != "decision" and key in meta:
                return None, f"{rel_path}:{line}: duplicate @sc metadata key: {key}"
            meta.setdefault(key, []).append(val)
    decisions = tuple(meta.get("decision", ()))
    if ident is None and not decisions:
        return None, f"{rel_path}:{line}: @sc tag needs a decision citation or contract id"
    return {
        "decisions": decisions,
        "ident": ident,
        "meta": {k: tuple(v) for k, v in meta.items()},
    }, None


def _comment_prose(lines: list[str], index: int) -> str:
    prose = []
    for line in lines[index + 1 :]:
        if not line.strip():
            break
        if _COMMENT_TAG.match(line):
            continue
        if re.match(r"^\s*#", line):
            prose.append(re.sub(r"^\s*#\s?", "", line).strip())
        else:
            break
    return " ".join(p for p in prose if p)


def _node_symbol(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                return target.id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return ""


def _node_span(node: ast.AST) -> tuple[int, int]:
    starts = [getattr(node, "lineno", 1)]
    for dec in getattr(node, "decorator_list", ()):
        starts.append(dec.lineno)
    return min(starts), getattr(node, "end_lineno", starts[0])


def _scan_python_file(path: Path, rel_path: str) -> tuple[list[Tag], list[str]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tags: list[Tag] = []
    errors: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        return [], [f"{rel_path}:{exc.lineno}: syntax error: {exc.msg}"]

    # 1. Docstring tags on module, classes, and functions.
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    doc_nodes: list[ast.AST] = [tree]
    doc_nodes.extend(
        n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for node in doc_nodes:
        doc = ast.get_docstring(node, clean=False)
        if not doc:
            continue
        doc_stmt = node.body[0]  # type: ignore[attr-defined]
        offset = doc_stmt.lineno - 1
        doc_lines = doc.splitlines()
        for idx, line in enumerate(doc_lines):
            if not _TAG_START.match(line):
                continue
            parsed, err = _parse_tag_payload(line, rel_path, idx + 1 + offset)
            if err:
                errors.append(err)
                continue
            if parsed is None:
                continue
            prose_lines = []
            if parsed["ident"] is not None:
                for body in doc_lines[idx + 1 :]:
                    if not body.strip():
                        break
                    prose_lines.append(body.strip())
            if node is tree:
                site = Site(rel_path, 1, max(1, len(lines)), "python_module", "", "module")
            else:
                names = [node.name]  # type: ignore[attr-defined]
                cur = parents.get(node)
                while cur is not None and not isinstance(cur, ast.Module):
                    if isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.append(cur.name)
                    cur = parents.get(cur)
                start, end = _node_span(node)
                site = Site(rel_path, start, end, "python_declaration", ".".join(reversed(names)), "declaration")
            tags.append(
                Tag(
                    path=rel_path,
                    line=idx + 1 + offset,
                    decisions=parsed["decisions"],
                    ident=parsed["ident"],
                    meta=parsed["meta"],
                    prose=" ".join(prose_lines),
                    site=site,
                )
            )

    # 2. Module-level comment tags governing the immediately following statement.
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (IndentationError, tokenize.TokenError):
        tokens = []
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        m = _COMMENT_TAG.match(tok.string)
        if not m:
            continue
        parsed, err = _parse_tag_payload(m.group(1), rel_path, tok.start[0])
        if err:
            errors.append(err)
            continue
        if parsed is None:
            continue
        if tok.start[1] != 0:
            errors.append(
                f"{rel_path}:{tok.start[0]}: indented @sc comment governs nothing; "
                "place it in the enclosing docstring or at module indentation"
            )
            continue
        stmt = None
        inside = False
        for node in tree.body:
            n_start, n_end = _node_span(node)
            if n_start <= tok.start[0] <= n_end:
                errors.append(
                    f"{rel_path}:{tok.start[0]}: @sc tag inside a top-level statement governs nothing; "
                    "move it above the statement"
                )
                inside = True
                break
            if n_start > tok.start[0]:
                stmt = node
                break
        if inside:
            continue
        if "file" in parsed["meta"].get("scope", ()):
            site = Site(rel_path, 1, max(1, len(lines)), "python_file", "", "file")
        elif stmt is None:
            errors.append(f"{rel_path}:{tok.start[0]}: @sc tag governs no statement")
            continue
        else:
            start, end = _node_span(stmt)
            kind = (
                "python_declaration"
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else "python_statement"
            )
            site = Site(rel_path, start, end, kind, _node_symbol(stmt), kind)
        prose = _comment_prose(lines, tok.start[0] - 1) if parsed["ident"] is not None else ""
        tags.append(
            Tag(
                path=rel_path,
                line=tok.start[0],
                decisions=parsed["decisions"],
                ident=parsed["ident"],
                meta=parsed["meta"],
                prose=prose,
                site=site,
            )
        )
    return tags, errors


def _scan_contracts_file(path: Path, rel_path: str) -> tuple[list[Tag], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    tags: list[Tag] = []
    errors: list[str] = []
    scope_dir = str(Path(rel_path).parent)
    for idx, line in enumerate(lines):
        payload = None
        m = _COMMENT_TAG.match(line)
        if m:
            payload = m.group(1)
        elif _TAG_START.match(line):
            payload = line
        if payload is None:
            continue
        parsed, err = _parse_tag_payload(payload, rel_path, idx + 1)
        if err:
            errors.append(err)
            continue
        if parsed is None:
            continue
        prose = []
        if parsed["ident"] is not None:
            for body in lines[idx + 1 :]:
                if not body.strip():
                    break
                prose.append(body.strip())
        site = Site(rel_path, 1, max(1, len(lines)), "contracts_file", "", scope_dir)
        tags.append(
            Tag(
                path=rel_path,
                line=idx + 1,
                decisions=parsed["decisions"],
                ident=parsed["ident"],
                meta=parsed["meta"],
                prose=" ".join(prose),
                site=site,
            )
        )
    return tags, errors


def scan_tags(root: Path) -> tuple[list[Tag], list[str]]:
    """Scan all Python and ``CONTRACTS`` files under ``root`` for ``@sc`` tags."""
    root = Path(root).resolve()
    tags: list[Tag] = []
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        rel_str = rel.as_posix()
        if path.name == "CONTRACTS":
            found, errs = _scan_contracts_file(path, rel_str)
        elif path.suffix == ".py":
            # Exclude test_decisions.py fixture strings from live scans only if inside test_decisions?
            # No: AST/tokenize ignores string literals unless they are docstrings, so scanning all .py is exact!
            found, errs = _scan_python_file(path, rel_str)
        else:
            continue
        tags.extend(found)
        errors.extend(errs)

    by_id: dict[str, list[Tag]] = {}
    for tag in tags:
        if tag.ident:
            by_id.setdefault(tag.ident, []).append(tag)
    for ident, items in sorted(by_id.items()):
        if len(items) > 1:
            locs = ", ".join(f"{t.path}:{t.line}" for t in items)
            errors.append(f"duplicate local-contract id {ident}: {locs}")
    return tags, errors


def tag_errors(tags: list[Tag], record: dict[str, Any]) -> list[str]:
    """Check bidirectional citations between ``@sc`` tags and ASTRA decisions."""
    defined = decision_ids(record)
    cited: set[str] = set()
    errors: list[str] = []
    for tag in tags:
        for dec in tag.decisions:
            cited.add(dec)
            if dec not in defined:
                errors.append(f"{tag.path}:{tag.line}: unknown decision {dec!r}")
    for missing in sorted(defined - cited):
        errors.append(f"decision {missing!r} has no @sc-tagged code site")
    return errors


# --- Static AST Values: resolver -------------------------------------------


def _eval_ast_value(node: ast.AST) -> Any:
    """Evaluate a restricted static AST expression (literals, unary +/-, tuples, simple dotted names)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_ast_value(node.operand)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return +val if isinstance(node.op, ast.UAdd) else -val
        raise ValueError("non-numeric unary op")
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_eval_ast_value(e) for e in node.elts)
    if isinstance(node, ast.Attribute):
        parts = [node.attr]
        cur: ast.AST = node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return DottedName(".".join(reversed(parts)))
    if isinstance(node, ast.Name):
        return DottedName(node.id)
    raise ValueError(f"unsupported static expression: {ast.unparse(node)}")


def _extract_dict_key(node: ast.AST, key: str) -> Any:
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and str(k.value) == key:
                return _eval_ast_value(v)
        raise KeyError(key)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if kw.arg == key:
                return _eval_ast_value(kw.value)
        raise KeyError(key)
    raise ValueError(f"not a static dict literal: {ast.unparse(node)}")


def _parse_expected_value(raw: str) -> Any:
    text = raw.strip()
    if text == "True":
        return True
    if text == "False":
        return False
    if text == "None":
        return None
    if (
        (text.startswith('b"') and text.endswith('"'))
        or (text.startswith("b'") and text.endswith("'"))
        or (text.startswith('"') and text.endswith('"'))
        or (text.startswith("'") and text.endswith("'"))
    ):
        return ast.literal_eval(text)
    if text.startswith("(") and text.endswith(")"):
        return tuple(ast.literal_eval(text))
    if text.startswith("[") and text.endswith("]"):
        return tuple(ast.literal_eval(text))
    try:
        Decimal(text)
        return Decimal(text)
    except InvalidOperation:
        pass
    if re.fullmatch(r"[A-Za-z_][\w.]*", text):
        return DottedName(text)
    return text


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (bool, bytes)) or isinstance(expected, (bool, bytes)):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, DottedName) or isinstance(expected, DottedName):
        return isinstance(actual, DottedName) and isinstance(expected, DottedName) and actual.name == expected.name
    if isinstance(actual, tuple) and isinstance(expected, tuple):
        return len(actual) == len(expected) and all(_values_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, (int, float, Decimal)) and isinstance(expected, (int, float, Decimal)):
        try:
            return Decimal(str(actual)) == Decimal(str(expected))
        except InvalidOperation:
            return False
    return actual == expected


def _parse_values_clause(rationale: str) -> list[tuple[str, str]]:
    """Extract ``(ref, raw_value)`` pairs from the trailing ``Values: ... .`` sentence."""
    flat = " ".join(str(rationale or "").split())
    m = _VALUES_RE.search(flat)
    if not m:
        return []
    rest = flat[m.end() :].strip()
    if rest.endswith("."):
        rest = rest[:-1].strip()
    pairs: list[tuple[str, str]] = []
    for item in rest.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            pairs.append((item, ""))
            continue
        ref, val = item.split("=", 1)
        pairs.append((ref.strip(), val.strip()))
    return pairs


def _resolve_ref_at_site(tree: ast.Module, site: Site, ref: str) -> tuple[bool, Any]:
    """Attempt to resolve ``ref`` inside the AST node governed by ``site``."""
    path_suffix = ""
    expr = ref
    if "#" in ref:
        path_suffix, expr = ref.split("#", 1)
        if not site.path.endswith(path_suffix):
            return False, None

    # Find the governed AST node matching site.start..site.end (top-level or nested method/class).
    node = None
    for candidate in ast.walk(tree):
        if not hasattr(candidate, "lineno"):
            continue
        c_start, c_end = _node_span(candidate)
        if c_start == site.start and c_end == site.end:
            node = candidate
            break
    if node is None:
        return False, None

    # Case 1: function/method default `func::param` (aligning defaults across posonlyargs + args)
    if "::" in expr:
        func_name, param = expr.split("::", 1)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != func_name:
            return False, None
        pos_args = list(node.args.posonlyargs) + list(node.args.args)
        defaults = node.args.defaults
        for arg, default in zip(pos_args[-len(defaults) :] if defaults else (), defaults):
            if arg.arg == param:
                return True, _eval_ast_value(default)
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if arg.arg == param and default is not None:
                return True, _eval_ast_value(default)
        return False, None

    # Case 2: dict key `DICT[key]`
    m_dict = re.fullmatch(r"([A-Za-z_]\w*)\[([^\]]+)\]", expr)
    if m_dict:
        var_name, key = m_dict.groups()
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == var_name for t in node.targets
        ):
            return True, _extract_dict_key(node.value, key)
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == var_name
            and node.value is not None
        ):
            return True, _extract_dict_key(node.value, key)
        return False, None

    # Case 3: class field `Class.attr`
    if "." in expr:
        cls_name, attr = expr.split(".", 1)
        if not isinstance(node, ast.ClassDef) or node.name != cls_name:
            return False, None
        for item in node.body:
            if isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name) and t.id == attr:
                        return True, _eval_ast_value(item.value)
            elif (
                isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
                and item.target.id == attr
                and item.value is not None
            ):
                return True, _eval_ast_value(item.value)
        return False, None

    # Case 4: module-level constant `NAME`
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == expr for t in node.targets
    ):
        return True, _eval_ast_value(node.value)
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == expr
        and node.value is not None
    ):
        return True, _eval_ast_value(node.value)
    return False, None


def value_errors(tags: list[Tag], record: dict[str, Any], root: Path) -> list[str]:
    """Verify every ``Values:`` entry in every decision rationale against tagged code sites."""
    root = Path(root).resolve()
    by_decision: dict[str, list[Tag]] = {}
    for tag in tags:
        for dec in tag.decisions:
            by_decision.setdefault(dec, []).append(tag)

    ast_cache: dict[str, ast.Module] = {}

    def get_ast(rel_path: str) -> ast.Module:
        if rel_path not in ast_cache:
            ast_cache[rel_path] = ast.parse((root / rel_path).read_text(encoding="utf-8"), filename=rel_path)
        return ast_cache[rel_path]

    errors: list[str] = []
    for dec_id, dec in sorted(iter_decisions(record).items()):
        pairs = _parse_values_clause(dec.get("rationale", ""))
        if not pairs:
            continue
        sites = [t.site for t in by_decision.get(dec_id, ()) if t.site and t.site.path.endswith(".py")]
        for ref, raw_expected in pairs:
            if not raw_expected:
                errors.append(f"{dec_id}: malformed Values entry {ref!r}")
                continue
            expected = _parse_expected_value(raw_expected)
            matches: list[tuple[Site, Any]] = []
            seen_sites: set[tuple[str, int, int]] = set()
            for site in sites:
                key = (site.path, site.start, site.end)
                if key in seen_sites:
                    continue
                seen_sites.add(key)
                try:
                    found, actual = _resolve_ref_at_site(get_ast(site.path), site, ref)
                except (KeyError, ValueError) as exc:
                    errors.append(f"{dec_id}: {ref} at {site.path}:{site.start} failed to resolve: {exc}")
                    continue
                if found:
                    matches.append((site, actual))
            if len(matches) == 0:
                errors.append(f"{dec_id}: Values ref {ref!r} resolved to 0 tagged sites")
            elif len(matches) > 1:
                locs = ", ".join(f"{s.path}:{s.start}" for s, _ in matches)
                errors.append(f"{dec_id}: Values ref {ref!r} is ambiguous across {len(matches)} sites ({locs})")
            else:
                site, actual = matches[0]
                if not _values_equal(actual, expected):
                    errors.append(
                        f"{dec_id}: Values mismatch for {ref!r} at {site.path}:{site.start}: "
                        f"record says {raw_expected!r}, code has {actual!r}"
                    )
    return errors


# --- Pytest decision markers ------------------------------------------------


def _extract_decision_calls(node: ast.AST, rel_path: str) -> list[DecisionMarker]:
    found: list[DecisionMarker] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "decision"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "mark"
            ):
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        found.append(DecisionMarker(arg.value, rel_path, sub.lineno))
    return found


def decision_markers(root: Path) -> list[DecisionMarker]:
    """Collect ``pytest.mark.decision(...)`` links from ``tests/test_*.py``."""
    tests_dir = Path(root).resolve() / "tests"
    if not tests_dir.is_dir():
        return []
    markers: list[DecisionMarker] = []
    for path in sorted(tests_dir.rglob("test_*.py")):
        if path.name == "test_decisions.py":
            continue
        rel = path.relative_to(Path(root).resolve()).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            ):
                markers.extend(_extract_decision_calls(node.value, rel))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "pytestmark"
                and node.value is not None
            ):
                markers.extend(_extract_decision_calls(node.value, rel))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    markers.extend(_extract_decision_calls(dec, rel))
    return markers


def decision_marker_errors(root: Path, record: dict[str, Any], *, require_all: bool = False) -> list[str]:
    defined = decision_ids(record)
    markers = decision_markers(root)
    errors: list[str] = []
    seen: set[str] = set()
    for m in markers:
        seen.add(m.decision)
        if m.decision not in defined:
            errors.append(f"{m.path}:{m.line}: pytest.mark.decision cites unknown decision {m.decision!r}")
    if require_all:
        for uncovered in sorted(defined - seen):
            errors.append(f"decision {uncovered!r} has no pytest.mark.decision test link")
    return errors


# --- CONTRACTS import boundaries --------------------------------------------


def _dotted_name(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


def _module_name(path: Path, package: Path) -> str:
    parts = list(path.relative_to(package).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([package.name, *parts])


def import_violations(root: Path, package_rel: str = "src/narcissus") -> list[str]:
    """Check Python imports under ``package_rel`` against ``CONTRACTS`` files."""
    root = Path(root).resolve()
    package = root / package_rel
    if not package.is_dir():
        return []
    contract_files = [
        p for p in sorted(root.rglob("CONTRACTS")) if not any(part in _SKIP_DIRS for part in p.parts)
    ]
    rules: list[dict[str, Any]] = []
    for cf in contract_files:
        scope = cf.parent.resolve()
        ident = cf.stem
        for lineno, line in enumerate(cf.read_text(encoding="utf-8").splitlines(), 1):
            m_tag = _TAG_LINE.fullmatch(line.strip())
            if m_tag and m_tag.group(2):
                ident = m_tag.group(2)
                continue
            m = _FORBID_RE.match(line)
            if m:
                rules.append({"kind": "forbid", "source": m.group(1), "target": m.group(2), "id": ident, "scope": scope})
                continue
            m = _ONLY_IMPORTER_RE.match(line)
            if m:
                rules.append({"kind": "only_importers", "target": m.group(1), "source": m.group(2), "id": ident, "scope": scope})
                continue
            m = _ONLY_RE.match(line)
            if m:
                rules.append({"kind": "only", "source": m.group(1), "target": m.group(2), "id": ident, "scope": scope})

    violations: list[str] = []
    for path in sorted(package.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in path.relative_to(package).parts):
            continue
        mod = _module_name(path, package)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports: list[tuple[int, str]] = []
        module_aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    target = alias.name if alias.asname else local
                    module_aliases[local] = target
                    imports.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = mod.split(".")
                    pkg_parts = parts if path.name == "__init__.py" else parts[:-1]
                    up = max(0, node.level - 1)
                    base_parts = pkg_parts[: len(pkg_parts) - up]
                    base = ".".join([*base_parts, *([base] if base else [])])
                for alias in node.names:
                    local = alias.asname or alias.name
                    target = f"{base}.{alias.name}" if (base and alias.name != "*") else base
                    if alias.name != "*":
                        module_aliases[local] = target
                    imports.append((node.lineno, target))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                dotted = _dotted_name(node)
                if dotted:
                    first, *tail = dotted.split(".")
                    if first in module_aliases and tail:
                        imports.append((node.lineno, ".".join([module_aliases[first], *tail])))

        rel = path.relative_to(root).as_posix()
        for rule in rules:
            if not path.resolve().is_relative_to(rule["scope"]):
                continue
            if rule["kind"] == "only_importers":
                allowed = [p.strip() for p in rule["source"].split(",")]
                for lineno, target in imports:
                    if fnmatch.fnmatchcase(target, rule["target"]) and not any(
                        fnmatch.fnmatchcase(mod, pat) for pat in allowed
                    ):
                        violations.append(f"{rel}:{lineno}: {rule['id']}: {mod} imports {target}")
            elif fnmatch.fnmatchcase(mod, rule["source"]):
                for lineno, target in imports:
                    if rule["kind"] == "forbid" and fnmatch.fnmatchcase(target, rule["target"]):
                        violations.append(f"{rel}:{lineno}: {rule['id']}: {mod} imports {target}")
                    elif rule["kind"] == "only":
                        allowed = [p.strip() for p in rule["target"].split(",")]
                        if not any(
                            (target.split(".", 1)[0] in sys.stdlib_module_names if pat == "stdlib" else fnmatch.fnmatchcase(target, pat))
                            for pat in allowed
                        ):
                            violations.append(f"{rel}:{lineno}: {rule['id']}: {mod} imports {target}")
    return sorted(set(violations))


# --- Universe completeness & exclusion check --------------------------------


def universe_errors(record: dict[str, Any]) -> list[str]:
    """Verify universes cover every decision with valid, non-excluded options."""
    decisions = iter_decisions(record)
    universes = record.get("universes") or {}
    errors: list[str] = []
    if "committed" not in universes:
        errors.append("astra.yaml: missing required universe 'committed'")
    resolved: dict[str, dict[str, str]] = {}

    def resolve_u(name: str, stack: set[str]) -> dict[str, str]:
        if name in resolved:
            return resolved[name]
        if name in stack:
            errors.append(f"universe cycle involving {name!r}")
            return {}
        u = universes.get(name) or {}
        base: dict[str, str] = {}
        parent = u.get("derived_from")
        if parent:
            if parent not in universes:
                errors.append(f"universe {name!r} derives from unknown universe {parent!r}")
            else:
                base = dict(resolve_u(parent, stack | {name}))
        base.update(u.get("decisions") or {})
        resolved[name] = base
        return base

    for uname in sorted(universes):
        sel = resolve_u(uname, set())
        for dec_id, dec in sorted(decisions.items()):
            if dec_id not in sel:
                errors.append(f"universe {uname!r} does not select an option for {dec_id!r}")
                continue
            opt_id = sel[dec_id]
            options = dec.get("options") or {}
            if opt_id not in options:
                errors.append(f"universe {uname!r} selects unknown option {opt_id!r} for {dec_id!r}")
            elif isinstance(options[opt_id], dict) and options[opt_id].get("excluded"):
                errors.append(f"universe {uname!r} selects excluded option {dec_id}:{opt_id}")
        for extra in sorted(set(sel) - set(decisions)):
            errors.append(f"universe {uname!r} selects unknown decision {extra!r}")
    return errors


def recipe_errors(record: dict[str, Any], root: Path) -> list[str]:
    """Verify every ``narcissus-validate`` recipe parses cleanly and references an existing script."""
    root = Path(root).resolve()
    src_dir = str(root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from narcissus._validate_cli import parse_args as parse_validate_args
    errors: list[str] = []

    def walk(doc: dict[str, Any], prefix: str = "") -> None:
        for out_id, out in (doc.get("outputs") or {}).items():
            full_id = f"{prefix}.{out_id}" if prefix else str(out_id)
            cmd = str(((out or {}).get("recipe") or {}).get("command") or "").strip()
            if not cmd.startswith("narcissus-validate "):
                continue
            tokens = shlex.split(cmd)[1:]
            try:
                parsed, _ = parse_validate_args(tokens)
            except SystemExit as exc:
                errors.append(f"{full_id}: narcissus-validate parse error ({exc}): {cmd}")
                continue
            base = (root / "tests") if parsed.pytest else (root / "validation")
            target = base / parsed.target
            if not target.is_file():
                errors.append(f"{full_id}: missing target script {target.relative_to(root)}")
        for name, sub in (doc.get("analyses") or {}).items():
            if isinstance(sub, dict) and ("outputs" in sub or "analyses" in sub):
                sub_prefix = f"{prefix}.{name}" if prefix else str(name)
                walk(sub, sub_prefix)

    walk(record)
    return errors


def repository_errors(root: Path, *, require_all_test_markers: bool = False) -> list[str]:
    """Run the full static record-integrity check on a repository."""
    root = Path(root).resolve()
    record = load_record(root / "astra.yaml")
    tags, parse_errs = scan_tags(root)
    return [
        *parse_errs,
        *tag_errors(tags, record),
        *value_errors(tags, record, root),
        *decision_marker_errors(root, record, require_all=require_all_test_markers),
        *import_violations(root),
        *universe_errors(record),
        *recipe_errors(record, root),
    ]


# --- CLI (`python -m tests.helpers.decisions`) ------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or check Narcissus @sc tags and ASTRA decisions.")
    parser.add_argument("locations", nargs="*", metavar="PATH[:LINE]")
    parser.add_argument("--all", action="store_true", help="list all @sc tags")
    parser.add_argument("--decision", metavar="ID", help="list sites citing a decision")
    parser.add_argument("--check", action="store_true", help="run all static integrity checks")
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    record = load_record(root / "astra.yaml")
    decisions = iter_decisions(record)
    tags, parse_errs = scan_tags(root)

    if args.check:
        errs = repository_errors(root)
        if args.json:
            print(json.dumps({"decisions": len(decisions), "tags": len(tags), "errors": errs}, indent=2))
        else:
            print(f"Checked {len(decisions)} decisions, {len(tags)} @sc tags: {len(errs)} error(s).")
            for e in errs:
                print(f"ERROR: {e}")
        return 1 if errs else 0

    selected: list[Tag] = []
    if args.all:
        selected = tags
    elif args.decision:
        selected = [t for t in tags if args.decision in t.decisions]
    elif args.locations:
        for loc in args.locations:
            m = re.match(r"^(.*?)(?::(\d+))?$", loc)
            assert m is not None
            p = (Path(m.group(1)).resolve()).relative_to(root).as_posix()
            line = int(m.group(2)) if m.group(2) else None
            for t in tags:
                if t.path == p and (line is None or (t.site and t.site.start <= line <= t.site.end)):
                    selected.append(t)
    else:
        parser.error("provide PATH[:LINE], --all, --decision ID, or --check")

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "path": t.path,
                        "line": t.line,
                        "decisions": list(t.decisions),
                        "id": t.ident,
                        "prose": t.prose,
                    }
                    for t in selected
                ],
                indent=2,
            )
        )
    else:
        for t in selected:
            head = f"{t.path}:{t.line} [{', '.join(f'{k}:{v}' for k, vs in t.meta.items() for v in vs)}]"
            if t.ident:
                head += f" {t.ident}"
            print(head)
            if t.prose:
                print(f"  {t.prose}")
            for d in t.decisions:
                if d in decisions:
                    print(f"  Decision {d}: {decisions[d].get('label', d)}")
    return 1 if parse_errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
