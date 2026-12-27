"""What the docs name exists: modules, functions, keyword arguments, and files."""

import ast
import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import pytest

import narcissus

ROOT = Path(__file__).parents[1]
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md")])
MODULES = {m.name for m in pkgutil.walk_packages(narcissus.__path__, "narcissus.")} | {"narcissus"}


def resolve(dotted):
    """The object at ``narcissus.stage.module.name``; AttributeError if there is none."""
    parts = dotted.split(".")
    n = max(i for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in MODULES)
    obj = importlib.import_module(".".join(parts[:n]))
    for part in parts[n:]:
        obj = getattr(obj, part)
    return obj


def exists(dotted):
    try:
        resolve(dotted)
    except AttributeError:
        return False
    except ModuleNotFoundError as error:
        return not error.name.startswith("narcissus")  # an optional dependency is not installed
    return True


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := dotted_name(node.value)):
        return f"{base}.{node.attr}"
    return None


def problems_in_code(blocks):
    """Names that do not resolve and calls whose arguments the function would refuse, over one page's blocks."""
    names, found = {}, []
    for block in blocks:
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "narcissus":
                names |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
            elif isinstance(node, ast.Import):
                names |= {a.asname: a.name for a in node.names if a.asname and a.name.startswith("narcissus")}
        for name in names.values():
            if not exists(name):
                found.append(f"import {name}")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Attribute, ast.Call)):
                continue
            name = dotted_name(node.func if isinstance(node, ast.Call) else node)
            if name is None or name.split(".")[0] not in names:
                continue
            head, *rest = name.split(".")
            full = ".".join([names[head], *rest])
            if not exists(full):
                found.append(f"{name} does not exist")
                continue
            try:
                obj = resolve(full)
            except ModuleNotFoundError:
                continue
            if not isinstance(node, ast.Call) or not callable(obj):
                continue
            starred = any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords)
            signature = inspect.signature(obj)
            try:
                bind = signature.bind_partial if starred else signature.bind
                bind(*[a for a in node.args if not isinstance(a, ast.Starred)], **{k.arg: 0 for k in node.keywords if k.arg})
            except TypeError as error:
                found.append(f"{name}(...): {error}")
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_docs_name_what_exists(page):
    text = page.read_text()
    found = problems_in_code(re.findall(r"^```python\n(.*?)^```", text, re.S | re.M))
    prose = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    stages = {m.split(".")[1] for m in MODULES if "." in m}
    short = {}  # `lensing` alone may mean the module of any stage
    for module in sorted(m for m in MODULES if m.count(".") == 2):
        short.setdefault(module.split(".")[-1], []).append(module)
    for name in set(re.findall(r"`([A-Za-z_][\w.]*\.\w+)(?:\([^`]*\))?`", prose)):
        head = name.split(".")[0]
        if re.search(r"\.(py|sh|md|json|npz|yaml|toml|fits|pksc)$", name) or name.startswith("shapepipe."):
            continue
        if head == "narcissus":
            candidates = [name]
        elif head in stages:
            candidates = [f"narcissus.{name}"]
        else:
            candidates = [module + name[len(head):] for module in short.get(head, [])]
        if candidates and not any(exists(c) for c in candidates):
            found.append(f"`{name}` does not exist")
    for path in set(re.findall(r"(?:validation|tests|docs|examples|analyses|src)/[\w./-]*[A-Za-z0-9](?![\w*{<])", text)):
        if not (ROOT / path).exists():
            found.append(f"no file {path}")
    assert not found, "\n".join(found)
