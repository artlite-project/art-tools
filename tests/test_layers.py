"""Who may import whom: ``isa`` nothing of the package, ``npu`` and ``sim`` only ``isa``, ``checks`` all of them, the commands everything. Nothing but numpy from outside."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "arttools"
ALLOWED = {"isa": {"isa"}, "npu": {"npu", "isa"}, "sim": {"sim", "isa"}, "checks": {"checks", "npu", "sim", "isa"}}
FILES = sorted(p.relative_to(ROOT) for p in ROOT.rglob("*.py"))


def imports(path: Path) -> list[tuple[str, ...]]:
    """The modules that a file imports, as parts; relative ones start with "arttools"."""
    package = ("arttools", *path.parent.parts)
    out: list[tuple[str, ...]] = []
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(node, ast.Import):
            out += [tuple(a.name.split(".")) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (*package[:len(package) - node.level + 1], *(node.module.split(".") if node.module else ())) if node.level else tuple((node.module or "").split("."))
            out += [(*base, a.name) for a in node.names] if len(base) == 1 and node.level else [base]
    return out


@pytest.mark.parametrize("path", FILES, ids=str)
def test_layers(path: Path) -> None:
    layer = path.parts[0] if len(path.parts) > 1 else ""
    for name in imports(path):
        if name[0] == "arttools":
            assert not layer or len(name) == 1 or name[1] in ALLOWED[layer] or name[1] == "__version__", f"{path} imports {'.'.join(name)}"
        else:
            assert name[0] == "numpy" or name[0] in sys.stdlib_module_names, f"{path} imports {name[0]}"
