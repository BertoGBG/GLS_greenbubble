"""Every function that adds a linopy constraint must be listed in docs/custom_constraints.rst."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "custom_constraints.rst"


def _functions_adding_constraints():
    """Top-level function names in scripts/*.py whose body calls ``.add_constraints(``."""
    found = set()
    for path in (ROOT / "scripts").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "add_constraints"):
                    found.add(node.name)
                    break
    return found


def test_every_custom_constraint_is_documented():
    doc = DOC.read_text(encoding="utf-8")
    missing = sorted(f for f in _functions_adding_constraints() if f"``{f}``" not in doc)
    assert not missing, (
        f"Add these functions to {DOC.relative_to(ROOT)}: {missing}"
    )


def test_inventory_is_not_empty():
    assert _functions_adding_constraints(), "no custom constraints found; did the search break?"
