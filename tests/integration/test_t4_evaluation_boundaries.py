"""Integration and AST boundary tests for UVM Trainer v0.1 Stage T4."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


@pytest.mark.integration
def test_t4_evaluation_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    eval_files = list((repo_root / "uvm" / "evaluation").glob("*.py"))
    forbidden_for_eval = (
        "uvm.training",
        "uvm.instances",
        "uvm.vision",
        "uvm.data",
        "uvm.tasks",
        "uvm.architectures",
        "uvm.geometry",
        "uvm.api",
    )
    for py_file in eval_files:
        for mod in _collect_imports(py_file):
            for bad in forbidden_for_eval:
                assert not mod.startswith(bad), f"{py_file.name} illegally imports {mod}"

    for pkg in ("core", "data", "architectures", "layers", "ops"):
        for py_file in (repo_root / "uvm" / pkg).glob("*.py"):
            for mod in _collect_imports(py_file):
                assert not mod.startswith("uvm.evaluation"), f"{pkg}/{py_file.name} imports {mod}"
