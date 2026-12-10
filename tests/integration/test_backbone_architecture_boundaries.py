"""Integration and static architectural boundary tests for UVM Backbone v0.1."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pytest
import torch

from uvm.architectures import (
    UVMBackbone,
    UVMBackboneConfig,
    UVMPANNeck,
    UVMPANNeckConfig,
    build_backbone,
)
from uvm.core import set_seed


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
def test_architecture_dependency_dag_and_zero_torch_nn_shortcuts() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    arch_dir = repo_root / "uvm" / "architectures"
    layers_dir = repo_root / "uvm" / "layers"
    ops_dir = repo_root / "uvm" / "ops"

    forbidden_for_arch = (
        "uvm.tasks",
        "uvm.training",
        "uvm.evaluation",
        "uvm.data",
        "uvm.api",
        "uvm.inference",
        "uvm.export",
        "uvm.instances",
        "torchvision",
        "timm",
        "ultralytics",
    )
    for py_file in arch_dir.glob("*.py"):
        imports = _collect_imports(py_file)
        for mod in imports:
            for forbidden in forbidden_for_arch:
                assert not mod.startswith(forbidden), f"{py_file.name} illegally imports {mod}"
            assert not mod.startswith("torch.nn"), f"{py_file.name} imports torch.nn ({mod})"

    import uvm.architectures as arch_pkg

    assert not hasattr(arch_pkg, "CLASSIFIER_REGISTRY")
    assert not hasattr(arch_pkg, "DETECTOR_REGISTRY")

    for py_file in [*layers_dir.glob("*.py"), *ops_dir.glob("*.py")]:
        imports = _collect_imports(py_file)
        for mod in imports:
            assert not mod.startswith("uvm.architectures"), f"{py_file.name} imports {mod}"
            assert not mod.startswith("uvm.tasks"), f"{py_file.name} imports {mod}"
            assert not mod.startswith("uvm.vision"), f"{py_file.name} imports {mod}"
            assert not mod.startswith("uvm.instances"), f"{py_file.name} imports {mod}"
            assert not mod.startswith("torch.nn"), f"{py_file.name} imports torch.nn ({mod})"


@pytest.mark.integration
def test_backbone_and_neck_end_to_end_pipeline_and_state_roundtrip(
    device: torch.device,
) -> None:
    set_seed(123)
    backbone = build_backbone("uvm_backbone", preset="small", device=device)
    neck = UVMPANNeck(UVMPANNeckConfig.for_backbone(backbone), device=device)

    x = torch.randn(2, 3, 256, 384, device=device, requires_grad=True)
    backbone.train()
    neck.train()

    stage_feats = backbone(x)
    pyramid_feats = neck(stage_feats)

    assert tuple(pyramid_feats.keys()) == ("P3", "P4", "P5")
    assert pyramid_feats["P3"].shape == (2, 128, 32, 48)
    assert pyramid_feats["P4"].shape == (2, 128, 16, 24)
    assert pyramid_feats["P5"].shape == (2, 128, 8, 12)

    loss = sum(feat.pow(2).mean() for feat in pyramid_feats.values())
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    # State dict save/load fidelity
    backbone.eval()
    neck.eval()
    with torch.no_grad():
        ref = neck(backbone(x.detach()))

    buf = io.BytesIO()
    torch.save({"backbone": backbone.state_dict(), "neck": neck.state_dict()}, buf)
    buf.seek(0)
    payload = torch.load(buf, map_location=device, weights_only=True)

    backbone_clone = UVMBackbone(UVMBackboneConfig.from_preset("small"), device=device)
    neck_clone = UVMPANNeck(UVMPANNeckConfig.for_backbone(backbone_clone), device=device)
    backbone_clone.load_state_dict(payload["backbone"])
    neck_clone.load_state_dict(payload["neck"])
    backbone_clone.eval()
    neck_clone.eval()

    with torch.no_grad():
        reloaded = neck_clone(backbone_clone(x.detach()))

    for level in ("P3", "P4", "P5"):
        assert torch.allclose(ref[level], reloaded[level])
