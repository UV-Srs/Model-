# CLAUDE.md — Instructions for Claude Agents

**Canonical Reference:** Read [AGENTS.md](AGENTS.md) first. `AGENTS.md` is the authoritative source for UVM's architecture, milestone rules, coding standards, commands, and restrictions.

---

## Quick Orientation for Claude

1. **Before Reading or Editing Code:**
   - Read [AGENTS.md](AGENTS.md), [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md), and [docs/DEPENDENCY_GRAPH.md](docs/DEPENDENCY_GRAPH.md).
   - Consult [docs/MODULE_REFERENCE.md](docs/MODULE_REFERENCE.md) and [docs/DATA_FLOW.md](docs/DATA_FLOW.md) for exact signatures, tensor shapes, and execution flows.
   - Check [docs/DECISION_LOG.md](docs/DECISION_LOG.md) before proposing changes to core abstractions (`UVMModule`, `UVMParameter`, `uvm.ops`, `im2col`, checkpoints).

2. **Before Adding Any Component:**
   - Follow [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md) and [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md).
   - Confirm the target work belongs to the active, approved milestone in [docs/DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md).
   - Never introduce `torch.nn.*`, `torch.optim.*`, `torchvision.models`, `timm`, or pretrained weights.

3. **Before Claiming Completion:**
   - Execute inside `.venv`:
     - `.\.venv\Scripts\pytest.exe -v`
     - `.\.venv\Scripts\ruff.exe check uvm tests examples`
     - `.\.venv\Scripts\mypy.exe uvm`
   - Update affected documentation (`docs/MODULE_REFERENCE.md`, `docs/DECISION_LOG.md`, `CHANGELOG.md`) so docs never drift from implemented code.
   - Report actual observed outputs and any skipped hardware tests (e.g., `@pytest.mark.cuda` on CPU-only hosts).

