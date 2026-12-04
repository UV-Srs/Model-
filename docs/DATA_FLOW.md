# UVM — Data & Execution Flow (`UVM Core v0.1` — `v0.1.0`)

This document traces the exact runtime execution flows implemented in `v0.1.0`.

---

## 1. Forward, Loss, Backward & Optimization Flow

```mermaid
sequenceDiagram
    participant Loader as Batch Iterable (x, y)
    participant Trainer as Trainer / train_one_epoch
    participant Model as UVMMnistCNN (UVMModule)
    participant Ops as uvm.ops + torch.autograd
    participant Loss as CrossEntropyLoss
    participant Opt as SGD / Adam (Optimizer)

    Loader->>Trainer: (x, y) moved to resolved device
    Trainer->>Model: model.train(True)
    Trainer->>Opt: optimizer.zero_grad(set_to_none=True)
    Trainer->>Model: model(x)
    Model->>Ops: Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear -> ReLU -> Linear
    Ops-->>Trainer: logits (N, C)
    Trainer->>Ops: assert_finite(logits)
    Trainer->>Loss: criterion(logits, y)
    Loss->>Ops: log_softmax (log-sum-exp) -> gather -> nll -> mean
    Ops-->>Trainer: scalar loss (finite-checked)
    Trainer->>Ops: loss.backward() [PyTorch autograd populates UVMParameter.grad]
    Trainer->>Opt: optimizer.step()
    Opt->>Ops: assert finite grads -> update UVMParameter.data under no_grad
```

---

## 2. Tensor Shape Progression in `UVMMnistCNN`

With default parameters (`in_channels=1`, `base_channels=16`, `hidden_dim=64`, `num_classes=10`):

1. **Input Batch:** `(N, 1, 28, 28)` (`float32`, validated by `UVMMnistCNN.forward`)
2. **Conv2d(1 -> 16, k=3, s=1, p=1) + ReLU:** `(N, 16, 28, 28)`
3. **MaxPool2d(k=2, s=2):** `(N, 16, 14, 14)`
4. **Conv2d(16 -> 32, k=3, s=1, p=1) + ReLU:** `(N, 32, 14, 14)`
5. **MaxPool2d(k=2, s=2):** `(N, 32, 7, 7)`
6. **Flatten(start_dim=1, end_dim=-1):** `(N, 1568)`
7. **Linear(1568 -> 64) + ReLU:** `(N, 64)`
8. **Linear(64 -> 10):** `(N, 10)` raw unnormalized logits
9. **CrossEntropyLoss(logits, targets `(N,)`):** scalar loss tensor

---

## 3. Held-Out Evaluation Flow

1. `evaluate_classifier(model, criterion, dataloader, device)` resolves the device via `resolve_device(device)`.
2. Saves `was_training = model.training` and sets `model.eval()`.
3. Inside `try ... finally: model.train(was_training)` and `with torch.no_grad():`:
   - Transfers `(inputs, targets)` to `target_device`.
   - Computes `logits = model(inputs)` and verifies `assert_finite(logits)`.
   - Computes `loss = criterion(logits, targets)` and verifies `assert_finite(loss)`.
   - Accumulates weighted loss, exact prediction matches, and per-class correct/total counts.
4. Raises `UVMDataValidationError` if 0 samples were evaluated; otherwise returns `EvaluationResult`.

---

## 4. Independent Model Bundle & Atomic Checkpoint Flow

```text
save_independent_model(root_dir, model, model_id, ...)
  ├── Check bundle_dir = root_dir / model_id does NOT exist (else UVMCheckpointError)
  ├── Create bundle_dir/
  ├── Atomic JSON writes (mkstemp + fsync + os.replace):
  │     ├── model_config.json (model_id, task, architecture_name, architecture_hash)
  │     ├── architecture_config.json
  │     ├── labels.json
  │     ├── preprocessing_config.json
  │     ├── training_metadata.json
  │     └── evaluation_metrics.json
  └── Atomic checkpoint write (mkstemp + torch.save + os.replace):
        └── checkpoints/model.pt
              ├── format_version = 1
              ├── architecture_hash (SHA-256 of canonical JSON config)
              ├── model_state_dict (detached CPU tensors)
              └── optimizer_state_dict (optional, detached CPU tensors)
```

On `load_checkpoint(...)`:
1. Loads payload via `torch.load(target, map_location="cpu", weights_only=True)`.
2. Verifies `format_version == 1` and optional `architecture_hash` parity.
3. Calls `model.load_state_dict(...)` (checking exact keys under `strict=True` and exact tensor shapes always) and optionally restores `optimizer.load_state_dict(...)`.
