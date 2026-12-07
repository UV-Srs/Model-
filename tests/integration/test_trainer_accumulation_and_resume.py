"""Integration tests for DAG boundaries, gradient accumulation, sparse grads, and resume."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.core import (
    DeterministicBatchLoader,
    TaskEvalResult,
    TaskStepResult,
    TrainableTaskProtocol,
    UVMConfigError,
    UVMModule,
    UVMParameter,
    move_batch_to_device,
    set_seed,
)
from uvm.layers import GELU, Conv2d, CrossEntropyLoss, Flatten, LayerNorm, Linear, Sequential
from uvm.training import (
    CHECKPOINT_FORMAT_VERSION,
    SGD,
    AdamW,
    BatchMetrics,
    Callback,
    CallbackContext,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    ProgressLogger,
    Trainer,
    TrainingHistory,
    WarmupLRScheduler,
    load_checkpoint,
    save_checkpoint,
)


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


class _DeterministicProbeModel(UVMModule):
    """Batch-size-invariant Conv/LayerNorm/Linear model for exact accumulation checks."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.net = Sequential(
            Conv2d(2, 4, kernel_size=3, padding=1),
            LayerNorm((4, 6, 6)),
            GELU(),
            Flatten(),
            Linear(4 * 6 * 6, num_classes),
        )
        # Unused sparse parameter exercising grad is None safety cleanly
        self.unused_head = Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class _DictMultiMetricTask:
    """Custom non-classification task using nested dict batches and arbitrary metrics."""

    task_name = "custom_multimetric"

    def __init__(self, criterion: CrossEntropyLoss, *, skip_unused: bool = True) -> None:
        self.criterion = criterion
        self.skip_unused = skip_unused

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        return move_batch_to_device(batch, device)

    def train_step(self, model: UVMModule, batch: dict[str, Any]) -> TaskStepResult:
        images: torch.Tensor = batch["inputs"]["image"]
        targets: torch.Tensor = batch["targets"]["label"]
        logits = model(images)
        ce_loss = self.criterion(logits, targets)
        reg_term = 0.05 * logits.pow(2).mean()
        total = ce_loss + reg_term
        return TaskStepResult(
            loss=total,
            batch_size=int(targets.shape[0]),
            primary_metric=None,
            metrics={
                "loss_ce": float(ce_loss.detach().item()),
                "loss_reg": float(reg_term.detach().item()),
            },
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Any,
        device: torch.device,
    ) -> TaskEvalResult:
        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_ce = 0.0
        total_n = 0
        try:
            with torch.no_grad():
                for batch in dataloader:
                    dev_b = self.move_batch_to_device(batch, device)
                    images = dev_b["inputs"]["image"]
                    targets = dev_b["targets"]["label"]
                    logits = model(images)
                    ce = self.criterion(logits, targets)
                    loss = ce + 0.05 * logits.pow(2).mean()
                    n = int(targets.shape[0])
                    total_loss += float(loss.item()) * n
                    total_ce += float(ce.item()) * n
                    total_n += n
        finally:
            model.train(was_training)
        pseudo_iou = max(0.0, 1.0 - (total_ce / total_n) / 5.0)
        return TaskEvalResult(
            loss=total_loss / total_n,
            primary_metric_name="mIoU",
            primary_metric_value=pseudo_iou,
            metrics={"mIoU": pseudo_iou, "val_ce": total_ce / total_n},
        )


@pytest.mark.integration
def test_core_and_training_dependency_dag_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    core_dir = repo_root / "uvm" / "core"
    train_dir = repo_root / "uvm" / "training"

    for py_file in core_dir.glob("*.py"):
        imports = _collect_imports(py_file)
        for mod in imports:
            for forbidden in ("uvm.training", "uvm.tasks", "uvm.layers", "uvm.ops", "uvm.data"):
                assert not mod.startswith(forbidden), f"core/{py_file.name} imports {mod}"

    for py_file in train_dir.glob("*.py"):
        imports = _collect_imports(py_file)
        for mod in imports:
            for forbidden in ("uvm.tasks", "uvm.data", "uvm.architectures"):
                assert not mod.startswith(forbidden), f"training/{py_file.name} imports {mod}"


@pytest.mark.integration
def test_gradient_accumulation_unequal_and_incomplete_windows_equivalence(
    device: torch.device,
) -> None:
    set_seed(7)
    x_all = torch.randn(10, 2, 6, 6, device=device)
    y_all = torch.tensor([0, 1, 2, 0, 1, 2, 1, 0, 2, 1], dtype=torch.int64, device=device)

    # Full-batch reference: window 1 size 8 (samples[0:8]), incomplete tail size 2 (samples[8:10])
    set_seed(99)
    ref_model = _DeterministicProbeModel(num_classes=3).to(device)
    ref_opt = AdamW(ref_model.parameters(), lr=0.01, weight_decay=0.02)
    ref_sched = WarmupLRScheduler(
        ref_opt, warmup_steps=2, after_scheduler="cosine", total_steps=4, start_factor=0.5
    )
    ref_lr_mon = LearningRateMonitor(record_batches=True)
    ref_trainer = Trainer(
        ref_model,
        CrossEntropyLoss(),
        ref_opt,
        device=device,
        gradient_accumulation_steps=1,
        scheduler=ref_sched,
        scheduler_step_on="batch",
        grad_clip_max_norm=1.0,
        callbacks=[ref_lr_mon],
    )
    ref_batches = [(x_all[:8], y_all[:8]), (x_all[8:10], y_all[8:10])]
    ref_hist = ref_trainer.fit(ref_batches, epochs=2)

    # Accumulated unequal micro-batches:
    # Window 1 (4 micro-batches -> sizes 3, 2, 1, 2 -> total 8);
    # Incomplete final window (size 1 + 1 -> total 2)
    set_seed(99)
    acc_model = _DeterministicProbeModel(num_classes=3).to(device)
    acc_opt = AdamW(acc_model.parameters(), lr=0.01, weight_decay=0.02)
    acc_sched = WarmupLRScheduler(
        acc_opt, warmup_steps=2, after_scheduler="cosine", total_steps=4, start_factor=0.5
    )
    acc_lr_mon = LearningRateMonitor(record_batches=True)
    clip_norms: list[float | None] = []

    class _StepRecorder(Callback):
        def on_batch_end(
            self, batch_idx: int, batch_metrics: BatchMetrics, context: CallbackContext
        ) -> None:
            clip_norms.append(batch_metrics.grad_norm)

    acc_trainer = Trainer(
        acc_model,
        CrossEntropyLoss(),
        acc_opt,
        device=device,
        gradient_accumulation_steps=4,
        scheduler=acc_sched,
        scheduler_step_on="batch",
        grad_clip_max_norm=1.0,
        callbacks=[acc_lr_mon, _StepRecorder()],
    )
    micro_batches = [
        (x_all[0:3], y_all[0:3]),
        (x_all[3:5], y_all[3:5]),
        (x_all[5:6], y_all[5:6]),
        (x_all[6:8], y_all[6:8]),
        (x_all[8:9], y_all[8:9]),
        (x_all[9:10], y_all[9:10]),
    ]
    acc_hist = acc_trainer.fit(micro_batches, epochs=2)

    # Optimizer updates and batch scheduler steps occur once per window (2 per epoch -> 4 total)
    acc_step_lrs = [
        (r["epoch"], r["global_step"], r["lr"])
        for r in acc_lr_mon.records
        if r["boundary"] == "batch"
    ]
    ref_step_lrs = [
        (r["epoch"], r["global_step"], r["lr"])
        for r in ref_lr_mon.records
        if r["boundary"] == "batch"
    ]
    assert [(e, g) for e, g, _ in acc_step_lrs] == [(e, g) for e, g, _ in ref_step_lrs]
    assert [lr for _, _, lr in acc_step_lrs] == pytest.approx([lr for _, _, lr in ref_step_lrs])
    assert len(clip_norms) == 4
    assert acc_hist[0].train_loss == pytest.approx(ref_hist[0].train_loss, rel=1e-5, abs=1e-5)
    assert acc_hist[1].train_loss == pytest.approx(ref_hist[1].train_loss, rel=1e-5, abs=1e-5)

    for p_ref, p_acc in zip(ref_model.parameters(), acc_model.parameters(), strict=True):
        assert torch.allclose(p_ref.data, p_acc.data, atol=1e-5, rtol=1e-5)


@pytest.mark.integration
def test_task_protocol_interrupted_and_resumed_continuity(
    tmp_path: Path, device: torch.device
) -> None:
    set_seed(321)
    dataset = [
        {
            "inputs": {"image": torch.randn(2, 6, 6), "tag": f"sample_{idx}"},
            "targets": {"label": idx % 3},
        }
        for idx in range(10)
    ]
    val_loader = DeterministicBatchLoader(dataset[:6], batch_size=3, shuffle=False)

    def _build_stack() -> tuple[_DeterministicProbeModel, AdamW, WarmupLRScheduler]:
        model = _DeterministicProbeModel(num_classes=3).to(device)
        decay: list[UVMParameter] = []
        no_decay: list[UVMParameter] = []
        for name, param in model.named_parameters():
            if name.endswith(".bias") or "norm" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        opt = AdamW(
            [
                {"params": decay, "lr": 0.01, "weight_decay": 0.05},
                {"params": no_decay, "lr": 0.01, "weight_decay": 0.0},
            ]
        )
        sched = WarmupLRScheduler(
            opt, warmup_steps=3, after_scheduler="cosine", total_steps=12, start_factor=0.2
        )
        return model, opt, sched

    task = _DictMultiMetricTask(CrossEntropyLoss())
    assert isinstance(task, TrainableTaskProtocol)
    arch_cfg = {"model": "DeterministicProbe", "num_classes": 3}

    # 1. Uninterrupted 4-epoch baseline run
    set_seed(42)
    loader_full = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=55)
    m_full, opt_full, sched_full = _build_stack()
    logs_full: list[str] = []
    lr_full = LearningRateMonitor(record_batches=True)
    es_full = EarlyStopping(monitor="val.mIoU", patience=10, mode="max")
    hist_full = Trainer(
        m_full,
        optimizer=opt_full,
        device=device,
        task=task,
        gradient_accumulation_steps=2,
        scheduler=sched_full,
        scheduler_step_on="batch",
        grad_clip_max_norm=2.0,
        callbacks=[es_full, lr_full, ProgressLogger(log_fn=logs_full.append)],
    ).fit(loader_full, epochs=4, val_loader=val_loader)

    assert all(row.train_accuracy is None for row in hist_full)
    assert all(row.val_accuracy is None for row in hist_full)
    assert all("train_acc=" not in msg and "val.mIoU=" in msg for msg in logs_full)

    # 2. Split run: 2 epochs -> save v3 checkpoint -> restore into fresh objects -> epochs 3..4
    set_seed(42)
    loader_p1 = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=55)
    m_a, opt_a, sched_a = _build_stack()
    lr_a = LearningRateMonitor(record_batches=True)
    es_a = EarlyStopping(monitor="val.mIoU", patience=10, mode="max")
    ckpt_cb_a = ModelCheckpoint(
        tmp_path / "latest_step.pt",
        model_id="custom_task_resume",
        task="custom_multimetric",
        architecture_name="DeterministicProbe",
        architecture_config=arch_cfg,
        monitor="val.mIoU",
        mode="max",
        save_best_only=False,
        save_rng_state=True,
    )
    hist_p1 = Trainer(
        m_a,
        optimizer=opt_a,
        device=device,
        task=task,
        gradient_accumulation_steps=2,
        scheduler=sched_a,
        scheduler_step_on="batch",
        grad_clip_max_norm=2.0,
        callbacks=[es_a, lr_a, ckpt_cb_a],
    ).fit(loader_p1, epochs=2, val_loader=val_loader)

    assert len(hist_p1) == 2

    loader_p2 = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=55)
    m_b, opt_b, sched_b = _build_stack()
    lr_b = LearningRateMonitor(record_batches=True)
    es_b = EarlyStopping(monitor="val.mIoU", patience=10, mode="max")
    ckpt_cb_b = ModelCheckpoint(
        tmp_path / "latest_step.pt",
        model_id="custom_task_resume",
        task="custom_multimetric",
        architecture_name="DeterministicProbe",
        architecture_config=arch_cfg,
        monitor="val.mIoU",
        mode="max",
        save_best_only=False,
        save_rng_state=True,
    )
    payload = load_checkpoint(
        tmp_path / "latest_step.pt",
        m_b,
        optimizer=opt_b,
        scheduler=sched_b,
        callbacks=[es_b, lr_b, ckpt_cb_b],
        expected_architecture_config=arch_cfg,
        expected_task="custom_multimetric",
        device=device,
        restore_rng=True,
    )
    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert payload["global_step"] == 4
    restored_hist: TrainingHistory = payload["restored_history"]

    hist_resumed = Trainer(
        m_b,
        optimizer=opt_b,
        device=device,
        task=task,
        gradient_accumulation_steps=2,
        scheduler=sched_b,
        scheduler_step_on="batch",
        grad_clip_max_norm=2.0,
        callbacks=[es_b, lr_b, ckpt_cb_b],
    ).fit(
        loader_p2,
        epochs=2,
        val_loader=val_loader,
        history=restored_hist,
        start_epoch=3,
        start_global_step=payload["global_step"],
    )

    assert len(hist_resumed) == 4
    assert opt_b.get_lrs() == pytest.approx(opt_full.get_lrs())
    assert es_b.best_score == pytest.approx(es_full.best_score)
    assert [r["global_step"] for r in lr_b.records] == [
        r["global_step"] for r in lr_full.records
    ]
    for r_full, r_res in zip(hist_full, hist_resumed, strict=True):
        assert r_res.train_loss == pytest.approx(r_full.train_loss, abs=1e-6)
        assert r_res.val_loss == pytest.approx(r_full.val_loss, abs=1e-6)
        assert r_res.learning_rate == pytest.approx(r_full.learning_rate, abs=1e-9)

    for p1, p2 in zip(m_full.parameters(), m_b.parameters(), strict=True):
        assert torch.allclose(p1.data, p2.data, atol=1e-6, rtol=1e-6)

    # Simulated v2 checkpoint without global_step / callbacks / param_groups still loads cleanly
    v2_path = tmp_path / "legacy_v2.pt"
    saved_v2_ref = save_checkpoint(
        v2_path,
        m_full,
        model_id="v2_compat",
        task="classification",
        architecture_name="DeterministicProbe",
        architecture_config=arch_cfg,
        optimizer=SGD(m_full.parameters(), lr=0.05),
        epoch=1,
    )
    raw_v2 = torch.load(saved_v2_ref, map_location="cpu", weights_only=True)
    raw_v2["format_version"] = 2
    raw_v2.pop("global_step", None)
    raw_v2.pop("callbacks_state_dict", None)
    raw_v2["optimizer_state_dict"].pop("param_groups", None)
    torch.save(raw_v2, v2_path)

    m_legacy = _DeterministicProbeModel(num_classes=3)
    opt_legacy = SGD(m_legacy.parameters(), lr=0.9)
    loaded_v2 = load_checkpoint(v2_path, m_legacy, optimizer=opt_legacy)
    assert loaded_v2["format_version"] == 2
    assert loaded_v2["global_step"] == 0
    assert opt_legacy.get_lr() == pytest.approx(0.05)


class _LinearReductionProbe(UVMModule):
    """Exact bias-free linear probe: sample loss ell_i = sum_c (w_c * x_{i,c})."""

    def __init__(self, init_weight: torch.Tensor) -> None:
        super().__init__()
        self.proj = Linear(int(init_weight.shape[1]), 1, bias=False)
        with torch.no_grad():
            self.proj.weight.data.copy_(init_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj(x)
        return out


class _ReductionProbeTask:
    """Task emitting configurable loss_reduction modes on per-sample loss w . x."""

    task_name = "reduction_probe"

    def __init__(self, reduction: str, *, scale: float = 1.0) -> None:
        self.reduction = reduction
        self.scale = scale

    def move_batch_to_device(self, batch: torch.Tensor, device: torch.device) -> torch.Tensor:
        return batch.to(device)

    def train_step(self, model: UVMModule, batch: torch.Tensor) -> TaskStepResult:
        per_sample = model(batch).squeeze(-1)  # shape (n,)
        n = int(batch.shape[0])
        if self.reduction == "sum":
            loss = per_sample.sum() * self.scale
        else:
            loss = per_sample.mean() * self.scale
        aux_val = float((batch[:, 0] ** 2).mean().item())
        return TaskStepResult(
            loss=loss,
            batch_size=n,
            primary_metric=aux_val,
            metrics={"feat0_sq": aux_val},
            loss_reduction=self.reduction,
        )

    def evaluate(
        self, model: UVMModule, dataloader: Any, device: torch.device
    ) -> TaskEvalResult:
        return TaskEvalResult(loss=0.0, primary_metric_name="score", primary_metric_value=0.0)


@pytest.mark.integration
def test_all_four_loss_reduction_modes_analytical_and_metrics() -> None:
    # 5 samples partitioned as full window (size 4), equal (2,2), unequal (3,1), + tail (1)
    # Using x rows with constant values [1, 1], [2, 2], [3, 3], [5, 5], [7, 7]:
    # per-sample ell_i(x_i) = w . x_i => grad_w(ell_i) = x_i.
    x_all = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
        dtype=torch.float32,
    )
    w_init = torch.tensor([[1.0, 2.0]], dtype=torch.float32)

    def _run(
        batches: list[torch.Tensor],
        *,
        reduction: str,
        accum: int,
        scale: float = 1.0,
        clip_max_norm: float | None = None,
    ) -> tuple[torch.Tensor, list[BatchMetrics], TrainingHistory]:
        m = _LinearReductionProbe(w_init)
        opt = SGD(m.parameters(), lr=0.1)
        bm_list: list[BatchMetrics] = []

        class _BmCap(Callback):
            def on_batch_end(
                self, batch_idx: int, batch_metrics: BatchMetrics, context: CallbackContext
            ) -> None:
                bm_list.append(batch_metrics)

        hist = Trainer(
            m,
            optimizer=opt,
            task=_ReductionProbeTask(reduction, scale=scale),
            gradient_accumulation_steps=accum,
            grad_clip_max_norm=clip_max_norm,
            callbacks=[_BmCap()],
            device="cpu",
        ).fit(batches, epochs=1)
        return m.proj.weight.data.clone(), bm_list, hist

    full_batches_5 = [x_all[:4], x_all[4:5]]  # accum=1 windows: N=4, N=1
    equal_micro_5 = [x_all[0:2], x_all[2:4], x_all[4:5]]  # accum=2 -> windows [2,2], [1]
    unequal_micro_5 = [x_all[0:3], x_all[3:4], x_all[4:5]]  # accum=2 -> windows [3,1], [1]

    # 1. "mean" and "sum" must produce IDENTICAL weights, BatchMetrics.loss, and EpochMetrics
    # across full batch (accum=1), equal micro-batches (accum=2), unequal (accum=2),
    # and incomplete final window!
    w_mean_full, bm_mean_full, h_mean_full = _run(
        [x_all[:4]], reduction="mean", accum=1
    )
    w_sum_full, bm_sum_full, h_sum_full = _run(
        [x_all[:4]], reduction="sum", accum=1
    )
    assert torch.allclose(w_mean_full, w_sum_full, atol=1e-6)
    assert bm_mean_full[0].loss == pytest.approx(bm_sum_full[0].loss, abs=1e-6)
    assert h_mean_full[0].train_loss == pytest.approx(h_sum_full[0].train_loss, abs=1e-6)

    ref_w5, ref_bm5, ref_h5 = _run(full_batches_5, reduction="mean", accum=1)
    for red in ("mean", "sum"):
        for name_batches in (full_batches_5, equal_micro_5, unequal_micro_5):
            eff_accum = 1 if name_batches is full_batches_5 else 2
            w_out, bm_out, h_out = _run(name_batches, reduction=red, accum=eff_accum)
            assert torch.allclose(w_out, ref_w5, atol=1e-5)
            assert len(bm_out) == 2
            assert bm_out[0].loss == pytest.approx(ref_bm5[0].loss, abs=1e-5)
            assert bm_out[1].loss == pytest.approx(ref_bm5[1].loss, abs=1e-5)
            assert h_out[0].train_loss == pytest.approx(ref_h5[0].train_loss, abs=1e-5)
            assert h_out[0].train_metrics["feat0_sq"] == pytest.approx(
                ref_h5[0].train_metrics["feat0_sq"], abs=1e-5
            )

    # Verify gradient clipping occurs ONCE after accumulation for both "mean" and "sum"
    w_clip_mean, _, _ = _run(unequal_micro_5, reduction="mean", accum=2, clip_max_norm=0.5)
    w_clip_sum, _, _ = _run(unequal_micro_5, reduction="sum", accum=2, clip_max_norm=0.5)
    w_clip_ref, _, _ = _run(full_batches_5, reduction="mean", accum=1, clip_max_norm=0.5)
    assert torch.allclose(w_clip_mean, w_clip_ref, atol=1e-5)
    assert torch.allclose(w_clip_sum, w_clip_ref, atol=1e-5)

    # 2. "step_mean": equal weight per micro-batch step (independent of batch_size)
    # On unequal_4 = [x[0:3], x[3:4]]: step 1 mean grad = 2.0, step 2 mean grad = 5.0
    # -> avg grad = 3.5 -> w = [1 - 0.1*3.5, 2 - 0.1*3.5] = [0.65, 1.65]
    unequal_4 = [x_all[0:3], x_all[3:4]]
    w_sm_acc, bm_sm_acc, h_sm_acc = _run(unequal_4, reduction="step_mean", accum=2)
    assert torch.allclose(w_sm_acc, torch.tensor([[0.65, 1.65]]), atol=1e-6)
    expected_sm_loss = 0.5 * (6.0 + 15.0)  # step 1 mean = 3*2=6, step 2 mean = 3*5=15
    assert bm_sm_acc[0].loss == pytest.approx(expected_sm_loss, abs=1e-5)
    assert h_sm_acc[0].train_loss == pytest.approx(expected_sm_loss, abs=1e-5)
    # Check step_mean epoch train_loss with accum=1: step 1 loss=6.0 updates w to [0.8, 1.8],
    # then step 2 loss=2.6*5=13.0 -> equal-weight step average is 0.5*(6.0 + 13.0) = 9.5
    _, bm_sm_single, h_sm_single = _run(unequal_4, reduction="step_mean", accum=1)
    assert [bm.loss for bm in bm_sm_single] == pytest.approx([6.0, 13.0], abs=1e-5)
    assert h_sm_single[0].train_loss == pytest.approx(9.5, abs=1e-5)

    # 3. "none": unscaled sum across micro-batches in window
    # Pre-scaled with scale=0.5 over accum=2 equals step_mean over accum=2
    w_none_pre, bm_none_pre, h_none_pre = _run(
        unequal_4, reduction="none", accum=2, scale=0.5
    )
    assert torch.allclose(w_none_pre, w_sm_acc, atol=1e-6)
    assert bm_none_pre[0].loss == pytest.approx(expected_sm_loss, abs=1e-5)
    assert h_none_pre[0].train_loss == pytest.approx(expected_sm_loss, abs=1e-5)

    # Incomplete trailing window with accum=2 (2 windows: [2, 2] and [1]):
    w_none_tail, bm_none_tail, h_none_tail = _run(
        equal_micro_5, reduction="none", accum=2, scale=1.0
    )
    # Window 1 grad sum = (1.5 + 4.0) = 5.5 -> w becomes [0.45, 1.45] (sum 1.9).
    # Window 2 grad = 7.0 -> total delta grad = 12.5; window 2 loss = 1.9 * 7.0 = 13.3
    assert torch.allclose(w_none_tail, torch.tensor([[1.0 - 1.25, 2.0 - 1.25]]), atol=1e-5)
    w1_loss = float((1.0 + 2.0) * 1.5 + (1.0 + 2.0) * 4.0)  # 4.5 + 12.0 = 16.5
    w2_loss = float((0.45 + 1.45) * 7.0)  # 13.3
    assert bm_none_tail[0].loss == pytest.approx(w1_loss, abs=1e-5)
    assert bm_none_tail[1].loss == pytest.approx(w2_loss, abs=1e-5)
    assert h_none_tail[0].train_loss == pytest.approx(0.5 * (w1_loss + w2_loss), abs=1e-5)

    # Mixing loss_reduction modes mid-epoch must raise UVMConfigError
    class _MixedReductionTask(_ReductionProbeTask):
        def __init__(self) -> None:
            super().__init__("mean")
            self._calls = 0

        def train_step(self, model: UVMModule, batch: torch.Tensor) -> TaskStepResult:
            self._calls += 1
            mode = "mean" if self._calls == 1 else "sum"
            return TaskStepResult(
                loss=model(batch).mean(),
                batch_size=int(batch.shape[0]),
                loss_reduction=mode,
            )

    m_mix = _LinearReductionProbe(w_init)
    with pytest.raises(UVMConfigError, match="loss_reduction"):
        Trainer(m_mix, optimizer=SGD(m_mix.parameters(), lr=0.1), task=_MixedReductionTask()).fit(
            [x_all[:2], x_all[2:4]], epochs=1
        )


@pytest.mark.integration
def test_trainer_callback_ckpt_ordering_and_scheduler_resume_telemetry(tmp_path: Path) -> None:
    set_seed(77)
    dataset = [
        (torch.randn(2, 6, 6), idx % 3)
        for idx in range(8)
    ]
    arch_cfg = {"model": "DeterministicProbe", "num_classes": 3}

    # Test both scheduler_step_on modes ("epoch" and "batch") across warmup boundaries + resume,
    # placing ModelCheckpoint FIRST in callbacks to verify post-epoch callback snapshots.
    for step_mode in ("epoch", "batch"):
        total_steps = 4 if step_mode == "epoch" else 8
        warmup_steps = 2 if step_mode == "epoch" else 3

        def _build(
            w_steps: int = warmup_steps, t_steps: int = total_steps
        ) -> tuple[_DeterministicProbeModel, AdamW, WarmupLRScheduler]:
            m = _DeterministicProbeModel(num_classes=3)
            opt = AdamW(m.parameters(), lr=0.02, weight_decay=0.01)
            sched = WarmupLRScheduler(
                opt,
                warmup_steps=w_steps,
                after_scheduler="cosine",
                total_steps=t_steps,
                start_factor=0.25,
            )
            return m, opt, sched

        # Uninterrupted 4-epoch baseline
        set_seed(11)
        loader_full = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=9)
        m_full, opt_full, sched_full = _build()
        lr_full = LearningRateMonitor(record_batches=True)
        hist_full = Trainer(
            m_full,
            CrossEntropyLoss(),
            opt_full,
            scheduler=sched_full,
            scheduler_step_on=step_mode,
            callbacks=[lr_full],
            device="cpu",
        ).fit(loader_full, epochs=4)

        # Interrupted 2+2 epochs with ModelCheckpoint before LearningRateMonitor & EarlyStopping
        set_seed(11)
        loader_p1 = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=9)
        m_a, opt_a, sched_a = _build()
        ckpt_path = tmp_path / f"{step_mode}_order.pt"
        ckpt_a = ModelCheckpoint(
            ckpt_path,
            model_id=f"sched_{step_mode}",
            task="classification",
            architecture_name="DeterministicProbe",
            architecture_config=arch_cfg,
            monitor="train_loss",
            mode="min",
            save_best_only=False,
            save_rng_state=True,
        )
        lr_a = LearningRateMonitor(record_batches=True)
        es_a = EarlyStopping(monitor="train_loss", patience=5, mode="min")
        Trainer(
            m_a,
            CrossEntropyLoss(),
            opt_a,
            scheduler=sched_a,
            scheduler_step_on=step_mode,
            callbacks=[ckpt_a, lr_a, es_a],
            device="cpu",
        ).fit(loader_p1, epochs=2)

        # Resume into fresh objects
        loader_p2 = DeterministicBatchLoader(dataset, batch_size=4, shuffle=True, seed=9)
        m_b, opt_b, sched_b = _build()
        ckpt_b = ModelCheckpoint(
            ckpt_path,
            model_id=f"sched_{step_mode}",
            task="classification",
            architecture_name="DeterministicProbe",
            architecture_config=arch_cfg,
            monitor="train_loss",
            mode="min",
            save_best_only=False,
            save_rng_state=True,
        )
        lr_b = LearningRateMonitor(record_batches=True)
        es_b = EarlyStopping(monitor="train_loss", patience=5, mode="min")
        payload = load_checkpoint(
            ckpt_path,
            m_b,
            optimizer=opt_b,
            scheduler=sched_b,
            callbacks=[ckpt_b, lr_b, es_b],
            restore_rng=True,
        )
        # Checkpoint captured BOTH epochs cleanly for callbacks placed after ModelCheckpoint
        epoch_records_restored = [r for r in lr_b.records if r["boundary"] == "epoch"]
        assert len(epoch_records_restored) == 2
        assert es_b.best_score is not None

        hist_resumed = Trainer(
            m_b,
            CrossEntropyLoss(),
            opt_b,
            scheduler=sched_b,
            scheduler_step_on=step_mode,
            callbacks=[ckpt_b, lr_b, es_b],
            device="cpu",
        ).fit(
            loader_p2,
            epochs=2,
            history=payload["restored_history"],
            start_epoch=3,
            start_global_step=payload["global_step"],
        )

        # Both EpochMetrics.learning_rate and final optimizer LR match baseline identically
        assert [row.learning_rate for row in hist_resumed] == pytest.approx(
            [row.learning_rate for row in hist_full], abs=1e-12
        )
        assert [r["lr"] for r in lr_b.records] == pytest.approx(
            [r["lr"] for r in lr_full.records], abs=1e-12
        )
        assert opt_b.get_lr() == pytest.approx(opt_full.get_lr(), abs=1e-12)
        for p1, p2 in zip(m_full.parameters(), m_b.parameters(), strict=True):
            assert torch.allclose(p1.data, p2.data, atol=1e-6, rtol=1e-6)
