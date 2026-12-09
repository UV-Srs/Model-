"""Runtime ModelInstance, ModelBuilderRegistry, and ModelInstanceFactory (IMI-3).

Purpose:
    Integrate validated IMI-2 workspaces, snapshots, evaluation records, and lock
    leases with IMI-1 specifications, scoped RNGs, UVM models/optimizers/schedulers,
    and tasks behind an explicit resource-owning lifecycle API.

Public Interfaces:
    - ``UVMInstanceCreationError``
    - ``ModelBuilderRegistry``
    - ``ModelInstance``
    - ``ModelInstanceFactory``

Dependencies:
    ``uvm.architectures.*``, ``uvm.core.*``, ``uvm.evaluation.*``,
    ``uvm.layers.losses``, ``uvm.training.*``, and ``uvm.instances.*``.

Error Conditions:
    Raises typed ``UVMError`` subclasses on incompatible ``OutputSchema`` / ``ModelSpec`` /
    architecture configurations, aliasing across instances, use-after-close, lock
    contention, or unrecoverable device transfer failures without leaking locks or
    silently repairing corrupt workspace state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch

from uvm.architectures import UVMBackboneConfig, UVMMnistCNN, build_backbone
from uvm.core.contracts import (
    ModelSpecAwareTaskProtocol,
    TaskEvalResult,
    TrainableTaskProtocol,
)
from uvm.core.device import devices_match, empty_cuda_cache, normalize_device, resolve_device
from uvm.core.exceptions import (
    UVMCheckpointError,
    UVMConfigError,
    UVMDeviceError,
)
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.sampling import DeterministicBatchLoader, DeterministicEpochSampler
from uvm.core.schema import unfreeze_to_json, validate_non_negative_int, validate_positive_int
from uvm.core.specs import (
    BindingHashes,
    DatasetReference,
    ModelSpec,
    TrainingSpec,
)
from uvm.evaluation import LegacyClassificationTask
from uvm.instances.evaluations import record_evaluation as persist_evaluation_record
from uvm.instances.locks import WriterAdmissionLease, acquire_writer_admission
from uvm.instances.manifests import (
    EvaluationRecord,
    EvaluationRetentionPolicy,
    PublicationOutcome,
    RetentionPolicy,
)
from uvm.instances.registry import WorkspaceRegistry
from uvm.instances.scope import InstanceLifecycle, InstanceScope, ScopeCoordinator
from uvm.instances.snapshots import (
    load_generation_snapshot,
    publish_generation_snapshot,
    read_committed_snapshot,
)
from uvm.instances.workspace import Workspace
from uvm.layers.losses import CrossEntropyLoss
from uvm.training import (
    SGD,
    Adam,
    AdamW,
    Callback,
    CallbackContext,
    CosineAnnealingLR,
    ExponentialLR,
    LRScheduler,
    Optimizer,
    StepLR,
    Trainer,
    TrainingHistory,
    compute_config_hash,
)

ModelBuilderFn = Callable[[ModelSpec, torch.device | None], UVMModule]


class UVMInstanceCreationError(UVMCheckpointError):
    """Raised when ``ModelInstanceFactory.create()`` fails after workspace publication.

    The published workspace on disk is preserved intact without destructive rollback so
    the caller can inspect, reopen, or recover it cleanly via existing factory/workspace APIs.
    """

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        workspace_path: Path,
        workspace_published: bool = True,
        cleanup_errors: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.model_id = model_id
        self.workspace_path = workspace_path
        self.workspace_published = workspace_published
        self.cleanup_errors = cleanup_errors


def _build_mnist_cnn(spec: ModelSpec, device: torch.device | None) -> UVMModule:
    cfg = dict(unfreeze_to_json(spec.architecture_config, "ModelSpec.architecture_config"))
    allowed = {"in_channels", "num_classes", "base_channels", "hidden_dim"}
    unknown = set(cfg.keys()) - allowed
    if unknown:
        raise UVMConfigError(
            f"Unknown UVMMnistCNN architecture_config keys: {sorted(unknown)!r}."
        )
    if spec.output_schema.vocabulary is not None and "num_classes" in cfg:
        expected_nc = spec.output_schema.vocabulary.num_classes
        if cfg["num_classes"] != expected_nc:
            raise UVMConfigError(
                f"UVMMnistCNN num_classes={cfg['num_classes']} mismatches "
                f"vocabulary num_classes={expected_nc}."
            )
    model = UVMMnistCNN(**cfg)
    if device is not None:
        model.to(device)
    return model


def _build_uvm_backbone(spec: ModelSpec, device: torch.device | None) -> UVMModule:
    cfg_raw = dict(unfreeze_to_json(spec.architecture_config, "ModelSpec.architecture_config"))
    cfg = UVMBackboneConfig.from_dict(cfg_raw)
    return build_backbone(config=cfg, device=device)


class ModelBuilderRegistry:
    """Explicit registry mapping architecture names to deterministic ``UVMModule`` builders.

    Only constructs models explicitly from registered UVM architecture builders and
    validated ``ModelSpec`` configurations; never imports arbitrary Python paths or
    loads pretrained weights.
    """

    def __init__(self, *, register_builtins: bool = True) -> None:
        self._builders: dict[str, ModelBuilderFn] = {}
        if register_builtins:
            self.register("uvm_mnist_cnn", _build_mnist_cnn)
            self.register("uvm_backbone", _build_uvm_backbone)

    def register(
        self,
        architecture_name: str,
        builder: ModelBuilderFn,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register an explicit model builder callable under ``architecture_name``."""
        if not isinstance(architecture_name, str) or not architecture_name.strip():
            raise UVMConfigError("architecture_name must be a non-empty string.")
        if not callable(builder):
            raise UVMConfigError("builder must be callable(spec, device) -> UVMModule.")
        key = architecture_name.strip()
        if key in self._builders and not overwrite:
            raise UVMConfigError(
                f"Architecture builder {key!r} is already registered (pass overwrite=True)."
            )
        self._builders[key] = builder

    def unregister(self, architecture_name: str) -> None:
        self._builders.pop(architecture_name.strip(), None)

    def has(self, architecture_name: str) -> bool:
        return architecture_name.strip() in self._builders

    def registered_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders.keys()))

    def build_model(
        self,
        spec: ModelSpec,
        *,
        device: torch.device | None = None,
    ) -> UVMModule:
        """Construct a fresh ``UVMModule`` matching ``spec.architecture_name``."""
        if not isinstance(spec, ModelSpec):
            raise UVMConfigError(f"spec must be ModelSpec, got {type(spec).__name__}.")
        key = spec.architecture_name.strip()
        builder = self._builders.get(key)
        if builder is None:
            raise UVMConfigError(
                f"No registered architecture builder for {spec.architecture_name!r}; "
                "pass an explicit UVMModule or register a builder."
            )
        model = builder(spec, device)
        if not isinstance(model, UVMModule):
            raise UVMConfigError(
                f"Builder for {key!r} returned {type(model).__name__}, expected UVMModule."
            )
        if device is not None:
            model.to(device)
        return model


def _build_optimizer_from_spec(
    model: UVMModule,
    training_spec: TrainingSpec | None,
    *,
    default_lr: float = 1e-3,
) -> Optimizer:
    if training_spec is None:
        return Adam(model.parameters(), lr=default_lr)
    name = training_spec.optimizer_name.strip().lower()
    lr = training_spec.learning_rate
    wd = training_spec.weight_decay
    extra = training_spec.extra_config
    if name == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        raw_mom = extra.get("momentum", 0.0)
        if isinstance(raw_mom, bool) or not isinstance(raw_mom, (int, float)):
            raise UVMConfigError(f"SGD momentum in extra_config must be numeric, got {raw_mom!r}.")
        return SGD(model.parameters(), lr=lr, momentum=float(raw_mom), weight_decay=wd)
    raise UVMConfigError(
        f"Unsupported optimizer_name in TrainingSpec: {training_spec.optimizer_name!r}."
    )


def _build_scheduler_from_spec(
    optimizer: Optimizer,
    training_spec: TrainingSpec | None,
) -> LRScheduler | None:
    if training_spec is None or training_spec.scheduler_name is None:
        return None
    name = training_spec.scheduler_name.strip().lower()
    extra = training_spec.extra_config
    if name in ("step_lr", "steplr"):
        step_size = int(extra.get("step_size", max(1, training_spec.epochs // 2)))
        gamma = float(extra.get("gamma", 0.1))
        return StepLR(optimizer, step_size=step_size, gamma=gamma)
    if name in ("cosine_annealing_lr", "cosineannealinglr", "cosine"):
        t_max = int(extra.get("T_max", training_spec.epochs))
        eta_min = float(extra.get("eta_min", 0.0))
        return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
    if name in ("exponential_lr", "exponentiallr"):
        gamma = float(extra.get("gamma", 0.95))
        return ExponentialLR(optimizer, gamma=gamma)
    raise UVMConfigError(
        f"Unsupported scheduler_name in TrainingSpec: {training_spec.scheduler_name!r}."
    )


def _validate_model_matches_spec(model: UVMModule, spec: ModelSpec) -> None:
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    arch_fn = getattr(model, "architecture_config", None)
    if callable(arch_fn):
        raw_model_cfg = arch_fn()
        if not isinstance(raw_model_cfg, Mapping):
            raise UVMConfigError(
                f"{type(model).__name__}.architecture_config() must return a Mapping."
            )
        spec_cfg = dict(
            unfreeze_to_json(spec.architecture_config, "ModelSpec.architecture_config")
        )
        # Allow defaulted subset checks only when hash matches verbatim.
        expected_hash = compute_config_hash(spec_cfg)
        actual_hash = compute_config_hash(dict(raw_model_cfg))
        if actual_hash != expected_hash:
            raise UVMConfigError(
                f"Provided model architecture_config hash {actual_hash!r} does not match "
                f"ModelSpec.architecture_config hash {expected_hash!r}."
            )


_INPUT_CONTRACT_PREPROCESSING_NAMES: frozenset[str] = frozenset({"uvm_vision_input"})
_INPUT_CONTRACT_SCHEMA_METADATA_KEYS: tuple[str, ...] = ("vision_input_spec",)


def _declares_explicit_input_contract(spec: ModelSpec) -> bool:
    """Return True when ``spec`` declares modality input/preprocessing requirements.

    Generic capability/metadata detection keeping ``uvm.instances`` decoupled from
    ``uvm.vision``: if a ``ModelSpec`` declares a known input-contract preprocessing
    name (e.g. ``"uvm_vision_input"``) or schema metadata input spec
    (e.g. ``"vision_input_spec"``), legacy unvalidated task fallback is disallowed and
    supplied tasks must implement ``ModelSpecAwareTaskProtocol``.
    """
    has_preproc_contract = (
        spec.preprocessing_spec is not None
        and spec.preprocessing_spec.name in _INPUT_CONTRACT_PREPROCESSING_NAMES
    )
    has_schema_contract = any(
        key in spec.output_schema.metadata for key in _INPUT_CONTRACT_SCHEMA_METADATA_KEYS
    )
    return has_preproc_contract or has_schema_contract


def _resolve_and_validate_task(
    spec: ModelSpec,
    task: TrainableTaskProtocol | None,
    *,
    rng_context: ScopedRNGContext,
    allow_missing_task: bool,
) -> TrainableTaskProtocol | None:
    requires_spec_aware = _declares_explicit_input_contract(spec)
    schema = spec.output_schema
    if task is not None:
        if not isinstance(task, TrainableTaskProtocol):
            raise UVMConfigError(
                f"task must satisfy TrainableTaskProtocol, got {type(task).__name__}."
            )
        task_name = getattr(task, "task_name", None)
        if not isinstance(task_name, str) or task_name.strip() != schema.task_type:
            raise UVMConfigError(
                f"Task task_name={task_name!r} is incompatible with OutputSchema "
                f"task_type={schema.task_type!r}."
            )
        validate_fn = getattr(task, "validate_output_schema", None)
        if callable(validate_fn):
            validate_fn(schema)
        else:
            bound_schema = getattr(task, "output_schema", None)
            if bound_schema is not None and (
                not hasattr(bound_schema, "schema_hash")
                or bound_schema.schema_hash != schema.schema_hash
            ):
                raise UVMConfigError(
                    "Task bound output_schema mismatches workspace ModelSpec.output_schema."
                )
        if isinstance(task, ModelSpecAwareTaskProtocol):
            task.validate_model_spec(spec)
        elif requires_spec_aware:
            raise UVMConfigError(
                "ModelSpec declares explicit input/preprocessing requirements and requires "
                "a task implementing ModelSpecAwareTaskProtocol.validate_model_spec(), "
                f"got {type(task).__name__}."
            )
        bind_rng = getattr(task, "bind_rng_context", None)
        if callable(bind_rng):
            bind_rng(rng_context)
        return task

    if requires_spec_aware:
        raise UVMConfigError(
            "Explicit ModelSpecAwareTaskProtocol task is required when ModelSpec declares "
            "explicit input/preprocessing requirements; legacy classification fallback is "
            "disabled."
        )

    if schema.task_type == "classification":
        return LegacyClassificationTask(
            CrossEntropyLoss(),
            output_schema=schema,
            rng_context=rng_context,
        )

    if allow_missing_task:
        return None
    raise UVMConfigError(
        f"Task instance is required for non-classification task_type={schema.task_type!r}; "
        "no implicit evaluation/training adapter is permitted."
    )


class _ProgressTrackerCallback(Callback):
    """Internal callback capturing exact Trainer step & epoch progress without monkeypatching."""

    def __init__(self, initial_epoch: int, initial_global_step: int) -> None:
        self.final_epoch = initial_epoch
        self.final_global_step = initial_global_step

    def on_epoch_end(
        self, epoch: int, metrics: Any, context: CallbackContext
    ) -> None:
        self.final_epoch = epoch
        self.final_global_step = context.global_step

    def on_train_end(self, context: CallbackContext) -> None:
        self.final_global_step = context.global_step


class ModelInstance:
    """Isolated runtime model instance backed by an independent UVM ``Workspace``."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        scope: InstanceScope,
        model: UVMModule,
        rng: ScopedRNGContext,
        device: torch.device,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        task: TrainableTaskProtocol | None = None,
        history: TrainingHistory | None = None,
        current_epoch: int = 0,
        global_step: int = 0,
        last_generation_id: int | None = None,
    ) -> None:
        self._workspace = workspace
        self._scope = scope
        self._model = model
        self._rng = rng
        self._device = normalize_device(device)
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._task = task
        self._history = TrainingHistory() if history is None else history
        self._current_epoch = validate_non_negative_int(current_epoch, "current_epoch")
        self._global_step = validate_non_negative_int(global_step, "global_step")
        self._last_generation_id = (
            validate_positive_int(last_generation_id, "last_generation_id")
            if last_generation_id is not None
            else None
        )

    @property
    def model_id(self) -> str:
        return self._workspace.model_id

    @property
    def workspace(self) -> Workspace:
        return self._workspace

    @property
    def spec(self) -> ModelSpec:
        return self._workspace.model_spec

    @property
    def binding_hashes(self) -> BindingHashes:
        return self._workspace.binding_hashes

    @property
    def scope(self) -> InstanceScope:
        return self._scope

    @property
    def lifecycle(self) -> InstanceLifecycle:
        return self._scope.lifecycle

    @property
    def is_closed(self) -> bool:
        return self._scope.is_closed

    @property
    def read_only(self) -> bool:
        return self._scope.read_only

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def current_epoch(self) -> int:
        return self._current_epoch

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def last_generation_id(self) -> int | None:
        return self._last_generation_id

    @property
    def model(self) -> UVMModule:
        self._scope.require_usable()
        return self._model

    @property
    def optimizer(self) -> Optimizer | None:
        self._scope.require_usable()
        return self._optimizer

    @property
    def scheduler(self) -> LRScheduler | None:
        self._scope.require_usable()
        return self._scheduler

    @property
    def task(self) -> TrainableTaskProtocol | None:
        self._scope.require_usable()
        return self._task

    @property
    def rng(self) -> ScopedRNGContext:
        self._scope.require_usable()
        return self._rng

    @property
    def history(self) -> TrainingHistory:
        self._scope.require_usable()
        return self._history

    def forward(self, x: torch.Tensor) -> Any:
        """Execute forward pass on ``self.model`` cleanly inside ``scope`` lifecycle."""
        self._scope.require_usable()
        return self._model(x)

    def __call__(self, x: torch.Tensor) -> Any:
        return self.forward(x)

    def train(
        self,
        train_loader: Iterable[Any],
        epochs: int,
        *,
        val_loader: Iterable[Any] | None = None,
        gradient_accumulation_steps: int = 1,
        scheduler_step_on: str = "epoch",
        grad_clip_max_norm: float | None = None,
        grad_clip_norm_type: float = 2.0,
        grad_clip_value: float | None = None,
        callbacks: Sequence[Callback] | None = None,
        custom_metric_fn: Any | None = None,
        auto_checkpoint: bool = False,
        checkpoint_metrics: Mapping[str, Any] | None = None,
        compact_after_checkpoint: bool = False,
        strict_durability: bool = True,
    ) -> TrainingHistory:
        """Train this writable instance over ``epochs`` epochs using isolated ownership."""
        self._scope.require_writable()
        if self._optimizer is None:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} cannot train without an Optimizer."
            )
        if self._task is None:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} requires a compatible TrainableTaskProtocol."
            )

        self._scope.refresh_ownership(self._device)
        bind_rng = getattr(self._task, "bind_rng_context", None)
        if callable(bind_rng):
            bind_rng(self._rng)

        tracker = _ProgressTrackerCallback(self._current_epoch, self._global_step)
        cb_list: list[Callback] = [tracker]
        if callbacks is not None:
            cb_list.extend(callbacks)

        self._scope.set_lifecycle(InstanceLifecycle.TRAINING)
        try:
            trainer = Trainer(
                self._model,
                optimizer=self._optimizer,
                task=self._task,
                device=self._device,
                gradient_accumulation_steps=gradient_accumulation_steps,
                scheduler=self._scheduler,
                scheduler_step_on=scheduler_step_on,
                grad_clip_max_norm=grad_clip_max_norm,
                grad_clip_norm_type=grad_clip_norm_type,
                grad_clip_value=grad_clip_value,
                callbacks=cb_list,
            )
            trainer.fit(
                train_loader,
                epochs=epochs,
                val_loader=val_loader,
                history=self._history,
                start_epoch=self._current_epoch + 1,
                start_global_step=self._global_step,
                custom_metric_fn=custom_metric_fn,
            )
            self._current_epoch = tracker.final_epoch
            self._global_step = tracker.final_global_step
            self._scope.refresh_ownership(self._device)
            self._scope.set_lifecycle(InstanceLifecycle.PAUSED)
        except Exception:
            if not self._scope.is_closed and not self._scope.is_failed:
                self._scope.set_lifecycle(InstanceLifecycle.PAUSED)
            raise

        if auto_checkpoint:
            metrics_to_save: dict[str, Any] = (
                dict(checkpoint_metrics) if checkpoint_metrics is not None else {}
            )
            latest_rec = self._history.latest()
            if latest_rec is not None:
                if latest_rec.val_loss is not None:
                    metrics_to_save.setdefault("val_loss", latest_rec.val_loss)
                metrics_to_save.setdefault("train_loss", latest_rec.train_loss)
                if latest_rec.val_accuracy is not None:
                    metrics_to_save.setdefault("val_accuracy", latest_rec.val_accuracy)
            sampler_obj = (
                train_loader
                if isinstance(train_loader, (DeterministicBatchLoader, DeterministicEpochSampler))
                else None
            )
            self.checkpoint(
                metrics=metrics_to_save,
                sampler=sampler_obj,
                strict_durability=strict_durability,
                auto_compact=compact_after_checkpoint,
            )

        return self._history

    def checkpoint(
        self,
        *,
        epoch: int | None = None,
        global_step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        sampler: (
            DeterministicBatchLoader | DeterministicEpochSampler | Mapping[str, Any] | None
        ) = None,
        strict_durability: bool = True,
        auto_compact: bool = False,
    ) -> PublicationOutcome:
        """Atomically publish a new committed generation snapshot reusing ``writer_lease``."""
        writer_lease = self._scope.require_writable()
        self._scope.refresh_ownership(self._device)
        outcome = publish_generation_snapshot(
            self._workspace,
            self._model,
            optimizer=self._optimizer,
            scheduler=self._scheduler,
            epoch=self._current_epoch if epoch is None else epoch,
            global_step=self._global_step if global_step is None else global_step,
            metrics=metrics,
            history=self._history,
            scoped_rng_state=self._rng,
            sampler=sampler,
            strict_durability=strict_durability,
            writer_lease=writer_lease,
            auto_compact=auto_compact,
        )
        if outcome.committed:
            self._last_generation_id = outcome.generation_id
        return outcome

    def evaluate(
        self,
        dataloader: Iterable[Any],
        *,
        save_record: bool = False,
        dataset_ref: DatasetReference | None = None,
        strict_durability: bool = True,
        auto_compact: bool = False,
    ) -> TaskEvalResult:
        """Evaluate ``self.model`` cleanly using ``self.task``, optionally saving a record."""
        self._scope.require_usable()
        if self._task is None:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} cannot evaluate without a compatible "
                "TrainableTaskProtocol."
            )
        if save_record and self.read_only:
            raise UVMConfigError(
                f"Cannot call evaluate(..., save_record=True) on read-only ModelInstance "
                f"{self.model_id!r}; use ModelInstanceFactory.record_evaluation()."
            )
        if save_record:
            self._scope.require_writable()
            if self._last_generation_id is None:
                ptr = read_committed_snapshot(self._workspace)
                if ptr is None:
                    raise UVMCheckpointError(
                        f"Cannot save evaluation record for {self.model_id!r} before any "
                        "generation snapshot is committed."
                    )
                target_gid = ptr.committed_generation_id
            else:
                target_gid = self._last_generation_id

        bind_rng = getattr(self._task, "bind_rng_context", None)
        if callable(bind_rng):
            bind_rng(self._rng)

        eval_res = self._task.evaluate(self._model, dataloader, self._device)
        if not isinstance(eval_res, TaskEvalResult):
            raise UVMConfigError(
                f"task.evaluate() must return TaskEvalResult, got {type(eval_res).__name__}."
            )
        self._scope.set_lifecycle(InstanceLifecycle.EVALUATED)

        if save_record:
            metrics_payload: dict[str, float] = {
                "loss": eval_res.loss,
                eval_res.primary_metric_name: eval_res.primary_metric_value,
            }
            for k, v in eval_res.metrics.items():
                metrics_payload.setdefault(k, v)
            persist_evaluation_record(
                self._workspace,
                target_gid,
                metrics_payload,
                dataset_ref=dataset_ref,
                strict_durability=strict_durability,
                auto_compact=auto_compact,
            )

        return eval_res

    def to(self, device: str | torch.device | None) -> ModelInstance:
        """Move model, optimizer state, and RNG binding atomically or roll back safely."""
        self._scope.require_usable()
        target = resolve_device(device)
        source_dev = self._scope.refresh_ownership()
        if devices_match(source_dev, target):
            self._device = target
            return self

        try:
            self._model.to(target)
            if self._optimizer is not None:
                self._optimizer.to(target)
            self._scope.refresh_ownership(target)
            self._rng = ScopedRNGContext.from_state_dict(
                self._rng.state_dict(),
                device=target,
                require_exact_device_rng=False,
            )
            self._device = target
            bind_rng = getattr(self._task, "bind_rng_context", None)
            if callable(bind_rng):
                bind_rng(self._rng)
            return self
        except Exception as move_exc:
            if source_dev.type == "cuda" or target.type == "cuda":
                empty_cuda_cache()
            try:
                self._model.to(source_dev)
                if self._optimizer is not None:
                    self._optimizer.to(source_dev)
                self._scope.refresh_ownership(source_dev)
            except Exception as rollback_exc:
                self._scope.mark_failed(
                    f"Device move {source_dev} -> {target} and rollback failed: {rollback_exc}"
                )
                raise UVMDeviceError(
                    f"Unrecoverable device move failure on {self.model_id!r}; "
                    "instance marked FAILED."
                ) from rollback_exc
            if isinstance(move_exc, UVMDeviceError):
                raise
            raise UVMDeviceError(
                f"Failed to move {self.model_id!r} to {target} (rolled back to {source_dev}): "
                f"{move_exc}"
            ) from move_exc

    def close(self) -> None:
        """Release workspace leases and coordinator ownership idempotently."""
        self._scope.close()

    def __enter__(self) -> ModelInstance:
        self._scope.require_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class ModelInstanceFactory:
    """Factory creating, resuming, opening, and evaluating independent ``ModelInstance`` handles."""

    def __init__(
        self,
        workspace_root: str | Path = "trained_models",
        *,
        builder_registry: ModelBuilderRegistry | None = None,
        coordinator: ScopeCoordinator | None = None,
    ) -> None:
        self._workspace_root = Path(workspace_root)
        self._registry = WorkspaceRegistry(self._workspace_root)
        self._builders = (
            ModelBuilderRegistry() if builder_registry is None else builder_registry
        )
        self._coordinator = ScopeCoordinator() if coordinator is None else coordinator

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    @property
    def workspace_registry(self) -> WorkspaceRegistry:
        return self._registry

    @property
    def builder_registry(self) -> ModelBuilderRegistry:
        return self._builders

    @property
    def coordinator(self) -> ScopeCoordinator:
        return self._coordinator

    def _prepare_training_components(
        self,
        spec: ModelSpec,
        *,
        target_dev: torch.device,
        model: UVMModule | None,
        optimizer: Optimizer | None,
        scheduler: LRScheduler | None,
        task: TrainableTaskProtocol | None,
        seed: int | None,
        require_exact_device_rng: bool,
    ) -> tuple[
        ScopedRNGContext,
        TrainableTaskProtocol,
        UVMModule,
        Optimizer,
        LRScheduler | None,
    ]:
        spec_seed = (
            spec.training_spec.seed
            if spec.training_spec is not None and spec.training_spec.seed is not None
            else 0
        )
        effective_seed = spec_seed if seed is None else seed
        rng = ScopedRNGContext(
            seed=effective_seed,
            device=target_dev,
            require_exact_device_rng=require_exact_device_rng,
        )
        resolved_task = _resolve_and_validate_task(
            spec,
            task,
            rng_context=rng,
            allow_missing_task=False,
        )
        assert resolved_task is not None

        if model is None:
            built_model = self._builders.build_model(spec, device=target_dev)
        else:
            _validate_model_matches_spec(model, spec)
            built_model = model
            built_model.to(target_dev)

        built_optimizer = (
            _build_optimizer_from_spec(built_model, spec.training_spec)
            if optimizer is None
            else optimizer
        )
        if not isinstance(built_optimizer, Optimizer):
            raise UVMConfigError(
                f"optimizer must be Optimizer, got {type(built_optimizer).__name__}."
            )
        built_optimizer.to(target_dev)

        built_scheduler = (
            _build_scheduler_from_spec(built_optimizer, spec.training_spec)
            if scheduler is None
            else scheduler
        )
        self._coordinator.assert_unclaimed(
            model=built_model,
            optimizer=built_optimizer,
            scheduler=built_scheduler,
            task=resolved_task,
        )
        return rng, resolved_task, built_model, built_optimizer, built_scheduler

    def create(
        self,
        spec: ModelSpec,
        *,
        model_id: str | None = None,
        model: UVMModule | None = None,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        task: TrainableTaskProtocol | None = None,
        device: str | torch.device | None = None,
        seed: int | None = None,
        best_metric_name: str = "val_loss",
        best_metric_mode: Literal["min", "max"] = "min",
        retention_policy: RetentionPolicy | None = None,
        evaluation_retention_policy: EvaluationRetentionPolicy | None = None,
    ) -> ModelInstance:
        """Create and register an independent workspace and return a writable ``ModelInstance``."""
        if not isinstance(spec, ModelSpec):
            raise UVMConfigError(f"spec must be ModelSpec, got {type(spec).__name__}.")
        target_dev = resolve_device(device)
        rng, resolved_task, built_model, built_optimizer, built_scheduler = (
            self._prepare_training_components(
                spec,
                target_dev=target_dev,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                task=task,
                seed=seed,
                require_exact_device_rng=True,
            )
        )

        # Create workspace only after all runtime objects, schemas, and non-aliasing pass.
        temp_lease: WriterAdmissionLease | None = None
        ws = self._registry.create_and_register(
            spec,
            model_id=model_id,
            best_metric_name=best_metric_name,
            best_metric_mode=best_metric_mode,
            retention_policy=retention_policy,
            evaluation_retention_policy=evaluation_retention_policy,
        )
        scope: InstanceScope | None = None
        try:
            temp_lease = acquire_writer_admission(
                ws.root, purpose="writer_session", timeout_seconds=0.0
            )
            scope = InstanceScope(
                model_id=ws.model_id,
                workspace_root=ws.root,
                model=built_model,
                rng_context=rng,
                optimizer=built_optimizer,
                scheduler=built_scheduler,
                task=resolved_task,
                writer_lease=temp_lease,
                read_only=False,
                coordinator=self._coordinator,
            )
            return ModelInstance(
                workspace=ws,
                scope=scope,
                model=built_model,
                rng=rng,
                device=target_dev,
                optimizer=built_optimizer,
                scheduler=built_scheduler,
                task=resolved_task,
            )
        except Exception as exc:
            cleanup_errors: list[Exception] = []
            if scope is not None:
                try:
                    scope.close()
                except Exception as cleanup_exc:
                    cleanup_errors.append(cleanup_exc)
                    if temp_lease is not None:
                        try:
                            temp_lease.release()
                        except Exception as lease_exc:
                            cleanup_errors.append(lease_exc)
            elif temp_lease is not None:
                try:
                    temp_lease.release()
                except Exception as cleanup_exc:
                    cleanup_errors.append(cleanup_exc)
            err = UVMInstanceCreationError(
                f"Workspace {ws.model_id!r} was published at {ws.root}, but instance setup "
                f"failed ({type(exc).__name__}: {exc}). Workspace remains intact and recoverable.",
                model_id=ws.model_id,
                workspace_path=ws.root,
                workspace_published=True,
                cleanup_errors=tuple(f"{type(e).__name__}: {e}" for e in cleanup_errors),
            )
            for cleanup_err_item in cleanup_errors:
                err.add_note(
                    f"Cleanup failure ({type(cleanup_err_item).__name__}): {cleanup_err_item}"
                )
            raise err from exc

    def resume(
        self,
        model_id: str,
        *,
        selector: Literal["last", "best"] | int = "last",
        model: UVMModule | None = None,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        task: TrainableTaskProtocol | None = None,
        device: str | torch.device | None = None,
        sampler: DeterministicBatchLoader | DeterministicEpochSampler | None = None,
        require_exact_device_rng: bool = False,
        restore_global_rng: bool = False,
        allow_partial_cuda_rng_restore: bool = False,
        strict: bool = True,
        timeout_seconds: float = 0.0,
    ) -> ModelInstance:
        """Open workspace, acquire exclusive writer lease, restore generation, and return."""
        target_dev = resolve_device(device)
        ws = self._registry.get(model_id)
        rng, resolved_task, built_model, built_optimizer, built_scheduler = (
            self._prepare_training_components(
                ws.model_spec,
                target_dev=target_dev,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                task=task,
                seed=None,
                require_exact_device_rng=require_exact_device_rng,
            )
        )

        writer_lease = acquire_writer_admission(
            ws.root, purpose="writer_session", timeout_seconds=timeout_seconds
        )
        scope: InstanceScope | None = None
        try:
            loaded = load_generation_snapshot(
                ws,
                built_model,
                selector=selector,
                optimizer=built_optimizer,
                scheduler=built_scheduler,
                scoped_rng_context=rng,
                require_exact_device_rng=require_exact_device_rng,
                sampler=sampler,
                device=target_dev,
                strict=strict,
                restore_rng=restore_global_rng,
                allow_partial_cuda_rng_restore=allow_partial_cuda_rng_restore,
                snapshot_policy="committed_snapshot",
                timeout_seconds=max(timeout_seconds, 5.0),
            )
            scope = InstanceScope(
                model_id=ws.model_id,
                workspace_root=ws.root,
                model=built_model,
                rng_context=rng,
                optimizer=built_optimizer,
                scheduler=built_scheduler,
                task=resolved_task,
                writer_lease=writer_lease,
                read_only=False,
                coordinator=self._coordinator,
            )
            scope.set_lifecycle(InstanceLifecycle.PAUSED)
            return ModelInstance(
                workspace=ws,
                scope=scope,
                model=built_model,
                rng=rng,
                device=target_dev,
                optimizer=built_optimizer,
                scheduler=built_scheduler,
                task=resolved_task,
                history=loaded.get("restored_history"),
                current_epoch=int(loaded.get("epoch", 0)),
                global_step=int(loaded.get("global_step", 0)),
                last_generation_id=int(loaded["generation_id"]),
            )
        except Exception:
            if scope is not None:
                scope.close()
            else:
                writer_lease.release()
            raise

    def load_for_evaluation(
        self,
        model_id: str,
        *,
        selector: Literal["last", "best"] | int = "best",
        model: UVMModule | None = None,
        task: TrainableTaskProtocol | None = None,
        device: str | torch.device | None = None,
        snapshot_policy: Literal["require_unlocked", "committed_snapshot"] = "require_unlocked",
        strict: bool = True,
        timeout_seconds: float = 5.0,
    ) -> ModelInstance:
        """Load a validated read-only ``ModelInstance`` for inference or evaluation."""
        target_dev = resolve_device(device)
        ws = self._registry.get(model_id)
        spec = ws.model_spec
        rng = ScopedRNGContext(seed=0, device=target_dev, require_exact_device_rng=False)
        resolved_task = _resolve_and_validate_task(
            spec,
            task,
            rng_context=rng,
            allow_missing_task=True,
        )

        if model is None:
            built_model = self._builders.build_model(spec, device=target_dev)
        else:
            _validate_model_matches_spec(model, spec)
            built_model = model
            built_model.to(target_dev)

        loaded = load_generation_snapshot(
            ws,
            built_model,
            selector=selector,
            device=target_dev,
            strict=strict,
            snapshot_policy=snapshot_policy,
            timeout_seconds=timeout_seconds,
        )
        built_model.eval()
        scope = InstanceScope(
            model_id=ws.model_id,
            workspace_root=ws.root,
            model=built_model,
            rng_context=rng,
            optimizer=None,
            scheduler=None,
            task=resolved_task,
            writer_lease=None,
            read_only=True,
            coordinator=self._coordinator,
        )
        return ModelInstance(
            workspace=ws,
            scope=scope,
            model=built_model,
            rng=rng,
            device=target_dev,
            optimizer=None,
            scheduler=None,
            task=resolved_task,
            history=loaded.get("restored_history"),
            current_epoch=int(loaded.get("epoch", 0)),
            global_step=int(loaded.get("global_step", 0)),
            last_generation_id=int(loaded["generation_id"]),
        )

    def record_evaluation(
        self,
        model_id_or_instance: str | ModelInstance,
        dataloader: Iterable[Any],
        *,
        selector: Literal["last", "best"] | int = "best",
        task: TrainableTaskProtocol | None = None,
        device: str | torch.device | None = None,
        dataset_ref: DatasetReference | None = None,
        strict_durability: bool = True,
        auto_compact: bool = False,
        timeout_seconds: float = 5.0,
    ) -> EvaluationRecord:
        """Evaluate a committed generation and persist an immutable ``EvaluationRecord``."""
        if isinstance(model_id_or_instance, ModelInstance):
            inst = model_id_or_instance
            inst.scope.require_usable()
            eval_task = _resolve_and_validate_task(
                inst.spec,
                inst.task if task is None else task,
                rng_context=inst.rng,
                allow_missing_task=False,
            )
            assert eval_task is not None
            gid = inst.last_generation_id
            if gid is None:
                ptr = read_committed_snapshot(inst.workspace)
                if ptr is None:
                    raise UVMCheckpointError(
                        f"ModelInstance {inst.model_id!r} has no committed generation to evaluate."
                    )
                gid = ptr.committed_generation_id
            res = eval_task.evaluate(inst.model, dataloader, inst.device)
            metrics_payload: dict[str, float] = {
                "loss": res.loss,
                res.primary_metric_name: res.primary_metric_value,
            }
            for k, v in res.metrics.items():
                metrics_payload.setdefault(k, v)
            return persist_evaluation_record(
                inst.workspace,
                gid,
                metrics_payload,
                dataset_ref=dataset_ref,
                strict_durability=strict_durability,
                auto_compact=auto_compact,
                timeout_seconds=timeout_seconds,
            )

        if not isinstance(model_id_or_instance, str):
            raise UVMConfigError(
                "model_id_or_instance must be str or ModelInstance, "
                f"got {type(model_id_or_instance).__name__}."
            )

        # Require compatible task upfront even if task_type is non-classification.
        ws = self._registry.get(model_id_or_instance)
        _resolve_and_validate_task(
            ws.model_spec,
            task,
            rng_context=ScopedRNGContext(seed=0, device=resolve_device(device)),
            allow_missing_task=False,
        )
        inst = self.load_for_evaluation(
            model_id_or_instance,
            selector=selector,
            task=task,
            device=device,
            snapshot_policy="require_unlocked",
            timeout_seconds=timeout_seconds,
        )
        try:
            res = inst.evaluate(dataloader, save_record=False)
            assert inst.last_generation_id is not None
            metrics_payload = {
                "loss": res.loss,
                res.primary_metric_name: res.primary_metric_value,
            }
            for k, v in res.metrics.items():
                metrics_payload.setdefault(k, v)
            return persist_evaluation_record(
                inst.workspace,
                inst.last_generation_id,
                metrics_payload,
                dataset_ref=dataset_ref,
                strict_durability=strict_durability,
                auto_compact=auto_compact,
                timeout_seconds=timeout_seconds,
            )
        finally:
            inst.close()
