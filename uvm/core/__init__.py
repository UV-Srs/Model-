"""Core UVM engine abstractions: parameters, modules, devices, seeds, and exceptions."""

from __future__ import annotations

from uvm.core.contracts import (
    LOSS_REDUCTION_MODES,
    TaskEvalResult,
    TaskStepResult,
    TrainableTaskProtocol,
)
from uvm.core.device import (
    devices_match,
    empty_cuda_cache,
    ensure_model_and_tensors_on_same_device,
    ensure_module_device,
    ensure_same_device,
    get_cuda_memory_stats,
    get_device_info,
    get_module_device,
    is_cuda_available,
    move_batch_to_device,
    move_to_device,
    normalize_device,
    reset_cuda_peak_memory_stats,
    resolve_device,
)
from uvm.core.exceptions import (
    UVMCheckpointError,
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMError,
    UVMExportError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.identity import generate_model_id
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.core.reproducibility import (
    REPRODUCIBILITY_LIMITATIONS,
    capture_reproducibility_metadata,
    compute_experiment_config_hash,
    create_generator,
    deterministic_shuffle_indices,
    get_rng_state,
    normalize_experiment_config,
    set_rng_state,
    set_seed,
)
from uvm.core.sampling import (
    DeterministicBatchLoader,
    DeterministicEpochSampler,
    collate_batch,
)
from uvm.core.validation import assert_finite, parse_pair

__all__ = [
    "LOSS_REDUCTION_MODES",
    "REPRODUCIBILITY_LIMITATIONS",
    "DeterministicBatchLoader",
    "DeterministicEpochSampler",
    "TaskEvalResult",
    "TaskStepResult",
    "TrainableTaskProtocol",
    "UVMCheckpointError",
    "UVMConfigError",
    "UVMDataValidationError",
    "UVMDeviceError",
    "UVMError",
    "UVMExportError",
    "UVMModule",
    "UVMNumericalError",
    "UVMParameter",
    "UVMShapeError",
    "assert_finite",
    "capture_reproducibility_metadata",
    "collate_batch",
    "compute_experiment_config_hash",
    "create_generator",
    "deterministic_shuffle_indices",
    "devices_match",
    "empty_cuda_cache",
    "ensure_model_and_tensors_on_same_device",
    "ensure_module_device",
    "ensure_same_device",
    "generate_model_id",
    "get_cuda_memory_stats",
    "get_device_info",
    "get_module_device",
    "get_rng_state",
    "is_cuda_available",
    "move_batch_to_device",
    "move_to_device",
    "normalize_device",
    "normalize_experiment_config",
    "parse_pair",
    "reset_cuda_peak_memory_stats",
    "resolve_device",
    "set_rng_state",
    "set_seed",
]
