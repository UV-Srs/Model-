"""Independent model instance persistence, locking, and manifest primitives (IMI-2a).

Purpose:
    Provide foundational cross-platform atomic filesystem helpers, process-identity
    validation, advisory kernel lock coordination, and canonical manifests for
    independent UVM workspaces.

Public Interfaces:
    Locking, process inspection, and manifest types from ``locks`` and ``manifests``.
"""

from __future__ import annotations

from uvm.instances.locks import (
    EvaluationLockLease,
    GenerationLockLease,
    PinProbeSummary,
    ReaderPinLease,
    RecoveryLease,
    RegistryLockLease,
    StagingCleanupReport,
    StagingLease,
    UVMConcurrencyError,
    WriterAdmissionLease,
    acquire_compaction_lock,
    acquire_evaluation_lock,
    acquire_reader_pin,
    acquire_registry_lock,
    acquire_staging_lease,
    acquire_writer_admission,
    cleanup_stale_staging,
    probe_pins,
    try_recovery_admission,
)
from uvm.instances.manifests import (
    CommittedSnapshotPointer,
    EvaluationRecord,
    EvaluationRecordView,
    EvaluationRetentionPolicy,
    FailureStage,
    GenerationSnapshotMeta,
    LatestEvaluationPointer,
    PublicationOutcome,
    RetentionPolicy,
    UVMPublicationError,
    WorkspaceManifest,
    commit_staged_generation,
    generation_dirname,
    resolve_evaluation_view,
    select_best_candidate,
)

__all__ = [
    "CommittedSnapshotPointer",
    "EvaluationLockLease",
    "EvaluationRecord",
    "EvaluationRecordView",
    "EvaluationRetentionPolicy",
    "FailureStage",
    "GenerationLockLease",
    "GenerationSnapshotMeta",
    "LatestEvaluationPointer",
    "PinProbeSummary",
    "PublicationOutcome",
    "ReaderPinLease",
    "RecoveryLease",
    "RegistryLockLease",
    "RetentionPolicy",
    "StagingCleanupReport",
    "StagingLease",
    "UVMConcurrencyError",
    "UVMPublicationError",
    "WorkspaceManifest",
    "WriterAdmissionLease",
    "acquire_compaction_lock",
    "acquire_evaluation_lock",
    "acquire_reader_pin",
    "acquire_registry_lock",
    "acquire_staging_lease",
    "acquire_writer_admission",
    "cleanup_stale_staging",
    "commit_staged_generation",
    "generation_dirname",
    "probe_pins",
    "resolve_evaluation_view",
    "select_best_candidate",
    "try_recovery_admission",
]
