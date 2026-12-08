"""Independent model instance persistence, locking, workspace, and registry (IMI-2a/2b).

Purpose:
    Provide foundational cross-platform atomic filesystem helpers, process-identity
    validation, advisory kernel lock coordination, canonical manifests, independent
    workspace creation/loading, and derived registry indexing.

Public Interfaces:
    Locking, identity, workspace, registry, and manifest types from
    ``identity``, ``locks``, ``manifests``, ``workspace``, and ``registry``.
"""

from __future__ import annotations

from uvm.instances.identity import (
    WorkspaceIdentity,
    resolve_workspace_identity,
    validate_workspace_id,
)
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
from uvm.instances.registry import (
    InvalidWorkspaceReport,
    RegistryEntry,
    RegistryReconcileReport,
    UVMRegistryError,
    UVMWorkspaceRegistrationError,
    WorkspaceConflictReport,
    WorkspaceRegistry,
)
from uvm.instances.workspace import (
    RESERVED_WORKSPACE_SUBDIRS,
    UVMWorkspaceCompatibilityError,
    UVMWorkspaceExistsError,
    UVMWorkspaceNotFoundError,
    UVMWorkspaceValidationError,
    Workspace,
    WorkspaceValidationReport,
    create_workspace,
    open_workspace,
    validate_workspace,
)

__all__ = [
    "RESERVED_WORKSPACE_SUBDIRS",
    "CommittedSnapshotPointer",
    "EvaluationLockLease",
    "EvaluationRecord",
    "EvaluationRecordView",
    "EvaluationRetentionPolicy",
    "FailureStage",
    "GenerationLockLease",
    "GenerationSnapshotMeta",
    "InvalidWorkspaceReport",
    "LatestEvaluationPointer",
    "PinProbeSummary",
    "PublicationOutcome",
    "ReaderPinLease",
    "RecoveryLease",
    "RegistryEntry",
    "RegistryLockLease",
    "RegistryReconcileReport",
    "RetentionPolicy",
    "StagingCleanupReport",
    "StagingLease",
    "UVMConcurrencyError",
    "UVMPublicationError",
    "UVMRegistryError",
    "UVMWorkspaceCompatibilityError",
    "UVMWorkspaceExistsError",
    "UVMWorkspaceNotFoundError",
    "UVMWorkspaceRegistrationError",
    "UVMWorkspaceValidationError",
    "Workspace",
    "WorkspaceConflictReport",
    "WorkspaceIdentity",
    "WorkspaceManifest",
    "WorkspaceRegistry",
    "WorkspaceValidationReport",
    "WriterAdmissionLease",
    "acquire_compaction_lock",
    "acquire_evaluation_lock",
    "acquire_reader_pin",
    "acquire_registry_lock",
    "acquire_staging_lease",
    "acquire_writer_admission",
    "cleanup_stale_staging",
    "commit_staged_generation",
    "create_workspace",
    "generation_dirname",
    "open_workspace",
    "probe_pins",
    "resolve_evaluation_view",
    "resolve_workspace_identity",
    "select_best_candidate",
    "try_recovery_admission",
    "validate_workspace",
    "validate_workspace_id",
]
