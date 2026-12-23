"""Starter templates for Section 13.05 CPU exercises.

Complete the placeholder functions below, then compare against ``answers.py``
or run ``python3 -m unittest discover -s code -p 'test_*.py' -v``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PoolWorkloadStep:
    """Single chunk write or read step in the multi-tenant KV pool."""

    tenant_id: str
    key: str
    size_bytes: int
    op: str = "put"  # "put" or "get"


def validate_tenant_id(tenant_id: str) -> bool:
    """Return True iff ``tenant_id`` satisfies Mooncake TenantId rules.

    Rules:
    - Non-empty string;
    - Must not start with ``'_'`` (reserved prefix);
    - Every character must be printable ASCII (``0x20 <= ord(c) < 0x7f``).
    """
    raise NotImplementedError("TODO: implement validate_tenant_id")


def compute_salted_prefix_hashes(
    tokens: Sequence[int],
    block_size: int,
    cache_salt: Optional[str],
    engine: str = "vllm_v1",
) -> List[str]:
    """Compute chained SHA-256 hex digests for salted token blocks.

    - For ``engine == 'vllm_v1'``, hash complete blocks only and inject
      non-empty ``cache_salt`` on block 0.
    - For ``engine == 'sglang'``, hash non-empty ``cache_salt`` into the initial
      root seed and include any non-empty trailing partial block.
    """
    raise NotImplementedError("TODO: implement compute_salted_prefix_hashes")


def allocate_effective_quotas(
    requested_quotas: Dict[str, int],
    allocatable_capacity_bytes: int,
) -> Dict[str, int]:
    """Scale requested quotas to fit ``allocatable_capacity_bytes``.

    When ``sum(requested) <= allocatable_capacity_bytes``, assign each tenant its
    exact requested bytes. Otherwise use proportional floor plus Hamilton
    largest-remainder distribution (tie-broken lexicographically by tenant_id).
    """
    raise NotImplementedError("TODO: implement allocate_effective_quotas")


@dataclass(frozen=True)
class BackfillRequest:
    """One L2 -> L1 prefetch or Disk -> DRAM promotion request."""

    req_id: str
    tenant_id: str
    priority: str  # "HIGH" or "NORMAL"
    chunks: int
    chunk_bytes: int
    freq: int = 1
    skip_l1: bool = False

    @property
    def total_bytes(self) -> int:
        """Total byte size requested across all chunks."""
        return self.chunks * self.chunk_bytes


@dataclass(frozen=True)
class PrefetchAdmissionState:
    """Snapshot of L1 occupancy and in-flight prefetch bytes."""

    l1_capacity_bytes: int
    l1_used_bytes: int
    staging_bytes: int
    lookup_bytes: int
    prefetch_locked_bytes: int
    inflight_watermark: float = 0.5
    idle: bool = False


def can_admit_prefetch(
    state: PrefetchAdmissionState,
    request_bytes: int,
) -> Tuple[bool, str]:
    """Decide whether LMCache PrefetchController may admit ``request_bytes``.

    Must check:
    1. Physical free check: ``cap - used - lookup >= request_bytes``.
    2. Idle bypass: if ``state.idle`` and ``state.prefetch_locked_bytes == 0``, admit.
    3. In-flight watermark: ``staging + lookup + locked + request <= watermark * cap``.
    """
    raise NotImplementedError("TODO: implement can_admit_prefetch")
