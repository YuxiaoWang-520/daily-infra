"""Reference implementations for Section 13.03 exercises."""

from __future__ import annotations

import math
import random
import struct
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass

from exercises import (
    DistributedCacheConfig,
    DistributedCacheResult,
    LocalShardCacheConfig,
    MdsShardArtifact,
    MetaConsistencyConfig,
    MetaConsistencyResult,
    ShardCacheSimResult,
    SpannerIndex,
)

_UINT32_STRUCT = struct.Struct("<I")
_PAIR_UINT32_STRUCT = struct.Struct("<II")
_UINT32_BYTES = _UINT32_STRUCT.size
_MDS_EMPTY_HEADER_BYTES = 2 * _UINT32_BYTES
_STEP_FLOOR_EPS = 1e-12
_ALLOWED_SHUFFLE_MODES = frozenset({"global_randperm", "canonical_py1s"})
_ALLOWED_EVICTION_POLICIES = frozenset({"lru", "minio_no_evict", "two_random"})
_ALLOWED_DIST_POLICIES = frozenset(
    {"isolated_lru", "isolated_minio", "coordl_partitioned", "quiver_substitutable"}
)
_ALLOWED_META_MODES = frozenset({"no_cache", "ttl_only", "bcast_invalidation"})


@dataclass(frozen=True)
class _DistSimStats:
    """Internal access counters accumulated across distributed cache simulation."""

    local_hits: int
    peer_hits: int
    remote_misses: int
    steady_accesses: int
    steady_local: int
    steady_peer: int
    steady_remote: int


def _validate_int(value: int, name: str) -> int:
    """Validate that a parameter is an int (explicitly rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a strict positive int (rejecting bool)."""
    val = _validate_int(value, name)
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return val


def _validate_non_negative_float(value: float, name: str) -> float:
    """Validate that a parameter is a finite non-negative float/int."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return val


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that a parameter is a finite positive float/int."""
    val = _validate_non_negative_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return val


def _encode_mds_shard(shard_id: int, payloads: list[bytes]) -> MdsShardArtifact:
    """Encode sample payloads into [num_samples | offsets[N+1] | data] layout."""
    num_samples = len(payloads)
    header_bytes = (1 + num_samples + 1) * _UINT32_BYTES
    offsets: list[int] = [header_bytes]
    cursor = header_bytes
    for blob in payloads:
        cursor += len(blob)
        offsets.append(cursor)

    header = bytearray(header_bytes)
    _UINT32_STRUCT.pack_into(header, 0, num_samples)
    for idx, off in enumerate(offsets):
        _UINT32_STRUCT.pack_into(header, (1 + idx) * _UINT32_BYTES, off)
    raw = bytes(header) + b"".join(payloads)
    return MdsShardArtifact(shard_id=shard_id, num_samples=num_samples, raw_bytes=raw)


def _build_spanner(shard_counts: list[int], span_size: int) -> SpannerIndex:
    """Construct a SpannerIndex matching mosaicml/streaming Spanner semantics."""
    bounds = [0]
    for count in shard_counts:
        bounds.append(bounds[-1] + count)
    total_samples = bounds[-1]

    sample_shards: list[int] = []
    for sid, count in enumerate(shard_counts):
        sample_shards.extend([sid] * count)

    spans: list[tuple[int, ...]] = []
    for start in range(0, total_samples, span_size):
        chunk = sample_shards[start : start + span_size]
        spans.append(tuple(range(min(chunk), max(chunk) + 1)))

    return SpannerIndex(
        span_size=span_size,
        shard_bounds=tuple(bounds),
        spans=tuple(spans),
        num_samples=total_samples,
    )


def pack_mds_shards(
    samples: list[bytes],
    size_limit_bytes: int,
    span_size: int = 16,
) -> tuple[list[MdsShardArtifact], SpannerIndex]:
    """Pack variable-sized sample payloads into MDS-style shards and build a Spanner."""
    _validate_positive_int(size_limit_bytes, "size_limit_bytes")
    _validate_positive_int(span_size, "span_size")
    if not samples:
        raise ValueError("samples must not be empty")

    shards: list[MdsShardArtifact] = []
    current: list[bytes] = []
    current_bytes = _MDS_EMPTY_HEADER_BYTES

    for idx, payload in enumerate(samples):
        if not isinstance(payload, (bytes, bytearray)):
            raise ValueError(f"sample {idx} must be bytes-like")
        blob = bytes(payload)
        sample_cost = len(blob) + _UINT32_BYTES
        if current and current_bytes + sample_cost > size_limit_bytes:
            shards.append(_encode_mds_shard(len(shards), current))
            current = []
            current_bytes = _MDS_EMPTY_HEADER_BYTES
        current.append(blob)
        current_bytes += sample_cost

    if current:
        shards.append(_encode_mds_shard(len(shards), current))

    spanner = _build_spanner([s.num_samples for s in shards], span_size=span_size)
    return shards, spanner


def read_mds_sample(shard: MdsShardArtifact, relative_idx: int) -> bytes:
    """Read one sample payload in O(1) using the MDS uint32 offset header."""
    _validate_int(relative_idx, "relative_idx")
    if relative_idx < 0 or relative_idx >= shard.num_samples:
        raise IndexError(
            f"relative_idx {relative_idx} out of range [0, {shard.num_samples})"
        )
    offset_pos = (1 + relative_idx) * _UINT32_BYTES
    begin, end = _PAIR_UINT32_STRUCT.unpack_from(shard.raw_bytes, offset_pos)
    return shard.raw_bytes[begin:end]


def resolve_spanner(spanner: SpannerIndex, global_sample_id: int) -> tuple[int, int]:
    """Resolve global sample ID to (shard_id, relative_idx) via O(1) span bucket."""
    _validate_int(global_sample_id, "global_sample_id")
    if global_sample_id < 0 or global_sample_id >= spanner.num_samples:
        raise IndexError(
            f"global_sample_id {global_sample_id} out of range "
            f"[0, {spanner.num_samples})"
        )
    span_idx = global_sample_id // spanner.span_size
    for shard_id in spanner.spans[span_idx]:
        start = spanner.shard_bounds[shard_id]
        stop = spanner.shard_bounds[shard_id + 1]
        if start <= global_sample_id < stop:
            return shard_id, global_sample_id - start
    raise RuntimeError(f"Spanner lookup failed for sample {global_sample_id}")


class _NodeShardCache:
    """Single-node shared shard cache supporting lru, minio_no_evict, and two_random."""

    def __init__(self, limit_shards: int, policy: str, rng: random.Random) -> None:
        self.limit = limit_shards
        self.policy = policy
        self.rng = rng
        self.lru_entries: OrderedDict[int, int] = OrderedDict()
        self.atimes: dict[int, int] = {}
        self.tick = 0
        self.hits = 0
        self.downloads = 0
        self.evictions = 0

    def access_shard(self, shard_id: int) -> None:
        """Record access to shard_id, downloading and optionally evicting on miss."""
        self.tick += 1
        if shard_id in self.atimes:
            self.hits += 1
            self.atimes[shard_id] = self.tick
            if self.policy == "lru":
                self.lru_entries.move_to_end(shard_id)
            return

        self.downloads += 1
        if self.policy == "minio_no_evict":
            if len(self.atimes) < self.limit:
                self.atimes[shard_id] = self.tick
            return

        if len(self.atimes) >= self.limit:
            self._evict_one()
        self.atimes[shard_id] = self.tick
        if self.policy == "lru":
            self.lru_entries[shard_id] = self.tick

    def _evict_one(self) -> None:
        """Evict one cached shard according to the configured replacement policy."""
        self.evictions += 1
        if self.policy == "lru":
            victim, _ = self.lru_entries.popitem(last=False)
            del self.atimes[victim]
            return
        keys = list(self.atimes.keys())
        if len(keys) == 1:
            victim = keys[0]
        else:
            cand_a, cand_b = self.rng.sample(keys, 2)
            victim = cand_a if self.atimes[cand_a] <= self.atimes[cand_b] else cand_b
        del self.atimes[victim]


def _canonical_node_plan(
    cfg: LocalShardCacheConfig,
    epoch: int,
) -> list[list[int]]:
    """Assign fixed shard spans per canonical node and shuffle intra-node per epoch."""
    run_rng = random.Random(cfg.seed)
    shard_order = list(range(cfg.num_shards))
    run_rng.shuffle(shard_order)

    epoch_rng = random.Random(cfg.seed + epoch)
    per_node_orders: list[list[int]] = [[] for _ in range(cfg.num_nodes)]
    for pos, shard_id in enumerate(shard_order):
        node_id = (pos * cfg.num_nodes) // cfg.num_shards
        per_node_orders[node_id].append(shard_id)

    result: list[list[int]] = []
    for node_shards in per_node_orders:
        epoch_rng.shuffle(node_shards)
        seq: list[int] = []
        for sid in node_shards:
            base = sid * cfg.samples_per_shard
            local_samples = list(range(base, base + cfg.samples_per_shard))
            epoch_rng.shuffle(local_samples)
            seq.extend(local_samples)
        result.append(seq)
    return result


def _global_randperm_plan(cfg: LocalShardCacheConfig, epoch: int) -> list[list[int]]:
    """Build global randperm order sliced round-robin across nodes."""
    total_samples = cfg.num_shards * cfg.samples_per_shard
    epoch_rng = random.Random(cfg.seed + epoch)
    order = list(range(total_samples))
    epoch_rng.shuffle(order)
    return [order[node :: cfg.num_nodes] for node in range(cfg.num_nodes)]


def _validate_local_shard_config(
    cfg: LocalShardCacheConfig,
    shuffle_mode: str,
    eviction_policy: str,
) -> None:
    """Validate configuration and policy arguments for local shard cache simulation."""
    _validate_positive_int(cfg.num_shards, "num_shards")
    _validate_positive_int(cfg.samples_per_shard, "samples_per_shard")
    _validate_positive_int(cfg.cache_limit_shards, "cache_limit_shards")
    _validate_positive_int(cfg.num_nodes, "num_nodes")
    _validate_positive_int(cfg.epochs, "epochs")
    _validate_int(cfg.seed, "seed")
    if shuffle_mode not in _ALLOWED_SHUFFLE_MODES:
        raise ValueError(f"Unsupported shuffle_mode: {shuffle_mode!r}")
    if eviction_policy not in _ALLOWED_EVICTION_POLICIES:
        raise ValueError(f"Unsupported eviction_policy: {eviction_policy!r}")
    if cfg.num_shards < cfg.num_nodes:
        raise ValueError("num_shards must be >= num_nodes")


def _run_shard_cache_epoch(
    cfg: LocalShardCacheConfig,
    caches: list[_NodeShardCache],
    shuffle_mode: str,
    epoch: int,
) -> tuple[int, int, int]:
    """Run one epoch across all nodes and return (reads, hits, downloads)."""
    node_sequences = (
        _global_randperm_plan(cfg, epoch)
        if shuffle_mode == "global_randperm"
        else _canonical_node_plan(cfg, epoch)
    )
    pre_hits = sum(c.hits for c in caches)
    pre_downloads = sum(c.downloads for c in caches)
    for nid, seq in enumerate(node_sequences):
        cache = caches[nid]
        for sample_id in seq:
            cache.access_shard(sample_id // cfg.samples_per_shard)
    reads = sum(len(seq) for seq in node_sequences)
    hits = sum(c.hits for c in caches) - pre_hits
    downloads = sum(c.downloads for c in caches) - pre_downloads
    return reads, hits, downloads


def simulate_local_shard_cache(
    config: LocalShardCacheConfig,
    shuffle_mode: str,
    eviction_policy: str,
) -> ShardCacheSimResult:
    """Simulate shard caching under global vs canonical-node locality shuffle."""
    _validate_local_shard_config(config, shuffle_mode, eviction_policy)
    caches = [
        _NodeShardCache(
            limit_shards=config.cache_limit_shards,
            policy=eviction_policy,
            rng=random.Random(config.seed + 1000 + nid),
        )
        for nid in range(config.num_nodes)
    ]

    epoch1_downloads = 0
    steady_reads = 0
    steady_hits = 0
    steady_downloads = 0

    for epoch in range(config.epochs):
        reads, hits, downloads = _run_shard_cache_epoch(
            config, caches, shuffle_mode, epoch
        )
        if epoch == 0:
            epoch1_downloads = downloads
        else:
            steady_reads += reads
            steady_hits += hits
            steady_downloads += downloads

    steady_hit_rate = (steady_hits / steady_reads) if steady_reads > 0 else 0.0
    total_samples = config.num_shards * config.samples_per_shard
    return ShardCacheSimResult(
        shuffle_mode=shuffle_mode,
        eviction_policy=eviction_policy,
        num_nodes=config.num_nodes,
        num_shards=config.num_shards,
        cache_limit_shards=config.cache_limit_shards,
        epochs=config.epochs,
        total_sample_reads=config.epochs * total_samples,
        cache_hits=sum(c.hits for c in caches),
        remote_downloads=sum(c.downloads for c in caches),
        evictions=sum(c.evictions for c in caches),
        epoch1_downloads=epoch1_downloads,
        steady_downloads_after_epoch1=steady_downloads,
        steady_hit_rate=round(steady_hit_rate, 6),
    )


def _validate_dist_config(cfg: DistributedCacheConfig, policy: str) -> None:
    """Validate distributed cluster cache simulation configuration."""
    _validate_positive_int(cfg.num_nodes, "num_nodes")
    _validate_positive_int(cfg.num_items, "num_items")
    _validate_positive_int(cfg.chunk_size, "chunk_size")
    _validate_positive_int(cfg.local_cache_items_per_node, "local_cache_items_per_node")
    _validate_positive_int(cfg.num_concurrent_jobs, "num_concurrent_jobs")
    _validate_positive_int(cfg.epochs, "epochs")
    _validate_int(cfg.seed, "seed")
    _validate_positive_float(cfg.item_size_mb, "item_size_mb")
    _validate_positive_float(cfg.local_nvme_mb_s, "local_nvme_mb_s")
    _validate_positive_float(cfg.peer_net_mb_s, "peer_net_mb_s")
    _validate_positive_float(cfg.remote_store_mb_s, "remote_store_mb_s")
    _validate_positive_float(cfg.cpu_prep_mb_s, "cpu_prep_mb_s")
    _validate_positive_float(cfg.gpu_ingest_mb_s, "gpu_ingest_mb_s")
    if policy not in _ALLOWED_DIST_POLICIES:
        raise ValueError(f"Unsupported distributed cache policy: {policy!r}")
    if cfg.num_items % cfg.chunk_size != 0:
        raise ValueError("num_items must be divisible by chunk_size")
    if cfg.epochs < 2:
        raise ValueError("epochs must be >= 2 to compute steady-state metrics")
    if (
        policy == "quiver_substitutable"
        and cfg.num_nodes * cfg.local_cache_items_per_node < cfg.chunk_size
    ):
        raise ValueError(
            "cluster aggregate cache capacity must be >= chunk_size for Quiver"
        )


def _iter_epoch_job_accesses(
    cfg: DistributedCacheConfig,
    epoch: int,
) -> Iterator[tuple[int, int]]:
    """Yield (requesting_node_id, item_id) interleaved across concurrent jobs."""
    job_orders: list[list[int]] = []
    for job_id in range(cfg.num_concurrent_jobs):
        rng = random.Random(cfg.seed + epoch * 100 + job_id)
        order = list(range(cfg.num_items))
        rng.shuffle(order)
        job_orders.append(order)

    for pos in range(cfg.num_items):
        for job_id in range(cfg.num_concurrent_jobs):
            yield (pos + job_id) % cfg.num_nodes, job_orders[job_id][pos]


def _simulate_isolated_node_policy(
    cfg: DistributedCacheConfig,
    policy: str,
) -> _DistSimStats:
    """Simulate isolated_lru or isolated_minio across concurrent jobs and epochs."""
    caches: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(cfg.num_nodes)]
    local_hits = 0
    remote_misses = 0
    steady_accesses = 0
    steady_local = 0
    steady_remote = 0

    for epoch in range(cfg.epochs):
        for nid, item in _iter_epoch_job_accesses(cfg, epoch):
            cache = caches[nid]
            if item in cache:
                local_hits += 1
                if policy == "isolated_lru":
                    cache.move_to_end(item)
                if epoch > 0:
                    steady_local += 1
            else:
                remote_misses += 1
                if epoch > 0:
                    steady_remote += 1
                if len(cache) < cfg.local_cache_items_per_node:
                    cache[item] = None
                elif policy == "isolated_lru":
                    cache.popitem(last=False)
                    cache[item] = None
            if epoch > 0:
                steady_accesses += 1

    return _DistSimStats(
        local_hits=local_hits,
        peer_hits=0,
        remote_misses=remote_misses,
        steady_accesses=steady_accesses,
        steady_local=steady_local,
        steady_peer=0,
        steady_remote=steady_remote,
    )


def _assign_coordl_owners(cfg: DistributedCacheConfig) -> dict[int, int]:
    """Assign each dataset item to at most one fixed owner node within budget."""
    per_node_cap = min(
        cfg.local_cache_items_per_node,
        math.ceil(cfg.num_items / cfg.num_nodes),
    )
    owner_node: dict[int, int] = {}
    node_counts = [0] * cfg.num_nodes
    for item in range(cfg.num_items):
        cand = item % cfg.num_nodes
        if node_counts[cand] < per_node_cap:
            owner_node[item] = cand
            node_counts[cand] += 1
    return owner_node


def _simulate_coordl_partitioned(cfg: DistributedCacheConfig) -> _DistSimStats:
    """Simulate CoorDL Partitioned MinIO Caching across nodes."""
    owner_node = _assign_coordl_owners(cfg)
    populated: set[int] = set()
    local_hits = 0
    peer_hits = 0
    remote_misses = 0
    steady_accesses = 0
    steady_local = 0
    steady_peer = 0
    steady_remote = 0

    for epoch in range(cfg.epochs):
        for nid, item in _iter_epoch_job_accesses(cfg, epoch):
            owner = owner_node.get(item)
            if item in populated and owner is not None:
                if owner == nid:
                    local_hits += 1
                    steady_local += int(epoch > 0)
                else:
                    peer_hits += 1
                    steady_peer += int(epoch > 0)
            else:
                remote_misses += 1
                steady_remote += int(epoch > 0)
                if owner is not None:
                    populated.add(item)
            steady_accesses += int(epoch > 0)

    return _DistSimStats(
        local_hits=local_hits,
        peer_hits=peer_hits,
        remote_misses=remote_misses,
        steady_accesses=steady_accesses,
        steady_local=steady_local,
        steady_peer=steady_peer,
        steady_remote=steady_remote,
    )


def _quiver_chunk_order(
    num_chunks: int,
    epoch: int,
    resident_queue: OrderedDict[int, dict[int, int]],
) -> list[int]:
    """Order chunks so already-resident chunks run first on subsequent epochs."""
    chunk_order = list(range(num_chunks))
    if epoch == 0 or not resident_queue:
        return chunk_order
    warm = [cid for cid in chunk_order if cid in resident_queue]
    cold = [cid for cid in chunk_order if cid not in resident_queue]
    return warm + cold


def _iter_quiver_chunk_accesses(
    cfg: DistributedCacheConfig,
    epoch: int,
    chunk_id: int,
) -> Iterator[tuple[int, int]]:
    """Yield (requesting_node_id, item_id) within one Quiver chunk across jobs."""
    start = chunk_id * cfg.chunk_size
    job_chunks: list[list[int]] = []
    for job_id in range(cfg.num_concurrent_jobs):
        items = list(range(start, start + cfg.chunk_size))
        rng = random.Random(cfg.seed + epoch * 1000 + chunk_id * 10 + job_id)
        rng.shuffle(items)
        job_chunks.append(items)

    for pos in range(cfg.chunk_size):
        for job_id in range(cfg.num_concurrent_jobs):
            yield (pos + job_id) % cfg.num_nodes, job_chunks[job_id][pos]


def _simulate_quiver_substitutable(cfg: DistributedCacheConfig) -> _DistSimStats:
    """Simulate Quiver double-buffered chunks with cooperative miss handling."""
    num_chunks = cfg.num_items // cfg.chunk_size
    cluster_cap = cfg.num_nodes * cfg.local_cache_items_per_node
    max_chunks = min(num_chunks, cluster_cap // cfg.chunk_size)
    resident_queue: OrderedDict[int, dict[int, int]] = OrderedDict()

    local_hits = 0
    peer_hits = 0
    remote_misses = 0
    steady_accesses = 0
    steady_local = 0
    steady_peer = 0
    steady_remote = 0

    for epoch in range(cfg.epochs):
        for chunk_id in _quiver_chunk_order(num_chunks, epoch, resident_queue):
            if chunk_id in resident_queue:
                owners = resident_queue[chunk_id]
                resident_queue.move_to_end(chunk_id)
            else:
                while len(resident_queue) >= max_chunks:
                    resident_queue.popitem(last=False)
                owners = {}
                resident_queue[chunk_id] = owners

            for req_node, item in _iter_quiver_chunk_accesses(cfg, epoch, chunk_id):
                if item not in owners:
                    owners[item] = item % cfg.num_nodes
                    remote_misses += 1
                    steady_remote += int(epoch > 0)
                elif owners[item] == req_node:
                    local_hits += 1
                    steady_local += int(epoch > 0)
                else:
                    peer_hits += 1
                    steady_peer += int(epoch > 0)
                steady_accesses += int(epoch > 0)

    return _DistSimStats(
        local_hits=local_hits,
        peer_hits=peer_hits,
        remote_misses=remote_misses,
        steady_accesses=steady_accesses,
        steady_local=steady_local,
        steady_peer=steady_peer,
        steady_remote=steady_remote,
    )


def simulate_distributed_dataset_cache(
    config: DistributedCacheConfig,
    policy: str,
) -> DistributedCacheResult:
    """Compare isolated, CoorDL partitioned, and Quiver substitutable policies."""
    _validate_dist_config(config, policy)

    if policy in {"isolated_lru", "isolated_minio"}:
        stats = _simulate_isolated_node_policy(config, policy)
    elif policy == "coordl_partitioned":
        stats = _simulate_coordl_partitioned(config)
    else:
        stats = _simulate_quiver_substitutable(config)

    p_loc = stats.steady_local / stats.steady_accesses
    p_peer = stats.steady_peer / stats.steady_accesses
    p_rem = stats.steady_remote / stats.steady_accesses
    inv_fetch = (
        (p_loc / config.local_nvme_mb_s)
        + (p_peer / config.peer_net_mb_s)
        + (p_rem / config.remote_store_mb_s)
    )
    eff_fetch = 1.0 / inv_fetch
    compute_bound = min(config.cpu_prep_mb_s, config.gpu_ingest_mb_s)

    return DistributedCacheResult(
        policy=policy,
        epochs=config.epochs,
        total_accesses=config.epochs * config.num_concurrent_jobs * config.num_items,
        local_hits=stats.local_hits,
        peer_hits=stats.peer_hits,
        remote_misses=stats.remote_misses,
        steady_remote_misses_after_epoch1=stats.steady_remote,
        steady_effective_fetch_mb_s=round(eff_fetch, 2),
        steady_bottleneck_mb_s=round(min(eff_fetch, compute_bound), 2),
        fetch_stall_eliminated=eff_fetch >= compute_bound,
    )


def _validate_meta_config(cfg: MetaConsistencyConfig, mode: str) -> None:
    """Validate metadata cache consistency simulation configuration."""
    _validate_positive_int(cfg.num_files, "num_files")
    if mode not in _ALLOWED_META_MODES:
        raise ValueError(f"Unsupported metadata cache mode: {mode!r}")
    _validate_non_negative_float(cfg.ttl_s, "ttl_s")
    _validate_positive_float(cfg.update_time_s, "update_time_s")
    _validate_positive_float(cfg.total_duration_s, "total_duration_s")
    _validate_positive_float(cfg.read_interval_s, "read_interval_s")


def _apply_metadata_mutation(
    server_versions: dict[int, int],
    client_cache: dict[int, tuple[int, float]],
    mode: str,
) -> None:
    """Bump versions on half the files and push invalidations under BCAST mode."""
    num_mutated = max(1, len(server_versions) // 2)
    for fid in range(num_mutated):
        server_versions[fid] += 1
        if mode == "bcast_invalidation":
            client_cache.pop(fid, None)


def simulate_metadata_cache_consistency(
    config: MetaConsistencyConfig,
    mode: str,
) -> MetaConsistencyResult:
    """Compare no_cache, ttl_only, and bcast_invalidation on RPCs and stale reads."""
    _validate_meta_config(config, mode)
    server_versions = {fid: 1 for fid in range(config.num_files)}
    client_cache: dict[int, tuple[int, float]] = {}

    updated = False
    total_reads = 0
    server_rpcs = 0
    cache_hits = 0
    stale_reads = 0

    num_steps = (
        int(
            math.floor(
                config.total_duration_s / config.read_interval_s + _STEP_FLOOR_EPS
            )
        )
        + 1
    )
    for step in range(num_steps):
        now_s = step * config.read_interval_s
        if not updated and now_s >= config.update_time_s:
            updated = True
            _apply_metadata_mutation(server_versions, client_cache, mode)

        for fid in range(config.num_files):
            total_reads += 1
            truth = server_versions[fid]
            cached = client_cache.get(fid)
            if mode != "no_cache" and cached is not None and now_s < cached[1]:
                cache_hits += 1
                observed = cached[0]
            else:
                server_rpcs += 1
                observed = truth
                if mode != "no_cache":
                    client_cache[fid] = (truth, now_s + config.ttl_s)
            stale_reads += int(observed != truth)

    reduction = 1.0 - (server_rpcs / total_reads)
    return MetaConsistencyResult(
        mode=mode,
        total_reads=total_reads,
        server_rpcs=server_rpcs,
        cache_hits=cache_hits,
        stale_reads=stale_reads,
        rpc_reduction_ratio=round(reduction, 6),
    )
