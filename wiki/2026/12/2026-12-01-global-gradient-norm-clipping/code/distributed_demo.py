"""Two local Gloo ranks: scalar reduction and DTensor gradient clipping."""

import json
import math
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, directory: str) -> None:
    # All files belong to the parent's temporary directory, never the repository.
    folder = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(folder / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Shard

        value = float(3 + rank)
        local_square = torch.tensor(value * value, dtype=torch.float64, device="cpu")
        dist.all_reduce(local_square, op=dist.ReduceOp.SUM)
        unique_norm = local_square.sqrt().item()
        # A repeated complete [3,4] gradient is not another disjoint shard.
        repeated_square = torch.tensor(25.0, dtype=torch.float64, device="cpu")
        dist.all_reduce(repeated_square, op=dist.ReduceOp.SUM)
        repeated_wrong_norm = repeated_square.sqrt().item()
        # Add a shared coordinate (12) once, after the shard reduction.
        mixed_norm = math.sqrt(local_square.item() + 12.0**2)

        mesh = DeviceMesh("cpu", [0, 1])
        local_parameter = torch.zeros(1, dtype=torch.float64, device="cpu")
        parameter = torch.nn.Parameter(
            DTensor.from_local(
                local_parameter,
                mesh,
                [Shard(0)],
                run_check=True,
                shape=torch.Size([2]),
                stride=(1,),
            )
        )
        parameter.grad = DTensor.from_local(
            torch.tensor([value], dtype=torch.float64, device="cpu"),
            mesh,
            [Shard(0)],
            run_check=True,
            shape=torch.Size([2]),
            stride=(1,),
        )
        total = torch.nn.utils.clip_grad_norm_(
            [parameter], 1.0, error_if_nonfinite=True, foreach=False
        )
        full_norm = total.full_tensor().item()
        full_gradient = parameter.grad.full_tensor().tolist()
        result = {
            "rank": rank,
            "shard_value_before": value,
            "scalar_all_reduce_norm": unique_norm,
            "wrong_repeated_replica_norm": repeated_wrong_norm,
            "mixed_shard_and_replicated_norm": mixed_norm,
            "dtensor_returned_pre_norm": full_norm,
            "dtensor_local_gradient": parameter.grad.to_local().tolist(),
            "dtensor_full_gradient": full_gradient,
        }
        with (folder / f"rank-{rank}.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    finally:
        dist.destroy_process_group()


def run_distributed() -> dict[str, object]:
    """Actually run both ranks, or report backend absence; never fake a pass."""
    if not dist.is_available() or not dist.is_gloo_available():
        return {"status": "not_run", "reason": "Gloo backend is unavailable"}
    with tempfile.TemporaryDirectory(prefix="gradient-norm-") as directory:
        context = mp.spawn(_worker, args=(directory,), nprocs=2, join=False)
        deadline = time.monotonic() + 45.0
        try:
            while not context.join(timeout=0.2):
                if time.monotonic() >= deadline:
                    raise TimeoutError("local two-rank experiment exceeded 45 seconds")
            ranks = [
                json.loads((Path(directory) / f"rank-{rank}.json").read_text())
                for rank in range(2)
            ]
            for rank, result in enumerate(ranks):
                expected_local = (3 + rank) / (5 + 1e-6)
                checks = (
                    result["rank"] == rank,
                    math.isclose(result["scalar_all_reduce_norm"], 5.0),
                    math.isclose(result["wrong_repeated_replica_norm"], math.sqrt(50)),
                    math.isclose(result["mixed_shard_and_replicated_norm"], 13.0),
                    math.isclose(result["dtensor_returned_pre_norm"], 5.0),
                    math.isclose(result["dtensor_local_gradient"][0], expected_local),
                    len(result["dtensor_full_gradient"]) == 2,
                    all(
                        math.isclose(value, expected / (5 + 1e-6))
                        for value, expected in zip(
                            result["dtensor_full_gradient"], [3, 4], strict=True
                        )
                    ),
                )
                if not all(checks):
                    raise RuntimeError(f"rank {rank} failed distributed numeric checks")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2)
    return {
        "status": "passed",
        "backend": "gloo",
        "world_size": 2,
        "scope": "local CPU scalar AllReduce and DTensor; no FSDP-wrapped model/NCCL",
        "ranks": ranks,
    }
