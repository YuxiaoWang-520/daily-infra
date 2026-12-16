"""CLI verification script for Chapter 14 Section 04."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from answers import (
    EncoderAdmissionPlanner,
    GiB_BYTES,
    ServingTopologyConfig,
    TTFTTraceSample,
    VideoWorkloadSpec,
    diagnose_vlm_ttft_bottleneck,
    evaluate_media_budget,
    resolve_encoder_budget,
    simulate_p0_p1_cache_drift_recovery,
)


def build_demo_results() -> dict[str, object]:
    """Run all worked examples from the article and return structured outputs."""
    v32 = VideoWorkloadSpec(num_frames=32, height=1080, width=1920)
    v64 = VideoWorkloadSpec(num_frames=64, height=1080, width=1920)
    v128 = VideoWorkloadSpec(num_frames=128, height=1080, width=1920)

    cfg_cpu_norm_tp4 = ServingTopologyConfig(
        tensor_parallel_size=4,
        mm_device_do_normalize=False,
        enable_shm_tensor_arena=False,
    )
    cfg_uint8_arena_tp4 = ServingTopologyConfig(
        tensor_parallel_size=4,
        mm_device_do_normalize=True,
        enable_shm_tensor_arena=True,
    )
    cfg_nvdec_1g = ServingTopologyConfig(
        api_server_count=1,
        video_backend="pynvvideocodec",
        hw_decoders=2,
        max_decoder_width=3840,
        max_decoder_height=2160,
        mm_ipc_gpu_memory_gb=1.0,
        available_kv_cache_bytes=40 * GiB_BYTES,
    )
    cfg_nvdec_2g = ServingTopologyConfig(
        api_server_count=1,
        video_backend="pynvvideocodec",
        hw_decoders=2,
        max_decoder_width=3840,
        max_decoder_height=2160,
        mm_ipc_gpu_memory_gb=2.0,
        available_kv_cache_bytes=40 * GiB_BYTES,
    )
    cfg_multi_proc = ServingTopologyConfig(
        api_server_count=2,
        data_parallel_size=2,
        data_parallel_external_lb=False,
        mm_processor_cache_gb=4.0,
        mm_processor_cache_type="shm",
    )

    rep_32_baseline = evaluate_media_budget(v32, cfg_cpu_norm_tp4)
    rep_32_arena = evaluate_media_budget(v32, cfg_uint8_arena_tp4)
    rep_128_gate = evaluate_media_budget(v128, cfg_uint8_arena_tp4)
    rep_32_nvdec_1g = evaluate_media_budget(v32, cfg_nvdec_1g)
    rep_64_nvdec_1g = evaluate_media_budget(v64, cfg_nvdec_1g)
    rep_64_nvdec_2g = evaluate_media_budget(v64, cfg_nvdec_2g)
    rep_multi_proc = evaluate_media_budget(v32, cfg_multi_proc)

    # P0/P1 drift example: capacity = 100 MiB, items imgA(40), imgB(40), imgC(20)
    # P0 caches [imgA, imgB, imgC]; P1 evicted imgA and imgC after inserting imgD(60)
    drift_res = simulate_p0_p1_cache_drift_recovery(
        p0_initial_items=[("imgA", 40), ("imgB", 40), ("imgC", 20)],
        p1_initial_items=[("imgB", 40), ("imgD", 60)],
        capacity_bytes=100,
        request_items=[("imgA", 40), ("imgC", 20), ("imgB", 40)],
    )

    # Encoder budget & admission example
    enc_budget_raised = resolve_encoder_budget(
        max_num_batched_tokens=2048,
        encoder_cache_size=None,
        max_tokens_per_mm_item=4096,
        disable_chunked_mm_input=False,
    )
    planner = EncoderAdmissionPlanner(cache_size=4096)
    admit_r1_occ1 = planner.try_allocate("r1", "vid1", 2048, 4096)
    admit_r1_occ2 = planner.try_allocate("r1", "vid1", 2048, 4096)
    planner.release_occurrence("r1", "vid1")
    # vid1 still pinned by second occurrence, so r2 requesting 2500 must fail
    admit_r2_while_pinned = planner.try_allocate("r2", "vid2", 2500, 4096)
    planner.release_occurrence("r1", "vid1")
    admit_r2_after_last_free = planner.try_allocate("r2", "vid2", 2500, 4096)

    trace_cpu = TTFTTraceSample(
        fetch_decode_ms=420.0,
        processor_cache_ms=110.0,
        ipc_h2d_ms=35.0,
        scheduler_queue_ms=18.0,
        encoder_forward_ms=65.0,
        llm_prefill_ms=92.0,
    )
    diag_cpu = diagnose_vlm_ttft_bottleneck(trace_cpu)

    return {
        "media_32f_cpu_norm_tp4": asdict(rep_32_baseline),
        "media_32f_uint8_arena_tp4": asdict(rep_32_arena),
        "media_128f_decode_gate": asdict(rep_128_gate),
        "media_32f_nvdec_1g": asdict(rep_32_nvdec_1g),
        "media_64f_nvdec_1g": asdict(rep_64_nvdec_1g),
        "media_64f_nvdec_2g": asdict(rep_64_nvdec_2g),
        "media_multi_proc_fallback": asdict(rep_multi_proc),
        "p0_p1_drift_recovery": asdict(drift_res),
        "encoder_budget_raised": asdict(enc_budget_raised),
        "encoder_admission_multi_ref": {
            "admit_r1_occ1": admit_r1_occ1,
            "admit_r1_occ2": admit_r1_occ2,
            "admit_r2_while_pinned": admit_r2_while_pinned,
            "admit_r2_after_last_free": admit_r2_after_last_free,
            "final_free_slots": planner.num_free_slots,
        },
        "ttft_diagnosis_cpu_decode": asdict(diag_cpu),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 14.04 CPU simulations.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write results.json",
    )
    args = parser.parse_args()

    results = build_demo_results()
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    print(payload)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_file = args.output_dir / "results.json"
        out_file.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
