"""Unit tests for Chapter 14 Section 04 exercises and reference answers."""

from __future__ import annotations

import math
import unittest

import answers
import exercises


class TestVLMServingMediaAndOOM(unittest.TestCase):
    def test_media_decode_gate_and_ipc_arena(self) -> None:
        v32 = answers.VideoWorkloadSpec(num_frames=32, height=1080, width=1920)
        v128 = answers.VideoWorkloadSpec(num_frames=128, height=1080, width=1920)
        self.assertEqual(v32.raw_uint8_bytes, 199_065_600)
        self.assertEqual(v128.raw_uint8_bytes, 796_262_400)

        cfg_baseline = answers.ServingTopologyConfig(
            tensor_parallel_size=4,
            mm_device_do_normalize=False,
            enable_shm_tensor_arena=False,
        )
        cfg_opt = answers.ServingTopologyConfig(
            tensor_parallel_size=4,
            mm_device_do_normalize=True,
            enable_shm_tensor_arena=True,
        )

        rep_base = answers.evaluate_media_budget(v32, cfg_baseline)
        rep_opt = answers.evaluate_media_budget(v32, cfg_opt)
        rep_128 = answers.evaluate_media_budget(v128, cfg_opt)

        self.assertTrue(rep_base.decode_gate_passed)
        self.assertEqual(rep_base.ipc_payload_bytes, 398_131_200)
        self.assertEqual(rep_base.worker_transport_copies, 4)
        self.assertEqual(rep_base.total_ipc_traffic_bytes, 1_592_524_800)

        self.assertTrue(rep_opt.decode_gate_passed)
        self.assertEqual(rep_opt.ipc_payload_bytes, 199_065_600)
        self.assertEqual(rep_opt.worker_transport_copies, 1)
        self.assertEqual(rep_opt.total_ipc_traffic_bytes, 199_065_600)
        self.assertEqual(
            rep_base.total_ipc_traffic_bytes // rep_opt.total_ipc_traffic_bytes, 8
        )
        self.assertFalse(rep_128.decode_gate_passed)

    def test_nvdec_vram_reservation_and_3x_lease_boundary(self) -> None:
        v32 = answers.VideoWorkloadSpec(num_frames=32, height=1080, width=1920)
        v64 = answers.VideoWorkloadSpec(num_frames=64, height=1080, width=1920)
        cfg_1g = answers.ServingTopologyConfig(
            api_server_count=1,
            video_backend="pynvvideocodec",
            hw_decoders=2,
            max_decoder_width=3840,
            max_decoder_height=2160,
            mm_ipc_gpu_memory_gb=1.0,
            available_kv_cache_bytes=40 * answers.GiB_BYTES,
        )
        rep_32_1g = answers.evaluate_media_budget(v32, cfg_1g)
        self.assertEqual(rep_32_1g.nvdec_lease_bytes, 3 * v32.raw_uint8_bytes)
        self.assertTrue(rep_32_1g.nvdec_lease_fits)

        # 64 frames passes decode gate (398.13 MiB <= 682.67 MiB)
        # yet exceeds 1.0 GiB NVDEC pool under 3x lease (1,194.39 MiB > 1,024 MiB).
        rep_64_1g = answers.evaluate_media_budget(v64, cfg_1g)
        self.assertTrue(rep_64_1g.decode_gate_passed)
        self.assertEqual(rep_64_1g.nvdec_lease_bytes, 3 * v64.raw_uint8_bytes)
        self.assertFalse(rep_64_1g.nvdec_lease_fits)

        expected_reserved = (
            1 * answers.GiB_BYTES
            + 2 * answers.PYNVVC_DEFAULT_DECODER_BYTES
            + answers.PYNVVC_CUDA_CONTEXT_BYTES
        )
        self.assertEqual(rep_32_1g.frontend_vram_reserved_bytes, expected_reserved)
        self.assertEqual(
            rep_32_1g.remaining_kv_cache_bytes,
            40 * answers.GiB_BYTES - expected_reserved,
        )

        cfg_2g = answers.ServingTopologyConfig(
            api_server_count=1,
            video_backend="pynvvideocodec",
            hw_decoders=2,
            max_decoder_width=3840,
            max_decoder_height=2160,
            mm_ipc_gpu_memory_gb=2.0,
            available_kv_cache_bytes=40 * answers.GiB_BYTES,
        )
        rep_64_2g = answers.evaluate_media_budget(v64, cfg_2g)
        self.assertTrue(rep_64_2g.nvdec_lease_fits)

        # Two API servers split 1.0 GiB pool -> 512 MiB per process, so 32 frames fails.
        cfg_2api = answers.ServingTopologyConfig(
            api_server_count=2,
            video_backend="pynvvideocodec",
            hw_decoders=2,
            mm_ipc_gpu_memory_gb=1.0,
            available_kv_cache_bytes=40 * answers.GiB_BYTES,
        )
        rep_32_2api = answers.evaluate_media_budget(v32, cfg_2api)
        self.assertEqual(rep_32_2api.per_api_ipc_pool_bytes, 512 * answers.MiB_BYTES)
        self.assertFalse(rep_32_2api.nvdec_lease_fits)

        cfg_too_tight = answers.ServingTopologyConfig(
            api_server_count=2,
            video_backend="pynvvideocodec",
            mm_ipc_gpu_memory_gb=1.0,
            available_kv_cache_bytes=4 * answers.GiB_BYTES,
        )
        with self.assertRaises(ValueError):
            answers.evaluate_media_budget(v32, cfg_too_tight)

    def test_processor_cache_mode_resolution(self) -> None:
        v = answers.VideoWorkloadSpec(num_frames=8, height=512, width=512)
        cfg_multi = answers.ServingTopologyConfig(
            api_server_count=2,
            data_parallel_size=2,
            data_parallel_external_lb=False,
            mm_processor_cache_gb=4.0,
            mm_processor_cache_type="shm",
        )
        rep_multi = answers.evaluate_media_budget(v, cfg_multi)
        self.assertEqual(rep_multi.resolved_cache_mode, "processor_only")
        self.assertEqual(rep_multi.host_processor_cache_bytes, 16 * answers.GiB_BYTES)

        cfg_ext_lb = answers.ServingTopologyConfig(
            api_server_count=1,
            data_parallel_size=2,
            data_parallel_external_lb=True,
            mm_processor_cache_gb=4.0,
            mm_processor_cache_type="shm",
        )
        rep_ext = answers.evaluate_media_budget(v, cfg_ext_lb)
        self.assertEqual(rep_ext.resolved_cache_mode, "shm")
        self.assertEqual(rep_ext.host_processor_cache_bytes, 4 * answers.GiB_BYTES)

        # Disabled cache (0 GB) & disabled decode gate (0 B) + >128 MiB 8K surface
        v_8k = answers.VideoWorkloadSpec(num_frames=1, height=4320, width=7680)
        cfg_disabled = answers.ServingTopologyConfig(
            mm_processor_cache_gb=0.0,
            max_media_request_decode_bytes=0,
            enable_shm_tensor_arena=True,
            tensor_parallel_size=4,
            video_backend="pynvvideocodec",
            hw_decoders=1,
            max_decoder_width=7680,
            max_decoder_height=4320,
        )
        rep_disabled = answers.evaluate_media_budget(v_8k, cfg_disabled)
        self.assertTrue(rep_disabled.decode_gate_passed)
        self.assertEqual(rep_disabled.resolved_cache_mode, "disabled")
        self.assertEqual(rep_disabled.host_processor_cache_bytes, 0)
        # 7680*4320*3*2 = 199,065,600 > 128 MiB -> uses surface size + CUDA ctx
        self.assertEqual(
            rep_disabled.frontend_vram_reserved_bytes,
            7680 * 4320 * 3 * 2 + answers.PYNVVC_CUDA_CONTEXT_BYTES,
        )

    def test_p0_p1_cache_drift_single_retry_and_local_dedup(self) -> None:
        res = answers.simulate_p0_p1_cache_drift_recovery(
            p0_initial_items=[("imgA", 40), ("imgB", 40), ("imgC", 20)],
            p1_initial_items=[("imgB", 40), ("imgD", 60)],
            capacity_bytes=100,
            request_items=[("imgA", 40), ("imgC", 20), ("imgB", 40)],
        )
        self.assertEqual(res.initial_drifted_hashes, ("imgA", "imgC"))
        self.assertEqual(res.batched_retries, 1)
        self.assertTrue(res.batched_succeeded)
        self.assertFalse(res.single_miss_succeeded)

        # P0 walks modalities by group [imgX, imgX, vidY] while P1 sorts by prompt
        # position [imgX(payload), vidY(payload), imgX(None)]: vidY evicts imgX
        # before the second imgX(None), which recovers from request_payloads.
        cluster = answers.MirroredProcessorCacheCluster(capacity_bytes=100)
        outcome = cluster.send_request(
            [("imgX", 40), ("imgX", 40), ("vidY", 80)],
            p1_order=[0, 2, 1],
        )
        self.assertTrue(outcome.succeeded)
        self.assertEqual(outcome.local_dedup_recovered_hashes, ("imgX",))

        with self.assertRaises(ValueError):
            cluster.send_request([("a", 10), ("b", 10)], p1_order=[False, True])

    def test_encoder_budget_and_multi_ref_admission(self) -> None:
        with self.assertRaises(ValueError):
            answers.resolve_encoder_budget(
                max_num_batched_tokens=2048,
                encoder_cache_size=None,
                max_tokens_per_mm_item=4096,
                disable_chunked_mm_input=True,
            )

        spec = answers.resolve_encoder_budget(
            max_num_batched_tokens=2048,
            encoder_cache_size=None,
            max_tokens_per_mm_item=4096,
            disable_chunked_mm_input=False,
        )
        self.assertEqual(spec.encoder_compute_budget, 4096)
        self.assertEqual(spec.encoder_cache_size, 4096)
        self.assertTrue(spec.raised_cache_size)

        planner = answers.EncoderAdmissionPlanner(cache_size=4096)
        self.assertTrue(planner.try_allocate("r1", "vid1", 2048, 4096))
        self.assertTrue(planner.try_allocate("r1", "vid1", 2048, 4096))
        planner.release_occurrence("r1", "vid1")
        # Still referenced once by r1 -> cannot evict
        self.assertFalse(planner.try_allocate("r2", "vid2", 2500, 4096))
        planner.release_occurrence("r1", "vid1")
        # Last reference released -> vid1 becomes freeable and is evicted for vid2
        self.assertTrue(planner.try_allocate("r2", "vid2", 2500, 4096))
        self.assertEqual(planner.num_free_slots, 1596)

        # Scheduled embeds constraint + reviving a freeable entry via check_and_pin
        self.assertFalse(
            planner.try_allocate("r3", "vid3", 1000, 4096, scheduled_embeds=3100)
        )
        planner.release_occurrence("r2", "vid2")
        self.assertEqual(planner.num_freeable_slots, 4096)
        self.assertTrue(planner.try_allocate("r4", "vid2", 2500, 4096))
        self.assertEqual(planner.num_freeable_slots, 1596)
        with self.assertRaises(ValueError):
            planner.try_allocate("r4", "vid2", 1024, 4096)

    def test_ttft_diagnosis_and_invalid_inputs_parity(self) -> None:
        trace = answers.TTFTTraceSample(
            fetch_decode_ms=420.0,
            processor_cache_ms=110.0,
            ipc_h2d_ms=35.0,
            scheduler_queue_ms=18.0,
            encoder_forward_ms=65.0,
            llm_prefill_ms=92.0,
        )
        diag = answers.diagnose_vlm_ttft_bottleneck(trace)
        self.assertEqual(diag.dominant_stage, "fetch_decode")
        self.assertEqual(diag.secondary_stage, "processor_cache")
        self.assertAlmostEqual(diag.total_ttft_ms, 740.0, places=3)

        zero_trace = answers.TTFTTraceSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            answers.diagnose_vlm_ttft_bottleneck(zero_trace)

        for mod in (exercises, answers):
            with self.assertRaises(ValueError):
                mod.VideoWorkloadSpec(num_frames=True, height=1080, width=1920)
            with self.assertRaises(ValueError):
                mod.ServingTopologyConfig(mm_processor_cache_gb=math.nan)
            with self.assertRaises(ValueError):
                mod.ServingTopologyConfig(
                    max_decoder_width=1920, max_decoder_height=None
                )
            with self.assertRaises(ValueError):
                mod.TTFTTraceSample(math.inf, 1.0, 1.0, 1.0, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
