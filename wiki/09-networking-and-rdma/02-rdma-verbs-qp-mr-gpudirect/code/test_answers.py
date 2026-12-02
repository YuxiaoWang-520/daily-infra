"""Unit tests for Section 09.02 reference implementations and CLI runner."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import answers
import exercises
import run_answers


class TestExercise1VerbsSimulator(unittest.TestCase):
    """Tests for RDMA Verbs PD/MR/QP/CQ state machine and data-path semantics."""

    def _setup_connected_pair(
        self,
        *,
        mem_kind_src: answers.MemoryKind = answers.MemoryKind.GPU_HBM_DMABUF,
        mem_kind_dst: answers.MemoryKind = answers.MemoryKind.GPU_HBM_DMABUF,
        max_send_wr: int = 8,
        max_recv_wr: int = 8,
        access_src: answers.AccessFlag = (
            answers.AccessFlag.LOCAL_WRITE
            | answers.AccessFlag.REMOTE_WRITE
            | answers.AccessFlag.REMOTE_READ
        ),
        access_dst: answers.AccessFlag = (
            answers.AccessFlag.LOCAL_WRITE
            | answers.AccessFlag.REMOTE_WRITE
            | answers.AccessFlag.REMOTE_READ
        ),
    ) -> tuple[
        answers.VerbsFabricSimulator,
        int,
        int,
        int,
        int,
        int,
        int,
        answers.MemoryRegionHandle,
        answers.MemoryRegionHandle,
    ]:
        sim = answers.VerbsFabricSimulator()
        sim.add_node("n0")
        sim.add_node("n1")
        pd0 = sim.alloc_pd("n0")
        pd1 = sim.alloc_pd("n1")
        cq0 = sim.create_cq("n0")
        cq1 = sim.create_cq("n1")
        sim.alloc_buffer("n0", base_addr=0x10000, size=8192, memory_kind=mem_kind_src)
        sim.alloc_buffer("n1", base_addr=0x20000, size=8192, memory_kind=mem_kind_dst)
        mr0 = sim.reg_mr("n0", pd0, addr=0x10000, length=8192, access=access_src)
        mr1 = sim.reg_mr("n1", pd1, addr=0x20000, length=8192, access=access_dst)
        qp0 = sim.create_qp(
            "n0", pd_id=pd0, send_cq_id=cq0, recv_cq_id=cq0, max_send_wr=max_send_wr
        )
        qp1 = sim.create_qp(
            "n1", pd_id=pd1, send_cq_id=cq1, recv_cq_id=cq1, max_recv_wr=max_recv_wr
        )
        sim.modify_qp_to_init("n0", qp0)
        sim.modify_qp_to_init("n1", qp1)
        sim.modify_qp_to_rtr("n0", qp0, peer_node_id="n1", peer_qp_num=qp1)
        sim.modify_qp_to_rtr("n1", qp1, peer_node_id="n0", peer_qp_num=qp0)
        sim.modify_qp_to_rts("n0", qp0)
        sim.modify_qp_to_rts("n1", qp1)
        return sim, pd0, pd1, cq0, cq1, qp0, qp1, mr0, mr1

    def test_qp_state_machine_psn_and_peer_symmetry(self) -> None:
        sim = answers.VerbsFabricSimulator()
        sim.add_node("n0")
        sim.add_node("n1")
        pd0 = sim.alloc_pd("n0")
        pd1 = sim.alloc_pd("n1")
        cq0 = sim.create_cq("n0")
        cq1 = sim.create_cq("n1")
        qp0 = sim.create_qp("n0", pd_id=pd0, send_cq_id=cq0, recv_cq_id=cq0)
        qp1 = sim.create_qp("n1", pd_id=pd1, send_cq_id=cq1, recv_cq_id=cq1)
        qp2 = sim.create_qp("n1", pd_id=pd1, send_cq_id=cq1, recv_cq_id=cq1)
        self.assertEqual(sim.qp_state("n0", qp0), answers.QpState.RESET)

        with self.assertRaises(answers.VerbsError):
            sim.modify_qp_to_rtr("n0", qp0, peer_node_id="n1", peer_qp_num=qp1)
        with self.assertRaises(answers.VerbsError):
            sim.modify_qp_to_rts("n0", qp0)
        with self.assertRaises(answers.VerbsError):
            sim.post_recv("n0", qp0, answers.RecvWorkRequest(wr_id=1))
        with self.assertRaises(answers.VerbsError):
            sim.post_send(
                "n0",
                qp0,
                answers.SendWorkRequest(
                    wr_id=2, opcode=answers.WrOpcode.SEND, sge=None
                ),
            )

        # INIT allows post_recv, rejects out-of-range 24-bit rq_psn.
        sim.modify_qp_to_init("n0", qp0)
        sim.post_recv("n0", qp0, answers.RecvWorkRequest(wr_id=1))
        with self.assertRaises(ValueError):
            sim.modify_qp_to_rtr(
                "n0", qp0, peer_node_id="n1", peer_qp_num=qp1, rq_psn=0x1_000_000
            )
        with self.assertRaises(ValueError):
            sim.modify_qp_to_rtr(
                "n0", qp0, peer_node_id="n1", peer_qp_num=qp1, rq_psn=-1
            )

        sim.modify_qp_to_rtr("n0", qp0, peer_node_id="n1", peer_qp_num=qp1)
        with self.assertRaises(ValueError):
            sim.modify_qp_to_rts("n0", qp0, sq_psn=0x1_000_000)
        sim.modify_qp_to_rts("n0", qp0)

        # Asymmetric peer wiring (qp1 points to qp2 instead of qp0) fails on step_qp.
        sim.modify_qp_to_init("n1", qp1)
        sim.modify_qp_to_rtr("n1", qp1, peer_node_id="n1", peer_qp_num=qp2)
        sim.modify_qp_to_rts("n1", qp1)
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(wr_id=3, opcode=answers.WrOpcode.SEND, sge=None),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(
            sim.poll_cq("n0", cq0)[0].status, answers.WcStatus.RNR_RETRY_EXC_ERR
        )
        self.assertEqual(sim.qp_state("n0", qp0), answers.QpState.ERR)

    def test_sge_and_mr_flag_validation(self) -> None:
        with self.assertRaises(ValueError):
            answers.ScatterGatherEntry(addr=0x1000, length=-1, lkey=1)
        with self.assertRaises(ValueError):
            answers.ScatterGatherEntry(addr=-4, length=16, lkey=1)
        with self.assertRaises(ValueError):
            exercises.ScatterGatherEntry(addr=0x1000, length=-8, lkey=1)
        with self.assertRaises(ValueError):
            exercises.ScatterGatherEntry(addr=-1, length=8, lkey=1)

        # VerbsFabricSimulator rejects non-finite registration costs.
        with self.assertRaises(ValueError):
            answers.VerbsFabricSimulator(mr_miss_cost_us=float("nan"))
        with self.assertRaises(ValueError):
            answers.VerbsFabricSimulator(mr_hit_cost_us=float("inf"))

        # ibv_reg_mr(3): REMOTE_WRITE without LOCAL_WRITE must be rejected.
        sim = answers.VerbsFabricSimulator()
        sim.add_node("n0")
        pd0 = sim.alloc_pd("n0")
        sim.alloc_buffer(
            "n0",
            base_addr=0x10000,
            size=4096,
            memory_kind=answers.MemoryKind.HOST_DRAM,
        )
        with self.assertRaises(answers.VerbsError):
            sim.reg_mr(
                "n0",
                pd0,
                addr=0x10000,
                length=4096,
                access=answers.AccessFlag.REMOTE_WRITE,
            )

    def test_mr_cache_hit_refcount_and_pd_isolation(self) -> None:
        sim = answers.VerbsFabricSimulator(
            page_size=4096, mr_miss_cost_us=50.0, mr_hit_cost_us=0.5
        )
        sim.add_node("n0")
        pd_a = sim.alloc_pd("n0")
        pd_b = sim.alloc_pd("n0")
        sim.alloc_buffer(
            "n0",
            base_addr=0x40000,
            size=16384,
            memory_kind=answers.MemoryKind.HOST_DRAM,
        )

        flags = answers.AccessFlag.LOCAL_WRITE | answers.AccessFlag.REMOTE_WRITE
        h1 = sim.reg_mr("n0", pd_a, addr=0x40000, length=16384, access=flags)
        self.assertFalse(h1.cache_hit)

        h2 = sim.reg_mr(
            "n0",
            pd_a,
            addr=0x41080,
            length=100,
            access=answers.AccessFlag.LOCAL_WRITE,
        )
        self.assertTrue(h2.cache_hit)
        self.assertEqual(h2.lkey, h1.lkey)
        self.assertEqual(h2.rkey, h1.rkey)

        h_b = sim.reg_mr("n0", pd_b, addr=0x40000, length=4096, access=flags)
        self.assertFalse(h_b.cache_hit)
        self.assertNotEqual(h_b.lkey, h1.lkey)

        stats = sim.mr_cache_stats("n0")
        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.misses, 2)
        self.assertEqual(stats.active_entries, 2)
        self.assertAlmostEqual(stats.total_reg_cost_us, 100.5)

        self.assertFalse(sim.dereg_mr(h2))
        self.assertEqual(sim.mr_cache_stats("n0").active_entries, 2)
        self.assertTrue(sim.dereg_mr(h1))
        self.assertEqual(sim.mr_cache_stats("n0").active_entries, 1)
        self.assertEqual(sim.mr_cache_stats("n0").deregistrations, 1)

    def test_two_sided_send_recv_length_rnr_and_rx_prot_errors(self) -> None:
        sim, _pd0, _pd1, cq0, cq1, qp0, qp1, mr0, mr1 = self._setup_connected_pair()
        msg = b"two-sided-hello-rdma"
        sim.write_memory("n0", 0x10000, msg)

        sim.post_recv(
            "n1",
            qp1,
            answers.RecvWorkRequest(
                wr_id=10,
                sge=answers.ScatterGatherEntry(addr=0x20000, length=64, lkey=mr1.lkey),
            ),
        )
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=11,
                opcode=answers.WrOpcode.SEND,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=len(msg), lkey=mr0.lkey
                ),
            ),
        )
        self.assertTrue(sim.step_qp("n0", qp0))
        self.assertEqual(sim.read_memory("n1", 0x20000, len(msg)), msg)
        cqe0 = sim.poll_cq("n0", cq0)
        cqe1 = sim.poll_cq("n1", cq1)
        self.assertEqual(cqe0[0].status, answers.WcStatus.SUCCESS)
        self.assertEqual(cqe0[0].opcode, answers.WcOpcode.SEND)
        self.assertEqual(cqe1[0].opcode, answers.WcOpcode.RECV)
        self.assertEqual(cqe1[0].byte_len, len(msg))

        # SEND with empty RQ -> RNR_RETRY_EXC_ERR.
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=12,
                opcode=answers.WrOpcode.SEND,
                sge=answers.ScatterGatherEntry(addr=0x10000, length=8, lkey=mr0.lkey),
            ),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(
            sim.poll_cq("n0", cq0)[0].status, answers.WcStatus.RNR_RETRY_EXC_ERR
        )

        # SEND with receiver buffer too small -> LOC_LEN_ERR.
        sim_len, _p0, _p1, _c0, cq1_l, qp0_l, qp1_l, mr0_l, mr1_l = (
            self._setup_connected_pair()
        )
        sim_len.post_recv(
            "n1",
            qp1_l,
            answers.RecvWorkRequest(
                wr_id=13,
                sge=answers.ScatterGatherEntry(addr=0x20100, length=4, lkey=mr1_l.lkey),
            ),
        )
        sim_len.post_send(
            "n0",
            qp0_l,
            answers.SendWorkRequest(
                wr_id=14,
                opcode=answers.WrOpcode.SEND,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=len(msg), lkey=mr0_l.lkey
                ),
            ),
        )
        sim_len.step_qp("n0", qp0_l)
        self.assertEqual(
            sim_len.poll_cq("n1", cq1_l)[0].status, answers.WcStatus.LOC_LEN_ERR
        )
        self.assertEqual(sim_len.qp_state("n1", qp1_l), answers.QpState.ERR)
        self.assertEqual(sim_len.qp_state("n0", qp0_l), answers.QpState.ERR)

        # SEND into receiver MR lacking LOCAL_WRITE -> receiver LOC_PROT_ERR.
        sim_rxp, _p0, _p1, cq0_rp, cq1_rp, qp0_rp, qp1_rp, mr0_rp, mr1_rp = (
            self._setup_connected_pair(access_dst=answers.AccessFlag(0))
        )
        sim_rxp.post_recv(
            "n1",
            qp1_rp,
            answers.RecvWorkRequest(
                wr_id=15,
                sge=answers.ScatterGatherEntry(
                    addr=0x20000, length=32, lkey=mr1_rp.lkey
                ),
            ),
        )
        sim_rxp.post_send(
            "n0",
            qp0_rp,
            answers.SendWorkRequest(
                wr_id=16,
                opcode=answers.WrOpcode.SEND,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_rp.lkey
                ),
            ),
        )
        sim_rxp.step_qp("n0", qp0_rp)
        self.assertEqual(
            sim_rxp.poll_cq("n1", cq1_rp)[0].status, answers.WcStatus.LOC_PROT_ERR
        )
        self.assertEqual(
            sim_rxp.poll_cq("n0", cq0_rp)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )

    def test_one_sided_rdma_write_is_silent_on_receiver(self) -> None:
        sim, _pd0, _pd1, cq0, cq1, qp0, _qp1, mr0, mr1 = self._setup_connected_pair()
        payload = b"silent-one-sided-write"
        sim.write_memory("n0", 0x10040, payload)

        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=20,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x10040, length=len(payload), lkey=mr0.lkey
                ),
                remote_addr=0x20080,
                rkey=mr1.rkey,
            ),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(sim.read_memory("n1", 0x20080, len(payload)), payload)
        self.assertEqual(sim.poll_cq("n0", cq0)[0].opcode, answers.WcOpcode.RDMA_WRITE)
        self.assertEqual(sim.poll_cq("n1", cq1), [])

    def test_nccl_rdma_write_with_imm_zero_byte_recv_and_gpu_p2p(self) -> None:
        sim, _pd0, _pd1, cq0, cq1, qp0, qp1, mr0, mr1 = self._setup_connected_pair()
        payload = b"NCCL_GDR_CHUNK" * 32
        sim.write_memory("n0", 0x10000, payload)

        sim.post_recv("n1", qp1, answers.RecvWorkRequest(wr_id=30, sge=None))
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=31,
                opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=len(payload), lkey=mr0.lkey
                ),
                remote_addr=0x20800,
                rkey=mr1.rkey,
                imm_data=len(payload),
            ),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(sim.read_memory("n1", 0x20800, len(payload)), payload)
        rx_cqe = sim.poll_cq("n1", cq1)[0]
        self.assertEqual(rx_cqe.opcode, answers.WcOpcode.RECV_RDMA_WITH_IMM)
        self.assertEqual(rx_cqe.imm_data, len(payload))
        self.assertEqual(rx_cqe.byte_len, len(payload))
        self.assertEqual(sim.dma_counters("n0"), (0, len(payload)))
        self.assertEqual(sim.dma_counters("n1"), (0, len(payload)))
        self.assertEqual(sim.poll_cq("n0", cq0)[0].status, answers.WcStatus.SUCCESS)

    def test_rdma_read_success_local_write_and_remote_errors(self) -> None:
        sim, _pd0, _pd1, cq0, cq1, qp0, _qp1, mr0, mr1 = self._setup_connected_pair()
        secret = b"REMOTE_TENSOR_SLICE_1234"
        sim.write_memory("n1", 0x20200, secret)

        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=40,
                opcode=answers.WrOpcode.RDMA_READ,
                sge=answers.ScatterGatherEntry(
                    addr=0x10200, length=len(secret), lkey=mr0.lkey
                ),
                remote_addr=0x20200,
                rkey=mr1.rkey,
            ),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(sim.read_memory("n0", 0x10200, len(secret)), secret)
        self.assertEqual(sim.poll_cq("n0", cq0)[0].opcode, answers.WcOpcode.RDMA_READ)
        self.assertEqual(sim.poll_cq("n1", cq1), [])

        # RDMA_READ into local MR without LOCAL_WRITE -> LOC_PROT_ERR.
        sim2, _p0, _p1, cq0_2, _cq1_2, qp0_2, _qp1_2, mr0_2, mr1_2 = (
            self._setup_connected_pair(access_src=answers.AccessFlag(0))
        )
        sim2.post_send(
            "n0",
            qp0_2,
            answers.SendWorkRequest(
                wr_id=41,
                opcode=answers.WrOpcode.RDMA_READ,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_2.lkey
                ),
                remote_addr=0x20000,
                rkey=mr1_2.rkey,
            ),
        )
        sim2.step_qp("n0", qp0_2)
        self.assertEqual(
            sim2.poll_cq("n0", cq0_2)[0].status, answers.WcStatus.LOC_PROT_ERR
        )

        # RDMA_READ out-of-bounds -> REM_ACCESS_ERR and both QPs enter ERR.
        sim3, _p0, _p1, cq0_3, _cq1_3, qp0_3, qp1_3, mr0_3, mr1_3 = (
            self._setup_connected_pair()
        )
        sim3.post_send(
            "n0",
            qp0_3,
            answers.SendWorkRequest(
                wr_id=42,
                opcode=answers.WrOpcode.RDMA_READ,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=256, lkey=mr0_3.lkey
                ),
                remote_addr=0x21F80,  # 128 B before end -> 256 B OOB
                rkey=mr1_3.rkey,
            ),
        )
        sim3.step_qp("n0", qp0_3)
        self.assertEqual(
            sim3.poll_cq("n0", cq0_3)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )
        self.assertEqual(sim3.qp_state("n0", qp0_3), answers.QpState.ERR)
        self.assertEqual(sim3.qp_state("n1", qp1_3), answers.QpState.ERR)

        # RDMA_READ with bad rkey -> REM_ACCESS_ERR and both QPs enter ERR.
        sim4, _p0, _p1, cq0_4, _cq1_4, qp0_4, qp1_4, mr0_4, mr1_4 = (
            self._setup_connected_pair()
        )
        sim4.post_send(
            "n0",
            qp0_4,
            answers.SendWorkRequest(
                wr_id=43,
                opcode=answers.WrOpcode.RDMA_READ,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_4.lkey
                ),
                remote_addr=0x20000,
                rkey=mr1_4.rkey ^ 0xFF,
            ),
        )
        sim4.step_qp("n0", qp0_4)
        self.assertEqual(
            sim4.poll_cq("n0", cq0_4)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )
        self.assertEqual(sim4.qp_state("n0", qp0_4), answers.QpState.ERR)
        self.assertEqual(sim4.qp_state("n1", qp1_4), answers.QpState.ERR)

    def test_failure_modes_rkey_pd_bounds_rnr_and_unsignaled_sq(self) -> None:
        # 1. Wrong rkey leaves remote untouched, transitions BOTH QPs -> ERR,
        # and clears any subsequent queued Send WRs.
        sim, _pd0, _pd1, cq0, _cq1, qp0, qp1, mr0, mr1 = self._setup_connected_pair()
        sim.write_memory("n1", 0x20000, b"KEEP")
        sim.post_recv("n1", qp1, answers.RecvWorkRequest(wr_id=50, sge=None))
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=51,
                opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
                sge=answers.ScatterGatherEntry(addr=0x10000, length=4, lkey=mr0.lkey),
                remote_addr=0x20000,
                rkey=mr1.rkey + 1,
                imm_data=4,
            ),
        )
        sim.post_send(
            "n0",
            qp0,
            answers.SendWorkRequest(
                wr_id=52,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(addr=0x10000, length=4, lkey=mr0.lkey),
                remote_addr=0x20000,
                rkey=mr1.rkey,
            ),
        )
        sim.step_qp("n0", qp0)
        self.assertEqual(
            sim.poll_cq("n0", cq0)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )
        self.assertEqual(sim.read_memory("n1", 0x20000, 4), b"KEEP")
        self.assertEqual(sim.qp_state("n0", qp0), answers.QpState.ERR)
        self.assertEqual(sim.qp_state("n1", qp1), answers.QpState.ERR)
        self.assertFalse(sim.step_qp("n0", qp0))  # send_queue cleared on failure

        # 2. PD mismatch on remote MR -> REM_ACCESS_ERR.
        sim2, _p0, _p1, cq0_2, _cq1_2, qp0_2, qp1_2, mr0_2, _mr1_2 = (
            self._setup_connected_pair()
        )
        other_pd = sim2.alloc_pd("n1")
        mr_other_pd = sim2.reg_mr(
            "n1",
            other_pd,
            addr=0x20000,
            length=4096,
            access=answers.AccessFlag.REMOTE_WRITE | answers.AccessFlag.LOCAL_WRITE,
        )
        sim2.post_send(
            "n0",
            qp0_2,
            answers.SendWorkRequest(
                wr_id=53,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_2.lkey
                ),
                remote_addr=0x20000,
                rkey=mr_other_pd.rkey,
            ),
        )
        sim2.step_qp("n0", qp0_2)
        self.assertEqual(
            sim2.poll_cq("n0", cq0_2)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )
        self.assertEqual(sim2.qp_state("n1", qp1_2), answers.QpState.ERR)

        # 3. Missing REMOTE_WRITE flag on remote MR -> REM_ACCESS_ERR.
        sim_ro, _p0, _p1, cq0_ro, _cq1_ro, qp0_ro, _qp1_ro, mr0_ro, mr1_ro = (
            self._setup_connected_pair(access_dst=answers.AccessFlag.LOCAL_WRITE)
        )
        sim_ro.post_send(
            "n0",
            qp0_ro,
            answers.SendWorkRequest(
                wr_id=54,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_ro.lkey
                ),
                remote_addr=0x20000,
                rkey=mr1_ro.rkey,
            ),
        )
        sim_ro.step_qp("n0", qp0_ro)
        self.assertEqual(
            sim_ro.poll_cq("n0", cq0_ro)[0].status, answers.WcStatus.REM_ACCESS_ERR
        )

        # 4. Unposted RQ on RDMA_WRITE_WITH_IMM -> RNR_RETRY_EXC_ERR.
        sim_rnr, _p0, _p1, cq0_rnr, _cq1_rnr, qp0_rnr, _qp1_rnr, mr0_rnr, mr1_rnr = (
            self._setup_connected_pair()
        )
        sim_rnr.post_send(
            "n0",
            qp0_rnr,
            answers.SendWorkRequest(
                wr_id=55,
                opcode=answers.WrOpcode.RDMA_WRITE_WITH_IMM,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_rnr.lkey
                ),
                remote_addr=0x20000,
                rkey=mr1_rnr.rkey,
                imm_data=16,
            ),
        )
        sim_rnr.step_qp("n0", qp0_rnr)
        self.assertEqual(
            sim_rnr.poll_cq("n0", cq0_rnr)[0].status, answers.WcStatus.RNR_RETRY_EXC_ERR
        )

        # 5. Unsignaled SQ exhaustion explicitly raises VerbsError; signaled drains.
        sim3, _p0, _p1, cq0_3, _cq1_3, qp0_3, _qp1_3, mr0_3, mr1_3 = (
            self._setup_connected_pair(max_send_wr=2)
        )
        for i in range(2):
            sim3.post_send(
                "n0",
                qp0_3,
                answers.SendWorkRequest(
                    wr_id=60 + i,
                    opcode=answers.WrOpcode.RDMA_WRITE,
                    sge=answers.ScatterGatherEntry(
                        addr=0x10000, length=16, lkey=mr0_3.lkey
                    ),
                    signaled=False,
                    remote_addr=0x20000,
                    rkey=mr1_3.rkey,
                ),
            )
            sim3.step_qp("n0", qp0_3)
        with self.assertRaises(answers.VerbsError):
            sim3.post_send(
                "n0",
                qp0_3,
                answers.SendWorkRequest(
                    wr_id=62,
                    opcode=answers.WrOpcode.RDMA_WRITE,
                    sge=answers.ScatterGatherEntry(
                        addr=0x10000, length=16, lkey=mr0_3.lkey
                    ),
                    signaled=False,
                    remote_addr=0x20000,
                    rkey=mr1_3.rkey,
                ),
            )

        # With max_send_wr=3, 2 unsignaled + 1 signaled drains all 3 slots cleanly.
        sim4, _p0, _p1, cq0_4, _cq1_4, qp0_4, _qp1_4, mr0_4, mr1_4 = (
            self._setup_connected_pair(max_send_wr=3)
        )
        for i in range(2):
            sim4.post_send(
                "n0",
                qp0_4,
                answers.SendWorkRequest(
                    wr_id=70 + i,
                    opcode=answers.WrOpcode.RDMA_WRITE,
                    sge=answers.ScatterGatherEntry(
                        addr=0x10000, length=16, lkey=mr0_4.lkey
                    ),
                    signaled=False,
                    remote_addr=0x20000,
                    rkey=mr1_4.rkey,
                ),
            )
            sim4.step_qp("n0", qp0_4)
        sim4.post_send(
            "n0",
            qp0_4,
            answers.SendWorkRequest(
                wr_id=72,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_4.lkey
                ),
                signaled=True,
                remote_addr=0x20000,
                rkey=mr1_4.rkey,
            ),
        )
        sim4.step_qp("n0", qp0_4)
        self.assertEqual(len(sim4.poll_cq("n0", cq0_4)), 1)
        sim4.post_send(
            "n0",
            qp0_4,
            answers.SendWorkRequest(
                wr_id=73,
                opcode=answers.WrOpcode.RDMA_WRITE,
                sge=answers.ScatterGatherEntry(
                    addr=0x10000, length=16, lkey=mr0_4.lkey
                ),
                signaled=True,
                remote_addr=0x20000,
                rkey=mr1_4.rkey,
            ),
        )
        self.assertTrue(sim4.step_qp("n0", qp0_4))


class TestExercise2LedgerFramingAndMultiQp(unittest.TestCase):
    """Tests for wire framing math, copy/bandwidth ledger, and multi-QP trade-offs."""

    def test_rocev2_and_ib_exact_framing_bytes(self) -> None:
        # 1-packet 4096 B RoCEv2 IPv4:
        # L2 = 14(Eth)+20(IPv4)+8(UDP)+12(BTH)+16(RETH)+4(ImmDt)+4(ICRC)+4(FCS) = 82 B.
        # L1 extra = 20 B (8 Preamble/SFD + 12 IFG) -> total L1 wire = 4198 B.
        r_4k = answers.compute_wire_framing(
            4096,
            protocol=answers.WireProtocol.ROCEV2_IPV4,
            pmtu_bytes=4096,
            link_gbps=400.0,
        )
        self.assertEqual(r_4k.packet_count, 1)
        self.assertEqual(r_4k.padding_bytes, 0)
        self.assertEqual(r_4k.l2_overhead_bytes, 82)
        self.assertEqual(r_4k.l1_overhead_bytes, 20)
        self.assertEqual(r_4k.total_l1_wire_bytes, 4198)

        r_pad = answers.compute_wire_framing(
            5, protocol=answers.WireProtocol.ROCEV2_IPV4, pmtu_bytes=4096
        )
        self.assertEqual(r_pad.padding_bytes, 3)

        # Exact multi-packet 16 MiB total L1 wire bytes:
        # MTU=4096 -> 4096 pkts * 82 B + 20 B (RETH+ImmDt) = 335892 B overhead.
        # MTU=1024 -> 16384 pkts * 82 B + 20 B = 1343508 B overhead.
        r_16m_4k = answers.compute_wire_framing(
            16 * 1024 * 1024, protocol=answers.WireProtocol.ROCEV2_IPV4, pmtu_bytes=4096
        )
        r_16m_1k = answers.compute_wire_framing(
            16 * 1024 * 1024, protocol=answers.WireProtocol.ROCEV2_IPV4, pmtu_bytes=1024
        )
        self.assertEqual(r_16m_4k.packet_count, 4096)
        self.assertEqual(r_16m_4k.total_l1_wire_bytes, 16 * 1024 * 1024 + 335_892)
        self.assertEqual(r_16m_1k.packet_count, 16384)
        self.assertEqual(r_16m_1k.total_l1_wire_bytes, 16 * 1024 * 1024 + 1_343_508)
        self.assertGreater(r_16m_4k.l1_wire_efficiency, 0.98)
        self.assertLess(r_16m_1k.l1_wire_efficiency, 0.93)

        r_ib = answers.compute_wire_framing(
            16 * 1024 * 1024,
            protocol=answers.WireProtocol.INFINIBAND_LOCAL,
            pmtu_bytes=4096,
        )
        r_v6 = answers.compute_wire_framing(
            16 * 1024 * 1024, protocol=answers.WireProtocol.ROCEV2_IPV6, pmtu_bytes=4096
        )
        self.assertEqual(r_ib.total_l1_wire_bytes, 16 * 1024 * 1024 + 4096 * 26 + 20)
        self.assertEqual(r_v6.total_l1_wire_bytes, 16 * 1024 * 1024 + 4096 * 102 + 20)
        self.assertGreater(r_ib.l1_wire_efficiency, r_16m_4k.l1_wire_efficiency)
        self.assertGreater(r_16m_4k.l1_wire_efficiency, r_v6.l1_wire_efficiency)

        r_vlan = answers.compute_wire_framing(
            4096,
            protocol=answers.WireProtocol.ROCEV2_IPV4,
            pmtu_bytes=4096,
            include_vlan=True,
        )
        self.assertEqual(r_vlan.total_l1_wire_bytes, r_4k.total_l1_wire_bytes + 4)

    def test_datapath_ordering_and_copy_accounting(self) -> None:
        profile = answers.HardwareProfile(
            link_gbps=400.0,
            pcie_effective_gbytes_per_s=52.0,
            host_dram_copy_gbytes_per_s_per_core=18.0,
        )
        for msg_bytes in (4096, 1024 * 1024, 64 * 1024 * 1024):
            tcp = answers.evaluate_data_path(
                answers.TransportPath.TCP_IP_SOCKET, msg_bytes, profile
            )
            bounce = answers.evaluate_data_path(
                answers.TransportPath.HOST_BOUNCE_RDMA, msg_bytes, profile
            )
            gdr = answers.evaluate_data_path(
                answers.TransportPath.GPUDIRECT_RDMA, msg_bytes, profile
            )

            self.assertEqual(gdr.host_dram_payload_bytes_end_to_end, 0)
            self.assertEqual(gdr.cpu_mem_copies_end_to_end, 0)
            self.assertEqual(gdr.syscalls_and_irqs_per_msg, 0)
            self.assertEqual(bounce.host_dram_payload_bytes_end_to_end, 4 * msg_bytes)
            self.assertEqual(tcp.host_dram_payload_bytes_end_to_end, 8 * msg_bytes)
            self.assertGreater(tcp.syscalls_and_irqs_per_msg, 0)
            self.assertGreater(tcp.estimated_cpu_cores_for_line_rate, 30.0)

            self.assertLess(gdr.estimated_latency_us, bounce.estimated_latency_us)
            self.assertLess(bounce.estimated_latency_us, tcp.estimated_latency_us)
            self.assertGreater(
                gdr.estimated_goodput_gbps, bounce.estimated_goodput_gbps
            )
            self.assertGreater(
                bounce.estimated_goodput_gbps, tcp.estimated_goodput_gbps
            )

    def test_multi_qp_sweet_spot_split_penalty_and_divmod_non_divisible(self) -> None:
        q1 = answers.analyze_multi_qp_tradeoff(
            4 * 1024 * 1024, 1, split_data_on_qps=False
        )
        q4 = answers.analyze_multi_qp_tradeoff(
            4 * 1024 * 1024, 4, split_data_on_qps=False
        )
        q64 = answers.analyze_multi_qp_tradeoff(
            4 * 1024 * 1024, 64, split_data_on_qps=False
        )
        self.assertEqual(q4.qpc_cache_miss_rate, 0.0)
        self.assertGreater(q4.effective_goodput_gbps, q1.effective_goodput_gbps)
        self.assertGreater(q64.qpc_cache_miss_rate, 0.9)
        self.assertLess(q64.effective_goodput_gbps, q4.effective_goodput_gbps)

        small_nosplit = answers.analyze_multi_qp_tradeoff(
            4096, 4, split_data_on_qps=False
        )
        small_split = answers.analyze_multi_qp_tradeoff(4096, 4, split_data_on_qps=True)
        self.assertLess(
            small_nosplit.effective_latency_us, small_split.effective_latency_us
        )
        self.assertGreater(
            small_nosplit.effective_goodput_gbps, small_split.effective_goodput_gbps
        )

        # Non-divisible split: 8193 B across 2 QPs -> 1 slice of 4097 B (2 pkts) +
        # 1 slice of 4096 B (1 pkt) = 3 total packets, NOT 4 from ceil(8193/2)*2.
        non_div = answers.analyze_multi_qp_tradeoff(
            8193, 2, split_data_on_qps=True, pmtu_bytes=4096
        )
        hi = answers.compute_wire_framing(4097, pmtu_bytes=4096).total_l1_wire_bytes
        lo = answers.compute_wire_framing(4096, pmtu_bytes=4096).total_l1_wire_bytes
        expected_eff = 8193 / (hi + lo)
        eff_link = 400.0 * expected_eff * non_div.ecmp_path_utilization
        expected_lat = round(2.6 + 0.25 + (8193 * 8.0) / (eff_link * 1e3), 3)
        self.assertEqual(non_div.effective_latency_us, expected_lat)

    def test_input_validation_nan_inf_and_starter_skeletons(self) -> None:
        with self.assertRaises(ValueError):
            answers.compute_wire_framing(0)
        with self.assertRaises(ValueError):
            answers.compute_wire_framing(4096, pmtu_bytes=1500)
        with self.assertRaises(ValueError):
            answers.compute_wire_framing(4096, link_gbps=float("nan"))
        with self.assertRaises(ValueError):
            answers.compute_wire_framing(4096, link_gbps=float("inf"))

        with self.assertRaises(ValueError):
            answers.HardwareProfile(cpu_cores_available=0)
        with self.assertRaises(ValueError):
            answers.HardwareProfile(link_gbps=float("nan"))
        with self.assertRaises(ValueError):
            answers.HardwareProfile(pcie_effective_gbytes_per_s=float("inf"))
        with self.assertRaises(ValueError):
            answers.HardwareProfile(host_dram_copy_gbytes_per_s_per_core=0.0)
        with self.assertRaises(ValueError):
            answers.HardwareProfile(tcp_stack_gbps_per_core=-1.0)
        with self.assertRaises(ValueError):
            answers.HardwareProfile(rdma_base_latency_us=-0.5)
        with self.assertRaises(ValueError):
            exercises.HardwareProfile(cpu_cores_available=0)
        with self.assertRaises(ValueError):
            exercises.HardwareProfile(link_gbps=float("nan"))

        with self.assertRaises(ValueError):
            answers.analyze_multi_qp_tradeoff(4096, 200)
        with self.assertRaises(ValueError):
            answers.analyze_multi_qp_tradeoff(4096, 4, link_gbps=float("nan"))
        with self.assertRaises(ValueError):
            answers.analyze_multi_qp_tradeoff(4096, 4, icm_miss_penalty_us=-1.0)

        with self.assertRaises(NotImplementedError):
            exercises.VerbsFabricSimulator()
        with self.assertRaises(NotImplementedError):
            exercises.compute_wire_framing(4096)


class TestRunAnswersCliSafety(unittest.TestCase):
    """Verify atomic write, no-overwrite, traversal, and symlink checks."""

    def test_atomic_write_refuses_overwrite_traversal_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_dir = base / "run1"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_answers.main(["--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            res_path = out_dir / "results.json"
            self.assertTrue(res_path.is_file())
            # No leftover sibling temp files after atomic os.link + unlink.
            self.assertEqual([p.name for p in out_dir.iterdir()], ["results.json"])
            parsed = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertTrue(
                parsed["exercise1_verbs_simulator"]["nccl_gdr_payload_matched"]
            )

            with self.assertRaises(FileExistsError):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_answers.main(["--output-dir", str(out_dir)])

            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_answers.main(["--output-dir", str(out_dir / ".." / "escape")])

            sym_dir = base / "symlink_out"
            sym_dir.symlink_to(out_dir)
            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_answers.main(["--output-dir", str(sym_dir)])

            dir_with_sym_file = base / "dir_sym_file"
            dir_with_sym_file.mkdir()
            (dir_with_sym_file / "results.json").symlink_to(res_path)
            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_answers.main(["--output-dir", str(dir_with_sym_file)])


if __name__ == "__main__":
    unittest.main()
