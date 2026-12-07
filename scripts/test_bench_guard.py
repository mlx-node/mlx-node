"""Unit tests for scripts/bench_guard.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_guard  # noqa: E402


class DecodeUnionSecondsTests(unittest.TestCase):
    def test_empty_and_degenerate_intervals(self) -> None:
        self.assertEqual(bench_guard.decode_union_seconds([]), 0.0)
        self.assertEqual(bench_guard.decode_union_seconds([(2.0, 2.0), (5.0, 1.0)]), 0.0)
        self.assertEqual(
            bench_guard.decode_union_seconds([(float("nan"), 1.0), (0.0, float("inf"))]),
            0.0,
        )

    def test_disjoint_and_overlapping_spans(self) -> None:
        # [0, 2] U [1, 4] U [3, 3.5] = [0, 4] (4.0s), plus [5, 7] (2.0s) => 6.0s.
        intervals = [(5.0, 7.0), (1.0, 4.0), (0.0, 2.0), (3.0, 3.5)]
        self.assertAlmostEqual(bench_guard.decode_union_seconds(intervals), 6.0, places=9)

    def test_load_events_jsonl_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jsonl_path = os.path.join(td, "events.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"decode_start": 10.0, "decode_end": 12.5, "output_tokens": 50}) + "\n")
                fh.write(json.dumps({"decode_start_ms": 11500, "decode_end_ms": 14000, "output_tokens": 50}) + "\n")
            ivs, toks = bench_guard.load_decode_events_jsonl(jsonl_path)
            self.assertEqual(len(ivs), 2)
            self.assertEqual(toks, 100)
            self.assertAlmostEqual(bench_guard.decode_union_seconds(ivs), 4.0, places=9)

            json_path = os.path.join(td, "intervals.json")
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump({"intervals": [[0.0, 1.0], [0.5, 2.0]], "total_output_tokens": 80}, fh)
            ivs2, toks2 = bench_guard.load_decode_intervals_json(json_path)
            self.assertEqual(toks2, 80)
            self.assertAlmostEqual(bench_guard.decode_union_seconds(ivs2), 2.0, places=9)


class GpuLeaseTests(unittest.TestCase):
    def test_cross_process_flock_contention_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            # Hold the lock in a child process so flock contention is tested across OS processes.
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import fcntl, sys, time; "
                        "fd = open(sys.argv[1], 'a+'); "
                        "fcntl.flock(fd, fcntl.LOCK_EX); "
                        "print('LOCKED', flush=True); "
                        "time.sleep(0.35)"
                    ),
                    lock_path,
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert holder.stdout is not None
                line = holder.stdout.readline().strip()
                self.assertEqual(line, "LOCKED")

                # Short timeout must fail with LeaseTimeoutError.
                with self.assertRaises(bench_guard.LeaseTimeoutError):
                    with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.08, poll_sec=0.02):
                        pass

                # Generous timeout must wait until holder exits and then acquire cleanly.
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=3.0, poll_sec=0.02) as lease:
                    self.assertGreater(lease.wait_sec, 0.05)
                    # Lock file still exists after acquisition with valid JSON metadata.
                    with open(lock_path, "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                    self.assertEqual(meta["pid"], os.getpid())
                # Lock file inode is preserved after release.
                self.assertTrue(os.path.exists(lock_path))
            finally:
                if holder.stdout is not None:
                    holder.stdout.close()
                holder.wait(timeout=5.0)


class WatchdogAndDarwinProbeTests(unittest.TestCase):
    def test_darwin_self_probes_report_positive_footprint_and_swap(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("Darwin-only proc_pid_rusage / vm.swapusage probe")
        self_mem = bench_guard.read_pid_rusage(os.getpid())
        self.assertIsNotNone(self_mem)
        assert self_mem is not None
        self.assertGreater(self_mem.phys_footprint, 0)
        self.assertGreaterEqual(self_mem.peak_phys_footprint, self_mem.phys_footprint)

        group = bench_guard.sample_pgrp_memory(os.getpgrp(), os.getpid())
        self.assertIn(os.getpid(), group.pids)
        self.assertGreaterEqual(group.phys_footprint, self_mem.phys_footprint)

        swap = bench_guard.read_swap_usage()
        self.assertIsNotNone(swap)
        assert swap is not None
        self.assertGreaterEqual(swap.total, swap.used)

    def test_run_guarded_clean_exit_and_events_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            events_path = os.path.join(td, "events.jsonl")
            with open(events_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"decode_start": 1.0, "decode_end": 3.0, "output_tokens": 60}) + "\n")
                fh.write(json.dumps({"decode_start": 2.0, "decode_end": 4.0, "output_tokens": 60}) + "\n")

            summary = bench_guard.run_guarded(
                [sys.executable, "-c", "import time; time.sleep(0.05)"],
                lock_path=lock_path,
                lock_timeout_sec=2.0,
                poll_sec=0.02,
                events_jsonl=events_path,
            )
            self.assertEqual(summary.returncode, 0)
            self.assertFalse(summary.aborted)
            self.assertIsNone(summary.abort_reason)
            self.assertGreaterEqual(summary.samples, 1)
            self.assertAlmostEqual(summary.decode_union_sec or 0.0, 3.0, places=6)
            self.assertEqual(summary.total_output_tokens, 120)
            self.assertAlmostEqual(summary.aggregate_decode_tps or 0.0, 40.0, places=3)
            if sys.platform == "darwin":
                self.assertGreater(summary.peak_group_phys_footprint_bytes, 0)

    def test_run_guarded_aborts_on_timeout(self) -> None:
        summary = bench_guard.run_guarded(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_sec=0.15,
            poll_sec=0.02,
            kill_grace_sec=0.2,
            lock_path=None,
        )
        self.assertTrue(summary.aborted)
        self.assertEqual(summary.returncode, bench_guard.EXIT_TIMEOUT)
        self.assertIsNotNone(summary.abort_reason)
        assert summary.abort_reason is not None
        self.assertTrue(summary.abort_reason.startswith("timeout:"))
        self.assertLess(summary.elapsed_sec, 2.0)

    def test_run_guarded_aborts_on_footprint_limit_darwin(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("Darwin-only ri_phys_footprint limit enforcement")
        # 1 KiB ceiling guarantees immediate footprint abort on a Python child process.
        summary = bench_guard.run_guarded(
            [sys.executable, "-c", "import time; buf = bytearray(8 * 1024 * 1024); time.sleep(5)"],
            max_footprint_bytes=1024,
            poll_sec=0.02,
            kill_grace_sec=0.2,
            lock_path=None,
        )
        self.assertTrue(summary.aborted)
        self.assertEqual(summary.returncode, bench_guard.EXIT_RESOURCE_ABORT)
        self.assertIsNotNone(summary.abort_reason)
        assert summary.abort_reason is not None
        self.assertTrue(summary.abort_reason.startswith("footprint_exceeded:"))


if __name__ == "__main__":
    unittest.main()
