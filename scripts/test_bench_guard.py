"""Unit tests for scripts/bench_guard.py."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
                    # Atomic sibling state file holds valid bounded JSON metadata.
                    with open(lease.state_path, "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                    self.assertEqual(meta["pid"], os.getpid())
                    self.assertEqual(meta["status"], "active")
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

    def test_terminate_pgrp_escalates_when_launcher_exits_but_worker_survives(self) -> None:
        signals_sent: list[int] = []
        worker_alive = True

        class _FakeProc:
            pid = 42424

            def poll(self) -> int:
                # Launcher already exited immediately upon SIGTERM.
                return -signal.SIGTERM

        def _fake_killpg(pgid: int, sig: int) -> None:
            nonlocal worker_alive
            self.assertEqual(pgid, 42424)
            if sig == 0:
                if not worker_alive:
                    raise ProcessLookupError()
                return
            signals_sent.append(sig)
            if sig == signal.SIGKILL:
                worker_alive = False

        with mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg):
            ok = bench_guard._terminate_pgrp(42424, _FakeProc(), grace_sec=0.05)  # type: ignore[arg-type]

        self.assertTrue(ok)
        self.assertEqual(signals_sent, [signal.SIGTERM, signal.SIGKILL])
        self.assertFalse(worker_alive)

    def test_terminate_pgrp_skips_sigkill_when_entire_group_exits_in_grace(self) -> None:
        signals_sent: list[int] = []
        group_alive = True

        class _FakeProc:
            pid = 51515

            def poll(self) -> int | None:
                return None if group_alive else -signal.SIGTERM

        def _fake_killpg(pgid: int, sig: int) -> None:
            nonlocal group_alive
            self.assertEqual(pgid, 51515)
            if sig == 0:
                if not group_alive:
                    raise ProcessLookupError()
                return
            signals_sent.append(sig)
            if sig == signal.SIGTERM:
                group_alive = False

        with mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg):
            ok = bench_guard._terminate_pgrp(51515, _FakeProc(), grace_sec=0.2)  # type: ignore[arg-type]

        self.assertTrue(ok)
        self.assertEqual(signals_sent, [signal.SIGTERM])

    def test_run_guarded_escalates_to_sigkill_for_sigterm_ignoring_worker(self) -> None:
        if os.name != "posix":
            self.skipTest("POSIX process-group signal escalation test")
        with tempfile.TemporaryDirectory() as td:
            pid_file = os.path.join(td, "worker.pid")
            lock_path = os.path.join(td, "gpu.lock")
            worker_code = (
                "import os, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "tmp = sys.argv[1] + '.tmp'; "
                "open(tmp, 'w').write(f'{os.getpid()}\\n'); "
                "os.replace(tmp, sys.argv[1]); "
                "time.sleep(30)"
            )
            launcher_code = (
                "import subprocess, sys, time; "
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
                "time.sleep(30)"
            )
            summary = bench_guard.run_guarded(
                [sys.executable, "-c", launcher_code, worker_code, pid_file],
                timeout_sec=0.35,
                poll_sec=0.02,
                kill_grace_sec=0.1,
                lock_path=lock_path,
                lock_timeout_sec=2.0,
            )
            self.assertTrue(summary.aborted)
            self.assertEqual(summary.returncode, bench_guard.EXIT_TIMEOUT)
            # Worker must have started and written its PID, and then been killed via SIGKILL
            # before run_guarded released the GPU lease and returned.
            self.assertTrue(os.path.exists(pid_file), "worker did not start before timeout")
            with open(pid_file, "r", encoding="utf-8") as fh:
                worker_pid = int(fh.read().strip())
            try:
                with self.assertRaises(ProcessLookupError):
                    os.kill(worker_pid, 0)
            finally:
                try:
                    os.kill(worker_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            # GPU lease must be released and immediately re-acquirable.
            with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.05, poll_sec=0.01):
                pass

    def test_run_guarded_fails_and_marks_lease_dirty_when_group_survives_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            stuck_pgid = 62626
            group_still_alive = True
            signals_sent: list[int] = []

            class _FakeLauncher:
                pid = stuck_pgid

                def poll(self) -> int:
                    # Launcher itself exited cleanly with 0, leaving an unkillable worker in pgid.
                    return 0

            def _fake_killpg(pgid: int, sig: int) -> None:
                self.assertEqual(pgid, stuck_pgid)
                if sig == 0:
                    if not group_still_alive:
                        raise ProcessLookupError()
                    return
                signals_sent.append(sig)
                # Group stays alive even after SIGKILL (e.g. uninterruptible D-state worker).

            with (
                mock.patch.object(bench_guard.subprocess, "Popen", return_value=_FakeLauncher()),
                mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg),
            ):
                summary = bench_guard.run_guarded(
                    ["fake-benchmark"],
                    lock_path=lock_path,
                    lock_timeout_sec=1.0,
                    kill_grace_sec=0.05,
                    post_kill_wait_sec=0.1,
                    poll_sec=0.01,
                )

            self.assertEqual(signals_sent, [signal.SIGTERM, signal.SIGKILL])
            self.assertTrue(summary.aborted)
            self.assertEqual(summary.abort_reason, "cleanup_failed_group_still_alive")
            self.assertEqual(summary.returncode, bench_guard.EXIT_RESOURCE_ABORT)
            self.assertNotEqual(summary.returncode, 0)

            # Atomic state file must record the dirty surviving group, and a subsequent
            # GpuLease.acquire must refuse to hand out the GPU while that group lives.
            state_path = f"{lock_path}.state"
            with open(state_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["status"], "cleanup_failed")
            self.assertEqual(meta["pgid"], stuck_pgid)

            with mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg):
                with self.assertRaises(bench_guard.LeaseTimeoutError):
                    with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.06, poll_sec=0.01):
                        pass

                # Once the stuck worker finally exits, future acquisitions recover cleanly
                # with no permanent wedge.
                group_still_alive = False
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.5, poll_sec=0.01) as lease:
                    with open(lease.state_path, "r", encoding="utf-8") as fh:
                        recovered = json.load(fh)
                    self.assertEqual(recovered["status"], "active")

    def test_dirty_lease_survives_enospc_during_mark_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            state_path = f"{lock_path}.state"
            stuck_pgid = 73737
            group_still_alive = True

            class _FakeLauncher:
                pid = stuck_pgid

                def poll(self) -> int:
                    return 0

            def _fake_killpg(pgid: int, sig: int) -> None:
                self.assertEqual(pgid, stuck_pgid)
                if sig == 0 and not group_still_alive:
                    raise ProcessLookupError()

            real_write = bench_guard.os.write
            enospc_active = False

            def _enospc_on_dirty(fd: int, data: object) -> int:
                if enospc_active:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real_write(fd, data)  # type: ignore[arg-type]

            real_mark_dirty = bench_guard.GpuLease.mark_dirty

            def _mark_dirty_with_enospc(self_lease: bench_guard.GpuLease, pgid: int) -> bool:
                nonlocal enospc_active
                enospc_active = True
                try:
                    return real_mark_dirty(self_lease, pgid)
                finally:
                    enospc_active = False

            with (
                mock.patch.object(bench_guard.subprocess, "Popen", return_value=_FakeLauncher()),
                mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg),
                mock.patch.object(bench_guard.os, "write", side_effect=_enospc_on_dirty),
                mock.patch.object(
                    bench_guard.GpuLease, "mark_dirty", autospec=True, side_effect=_mark_dirty_with_enospc
                ),
            ):
                summary = bench_guard.run_guarded(
                    ["fake-benchmark"],
                    lock_path=lock_path,
                    lock_timeout_sec=1.0,
                    kill_grace_sec=0.05,
                    post_kill_wait_sec=0.1,
                    poll_sec=0.01,
                )

            self.assertTrue(summary.aborted)
            self.assertEqual(summary.abort_reason, "cleanup_failed_group_still_alive")
            # No leftover temp files after failed atomic write.
            leftovers = [name for name in os.listdir(td) if ".tmp." in name]
            self.assertEqual(leftovers, [])
            # Even though `mark_dirty` hit ENOSPC inside os.write, the earlier atomic
            # `running` state file with `stuck_pgid` MUST remain intact on disk.
            with open(state_path, "r", encoding="utf-8") as fh:
                preserved = json.load(fh)
            self.assertEqual(preserved["status"], "running")
            self.assertEqual(preserved["pgid"], stuck_pgid)

            with mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg):
                with self.assertRaises(bench_guard.LeaseTimeoutError):
                    with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.06, poll_sec=0.01):
                        pass

    def test_corrupted_state_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            state_path = f"{lock_path}.state"

            # Empty/truncated state file must fail closed.
            with open(state_path, "w", encoding="utf-8") as fh:
                fh.write("")
            with self.assertRaises(bench_guard.LeaseStateError):
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.1):
                    pass

            # Unparseable JSON must fail closed.
            with open(state_path, "w", encoding="utf-8") as fh:
                fh.write("{corrupted json")
            with self.assertRaises(bench_guard.LeaseStateError):
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.1):
                    pass

            # Invalid schema (missing pgid) must fail closed.
            with open(state_path, "w", encoding="utf-8") as fh:
                json.dump({"status": "cleanup_failed"}, fh)
            with self.assertRaises(bench_guard.LeaseStateError):
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.1):
                    pass

            # Oversized state file (> _MAX_STATE_BYTES) must fail closed.
            with open(state_path, "w", encoding="utf-8") as fh:
                fh.write(" " * (bench_guard._MAX_STATE_BYTES + 128))
            with self.assertRaises(bench_guard.LeaseStateError):
                with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.1):
                    pass

    def test_oversized_command_stays_bounded_and_enforces_stuck_pgid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            state_path = f"{lock_path}.state"
            stuck_pgid = 84848
            huge_cmd = ["python3", "bench.py", "--payload", "A" * (2 * 1024 * 1024)]

            class _FakeLauncher:
                pid = stuck_pgid

                def poll(self) -> int:
                    return 0

            def _fake_killpg(pgid: int, sig: int) -> None:
                self.assertEqual(pgid, stuck_pgid)

            with (
                mock.patch.object(bench_guard.subprocess, "Popen", return_value=_FakeLauncher()),
                mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg),
            ):
                summary = bench_guard.run_guarded(
                    huge_cmd,
                    lock_path=lock_path,
                    lock_timeout_sec=1.0,
                    kill_grace_sec=0.05,
                    post_kill_wait_sec=0.1,
                    poll_sec=0.01,
                )

            self.assertTrue(summary.aborted)
            state_size = os.path.getsize(state_path)
            self.assertLess(state_size, 1024, f"state file too large: {state_size} bytes")
            with open(state_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["status"], "cleanup_failed")
            self.assertEqual(meta["pgid"], stuck_pgid)

            with mock.patch.object(bench_guard.os, "killpg", side_effect=_fake_killpg):
                with self.assertRaises(bench_guard.LeaseTimeoutError):
                    with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.06, poll_sec=0.01):
                        pass

    def test_gpu_lease_reads_large_dirty_metadata_past_4k(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "gpu.lock")
            stuck_pgid = 62627
            large_cmd = ["fake-benchmark", "--payload", "a" * 8192]
            lease = bench_guard.GpuLease(
                lock_path=lock_path,
                timeout_sec=0.5,
                poll_sec=0.01,
                metadata={"cmd": large_cmd},
            )
            lease.acquire()
            lease.mark_dirty(stuck_pgid)
            lease.release()

            with mock.patch.object(bench_guard.os, "killpg", return_value=None):
                with self.assertRaises(bench_guard.LeaseTimeoutError):
                    with bench_guard.GpuLease(lock_path=lock_path, timeout_sec=0.05, poll_sec=0.01):
                        pass


if __name__ == "__main__":
    unittest.main()
