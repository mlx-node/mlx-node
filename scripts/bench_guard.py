#!/usr/bin/env python3
"""Benchmark watchdog and cross-worktree GPU lease for mlx-node.

Clean-room Python 3 (stdlib-only) harness that wraps benchmark commands with:
  1. Cross-worktree exclusive GPU lease via POSIX `fcntl.flock` (never unlinks
     the lock inode on release so concurrent waiters serialize safely).
  2. Darwin process-group memory watchdog using `libSystem.B.dylib`:
       - `proc_listpids(PROC_PGRP_ONLY, pgid, ...)`
       - `proc_pid_rusage(pid, RUSAGE_INFO_V4, ...)` (`ri_phys_footprint`)
       - `sysctlbyname("vm.swapusage", ...)` (`xsu_used`, `xsu_total`)
       - `sysctlbyname("iogpu.wired_limit_mb", ...)`
     Aborts the entire process group (`SIGTERM` -> grace -> `SIGKILL`) when
     group physical footprint, host swap growth, or wall timeout exceeds bounds.
  3. Overlapping decode interval union calculator (`decode_union_seconds`) so
     concurrent multi-request benchmarks compute true wall-clock decode union
     time rather than summing overlapping per-request decode spans.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import errno
import fcntl
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence

GIB = 1 << 30
MIB = 1 << 20

# Darwin ABI constants verified against macOS <sys/resource.h>, <sys/sysctl.h>, <libproc.h>.
_PROC_PGRP_ONLY = 2
_RUSAGE_INFO_V4 = 4
_RUSAGE_INFO_V4_SIZE = 296
_OFF_RI_RESIDENT_SIZE = 64
_OFF_RI_PHYS_FOOTPRINT = 72
_OFF_RI_DISKIO_BYTESREAD = 144
_OFF_RI_LIFETIME_MAX_PHYS_FOOTPRINT = 240
_XSW_USAGE_SIZE = 32  # total (u64), avail (u64), used (u64), pagesize (u32), encrypted (u32)

DEFAULT_LOCK_PATH = os.environ.get("MLX_BENCH_GPU_LOCK", "/tmp/mlx-node-gpu.lock")

EXIT_TIMEOUT = 124
EXIT_RESOURCE_ABORT = 137
EXIT_LEASE_TIMEOUT = 75


@dataclasses.dataclass(frozen=True)
class PidMemory:
    pid: int
    phys_footprint: int
    peak_phys_footprint: int
    resident_size: int
    disk_read_bytes: int


@dataclasses.dataclass(frozen=True)
class GroupMemory:
    phys_footprint: int
    peak_phys_footprint: int
    resident_size: int
    pids: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class SwapUsage:
    used: int
    total: int
    avail: int


@dataclasses.dataclass
class GuardSummary:
    command: list[str]
    returncode: int
    aborted: bool
    abort_reason: str | None
    elapsed_sec: float
    lease_wait_sec: float
    samples: int
    peak_group_phys_footprint_bytes: int
    peak_group_resident_bytes: int
    baseline_swap_used_bytes: int | None
    peak_swap_used_bytes: int | None
    peak_swap_delta_bytes: int | None
    iogpu_wired_limit_bytes: int | None
    decode_union_sec: float | None = None
    decode_interval_count: int = 0
    total_output_tokens: int | None = None
    aggregate_decode_tps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _DarwinProbes:
    """Lazy wrapper around libSystem.B.dylib process and sysctl probes."""

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        if sys.platform != "darwin":
            return
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.proc_listpids.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.proc_listpids.restype = ctypes.c_int

            lib.proc_pid_rusage.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.proc_pid_rusage.restype = ctypes.c_int

            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int
            self._lib = lib
        except OSError:
            self._lib = None

    @property
    def available(self) -> bool:
        return self._lib is not None

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        if self._lib is None or pgid <= 0:
            return []
        needed = self._lib.proc_listpids(_PROC_PGRP_ONLY, pgid, None, 0)
        count = max(16, (needed // 4) + 16) if needed > 0 else 32
        buf = (ctypes.c_int32 * count)()
        nbytes = self._lib.proc_listpids(
            _PROC_PGRP_ONLY, pgid, buf, ctypes.sizeof(buf)
        )
        if nbytes <= 0:
            return []
        n = min(count, nbytes // 4)
        return [int(buf[i]) for i in range(n) if buf[i] > 0]

    def read_pid_rusage(self, pid: int) -> PidMemory | None:
        if self._lib is None or pid <= 0:
            return None
        raw = (ctypes.c_ubyte * _RUSAGE_INFO_V4_SIZE)()
        rc = self._lib.proc_pid_rusage(pid, _RUSAGE_INFO_V4, raw)
        if rc != 0:
            return None
        data = bytes(raw)
        resident = struct.unpack_from("<Q", data, _OFF_RI_RESIDENT_SIZE)[0]
        phys = struct.unpack_from("<Q", data, _OFF_RI_PHYS_FOOTPRINT)[0]
        disk_read = struct.unpack_from("<Q", data, _OFF_RI_DISKIO_BYTESREAD)[0]
        peak = struct.unpack_from("<Q", data, _OFF_RI_LIFETIME_MAX_PHYS_FOOTPRINT)[0]
        return PidMemory(
            pid=pid,
            phys_footprint=phys,
            peak_phys_footprint=peak,
            resident_size=resident,
            disk_read_bytes=disk_read,
        )

    def read_swap_usage(self) -> SwapUsage | None:
        if self._lib is None:
            return None
        buf = (ctypes.c_ubyte * _XSW_USAGE_SIZE)()
        length = ctypes.c_size_t(_XSW_USAGE_SIZE)
        rc = self._lib.sysctlbyname(
            b"vm.swapusage", buf, ctypes.byref(length), None, 0
        )
        if rc != 0 or length.value < 24:
            return None
        total, avail, used = struct.unpack_from("<QQQ", bytes(buf), 0)
        return SwapUsage(used=used, total=total, avail=avail)

    def read_sysctl_u64(self, name: bytes) -> int | None:
        if self._lib is None:
            return None
        buf = (ctypes.c_ubyte * 8)()
        length = ctypes.c_size_t(8)
        rc = self._lib.sysctlbyname(name, buf, ctypes.byref(length), None, 0)
        if rc != 0:
            return None
        if length.value == 4:
            return struct.unpack_from("<I", bytes(buf), 0)[0]
        if length.value == 8:
            return struct.unpack_from("<Q", bytes(buf), 0)[0]
        return None


_PROBES = _DarwinProbes()


def list_pgrp_pids(pgid: int) -> list[int]:
    return _PROBES.list_pgrp_pids(pgid)


def read_pid_rusage(pid: int) -> PidMemory | None:
    return _PROBES.read_pid_rusage(pid)


def read_swap_usage() -> SwapUsage | None:
    return _PROBES.read_swap_usage()


def read_iogpu_wired_limit_bytes() -> int | None:
    mb = _PROBES.read_sysctl_u64(b"iogpu.wired_limit_mb")
    if mb is None or mb <= 0:
        return None
    return mb * MIB


def sample_pgrp_memory(pgid: int, root_pid: int) -> GroupMemory:
    """Aggregate Darwin `ri_phys_footprint` across all live PIDs in `pgid`."""
    pids = set(list_pgrp_pids(pgid))
    if root_pid > 0:
        pids.add(root_pid)
    phys_sum = 0
    peak_sum = 0
    res_sum = 0
    observed: list[int] = []
    for pid in sorted(pids):
        info = read_pid_rusage(pid)
        if info is None:
            continue
        observed.append(pid)
        phys_sum += info.phys_footprint
        peak_sum += info.peak_phys_footprint
        res_sum += info.resident_size
    return GroupMemory(
        phys_footprint=phys_sum,
        peak_phys_footprint=peak_sum,
        resident_size=res_sum,
        pids=tuple(observed),
    )


class LeaseTimeoutError(TimeoutError):
    """Raised when the cross-worktree GPU lease cannot be acquired in time."""


class LeaseStateError(RuntimeError):
    """Raised when the GPU lease state file is unreadable, corrupted, or unwriteable."""


_MAX_STATE_BYTES = 4096
_CMD_PREVIEW_MAX = 200
_CWD_PREVIEW_MAX = 200
_HOST_PREVIEW_MAX = 64
_VALID_STATE_STATUSES = frozenset({"active", "running", "cleanup_failed", "clean"})


def _preview_command(
    command: Sequence[str] | None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Return a strictly bounded single-line preview of the benchmark command."""
    seq: Sequence[Any] | None = command
    if seq is None and metadata:
        for key in ("command", "cmd"):
            val = metadata.get(key)
            if isinstance(val, (list, tuple)):
                seq = val
                break
            if isinstance(val, str):
                return val[:_CMD_PREVIEW_MAX]
    if not seq:
        return ""
    parts: list[str] = []
    remaining = _CMD_PREVIEW_MAX
    for arg in seq:
        s = str(arg)
        if parts:
            if remaining <= 1:
                break
            parts.append(" ")
            remaining -= 1
        if len(s) >= remaining:
            parts.append(s[:remaining])
            break
        parts.append(s)
        remaining -= len(s)
    return "".join(parts)


def _build_state_payload(
    *,
    status: str,
    pgid: int,
    cmd_preview: str,
) -> dict[str, Any]:
    cwd = os.getcwd()
    if len(cwd) > _CWD_PREVIEW_MAX:
        cwd = "..." + cwd[-(_CWD_PREVIEW_MAX - 3) :]
    host = socket.gethostname()[:_HOST_PREVIEW_MAX]
    return {
        "cmd_preview": cmd_preview[:_CMD_PREVIEW_MAX],
        "cwd": cwd,
        "host": host,
        "pgid": int(pgid),
        "pid": os.getpid(),
        "status": status,
        "ts": round(time.time(), 3),
    }


def _write_state_atomic(state_path: str, payload: dict[str, Any]) -> bool:
    """Atomically write bounded JSON state via temp file + fsync + os.replace.

    On any error (including ENOSPC), unlinks the temp file and returns False
    without modifying any existing `state_path`.
    """
    raw = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    if len(raw) > _MAX_STATE_BYTES:
        return False
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError:
            return False
    tmp_path = f"{state_path}.tmp.{os.getpid()}.{time.monotonic_ns()}"
    fd: int | None = None
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        view = memoryview(raw)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, "short write to lease state temp file")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp_path, state_path)
        return True
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


def _read_state_strict(state_path: str) -> dict[str, Any] | None:
    """Read and validate `<lock_path>.state` with fail-closed semantics.

    Returns None ONLY when `state_path` does not exist yet. Empty, oversized,
    unreadable, corrupted, or schema-invalid state files raise `LeaseStateError`.
    """
    try:
        fd = os.open(state_path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LeaseStateError(f"failed to open lease state {state_path!r}: {exc}") from exc

    chunks: list[bytes] = []
    total = 0
    try:
        while total <= _MAX_STATE_BYTES:
            chunk = os.read(fd, min(4096, _MAX_STATE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError as exc:
        raise LeaseStateError(f"failed to read lease state {state_path!r}: {exc}") from exc
    finally:
        os.close(fd)

    if total > _MAX_STATE_BYTES:
        raise LeaseStateError(
            f"lease state file {state_path!r} exceeds maximum size ({_MAX_STATE_BYTES} bytes)"
        )
    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise LeaseStateError(
            f"lease state file {state_path!r} is not valid UTF-8: {exc}"
        ) from exc
    if not text:
        raise LeaseStateError(f"lease state file {state_path!r} is empty")
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise LeaseStateError(
            f"lease state file {state_path!r} contains invalid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LeaseStateError(f"lease state file {state_path!r} must contain a JSON object")

    status = parsed.get("status")
    if not isinstance(status, str) or status not in _VALID_STATE_STATUSES:
        raise LeaseStateError(
            f"lease state file {state_path!r} has invalid status {status!r}"
        )
    pgid = parsed.get("pgid")
    if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid < 0:
        raise LeaseStateError(
            f"lease state file {state_path!r} has invalid pgid {pgid!r}"
        )
    if status in ("running", "cleanup_failed") and pgid <= 0:
        raise LeaseStateError(
            f"lease state file {state_path!r} has status={status!r} with non-positive pgid={pgid!r}"
        )
    return parsed


class GpuLease:
    """Cross-worktree exclusive advisory file lock via POSIX `flock`.

    The lock file (`lock_path`) is deliberately never unlinked or truncated so
    concurrent processes always lock the same inode. Mutable lease state is
    persisted in an atomic sibling file (`<lock_path>.state`) protected by the
    lock and validated fail-closed on acquisition.
    """

    def __init__(
        self,
        lock_path: str = DEFAULT_LOCK_PATH,
        timeout_sec: float | None = 600.0,
        poll_sec: float = 0.05,
        command: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.lock_path = lock_path
        self.state_path = f"{lock_path}.state"
        self.timeout_sec = timeout_sec
        self.poll_sec = max(0.005, poll_sec)
        self._cmd_preview = _preview_command(command, metadata)
        self._fd: int | None = None
        self._dirty: bool = False
        self._running_pgid: int | None = None
        self.wait_sec: float = 0.0

    def acquire(self) -> float:
        parent = os.path.dirname(os.path.abspath(self.lock_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        start = time.monotonic()
        deadline = None if self.timeout_sec is None else start + max(0.0, self.timeout_sec)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        raise
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        holder = self._describe_holder()
                        raise LeaseTimeoutError(
                            f"timed out after {now - start:.2f}s waiting for GPU lease "
                            f"{self.lock_path!r} (holder: {holder})"
                        )
                    sleep_for = self.poll_sec
                    if deadline is not None:
                        sleep_for = min(sleep_for, max(0.0, deadline - now))
                    if sleep_for > 0:
                        time.sleep(sleep_for)

            # Fail closed if the sibling state file is corrupt, empty, oversized,
            # or schema-invalid; if a previous run left a running or uncleaned
            # process group, refuse to hand out the GPU lease until that group
            # exits (or we hit timeout_sec).
            prev_state = _read_state_strict(self.state_path)
            if prev_state is not None and prev_state["status"] in ("running", "cleanup_failed"):
                dirty_pgid = prev_state["pgid"]
                if dirty_pgid > 0 and dirty_pgid != os.getpgrp():
                    while _pgid_alive(dirty_pgid):
                        now = time.monotonic()
                        if deadline is not None and now >= deadline:
                            raise LeaseTimeoutError(
                                f"timed out after {now - start:.2f}s waiting for stuck GPU "
                                f"process group {dirty_pgid} (status={prev_state['status']!r}) "
                                f"recorded in {self.state_path!r}"
                            )
                        sleep_for = self.poll_sec
                        if deadline is not None:
                            sleep_for = min(sleep_for, max(0.0, deadline - now))
                        if sleep_for > 0:
                            time.sleep(sleep_for)

            active_payload = _build_state_payload(
                status="active",
                pgid=0,
                cmd_preview=self._cmd_preview,
            )
            if not _write_state_atomic(self.state_path, active_payload):
                raise LeaseStateError(
                    f"failed to persist active GPU lease state to {self.state_path!r}"
                )

            self.wait_sec = time.monotonic() - start
            self._fd = fd
            self._dirty = False
            self._running_pgid = None
            return self.wait_sec
        except BaseException:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
            raise

    def record_running_pgid(self, pgid: int) -> bool:
        """Atomically record the launched child process group while holding the lease."""
        if self._fd is None or pgid <= 0:
            return False
        payload = _build_state_payload(
            status="running",
            pgid=pgid,
            cmd_preview=self._cmd_preview,
        )
        ok = _write_state_atomic(self.state_path, payload)
        if ok:
            self._running_pgid = pgid
        return ok

    def mark_clean(self) -> bool:
        """Atomically mark the lease clean after confirming no child group survives."""
        if self._fd is None:
            return False
        payload = _build_state_payload(
            status="clean",
            pgid=0,
            cmd_preview=self._cmd_preview,
        )
        ok = _write_state_atomic(self.state_path, payload)
        if ok:
            self._dirty = False
            self._running_pgid = None
        return ok

    def mark_dirty(self, surviving_pgid: int) -> bool:
        """Atomically record a failed group cleanup before release so subsequent
        callers wait/fail while `surviving_pgid` remains alive.

        Even if the atomic write fails (e.g. ENOSPC), marks this lease handle
        dirty so `release()` will not overwrite the prior `running` state with
        `clean`.
        """
        self._dirty = True
        if self._fd is None or surviving_pgid <= 0:
            return False
        payload = _build_state_payload(
            status="cleanup_failed",
            pgid=surviving_pgid,
            cmd_preview=self._cmd_preview,
        )
        return _write_state_atomic(self.state_path, payload)

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        if not self._dirty and self._running_pgid is None:
            self.mark_clean()
        self._fd = None
        self._dirty = False
        self._running_pgid = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _describe_holder(self) -> str:
        try:
            with open(self.state_path, "rb") as fh:
                data = fh.read(_MAX_STATE_BYTES).decode("utf-8", errors="replace").strip()
            return data or "unknown"
        except OSError:
            return "unknown"

    def __enter__(self) -> "GpuLease":
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


def decode_union_seconds(intervals: Iterable[tuple[float, float]]) -> float:
    """Return the exact union duration (seconds) of possibly overlapping spans.

    Invalid spans (`end <= start` or non-finite endpoints) are ignored.
    """
    valid: list[tuple[float, float]] = []
    for start, end in intervals:
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        if end <= start:
            continue
        valid.append((float(start), float(end)))
    if not valid:
        return 0.0
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    total = 0.0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def load_decode_intervals_json(path: str) -> tuple[list[tuple[float, float]], int | None]:
    """Load decode intervals from a JSON file (list of `[start, end]` or dicts)."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    intervals: list[tuple[float, float]] = []
    tokens: int | None = None
    items = payload.get("intervals", []) if isinstance(payload, dict) else payload
    if isinstance(payload, dict) and isinstance(payload.get("total_output_tokens"), int):
        tokens = payload["total_output_tokens"]
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            intervals.append((float(item[0]), float(item[1])))
        elif isinstance(item, dict):
            if "start" in item and "end" in item:
                intervals.append((float(item["start"]), float(item["end"])))
            elif "start_ms" in item and "end_ms" in item:
                intervals.append((float(item["start_ms"]) / 1000.0, float(item["end_ms"]) / 1000.0))
    return intervals, tokens


def load_decode_events_jsonl(path: str) -> tuple[list[tuple[float, float]], int | None]:
    """Extract decode intervals and output token totals from a JSONL event trace."""
    intervals: list[tuple[float, float]] = []
    token_sum = 0
    saw_tokens = False
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                continue
            if "decode_start" in rec and "decode_end" in rec:
                intervals.append((float(rec["decode_start"]), float(rec["decode_end"])))
            elif "decode_start_ms" in rec and "decode_end_ms" in rec:
                intervals.append(
                    (float(rec["decode_start_ms"]) / 1000.0, float(rec["decode_end_ms"]) / 1000.0)
                )
            elif isinstance(rec.get("decode_interval"), (list, tuple)) and len(rec["decode_interval"]) >= 2:
                iv = rec["decode_interval"]
                intervals.append((float(iv[0]), float(iv[1])))
            for key in ("output_tokens", "out_tokens", "generated_tokens"):
                val = rec.get(key)
                if isinstance(val, int) and val >= 0:
                    token_sum += val
                    saw_tokens = True
                    break
    return intervals, (token_sum if saw_tokens else None)


def _pgid_alive(pgid: int) -> bool:
    """Return True if any process in process group `pgid` still exists."""
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_pgrp(
    pgid: int,
    proc: subprocess.Popen[Any],
    grace_sec: float,
    *,
    post_kill_wait_sec: float = 2.0,
) -> bool:
    """Send SIGTERM to process group `pgid`, wait up to `grace_sec` for the
    entire group to exit, then escalate to SIGKILL and wait until dead.

    Returns True iff `proc` is reaped and no member remains alive in `pgid`;
    returns False if the process group still appears alive past SIGKILL +
    `post_kill_wait_sec`.
    """
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return proc.poll() is not None and not _pgid_alive(pgid)

    # Wait until BOTH the direct child is reaped (so its zombie cannot keep
    # `os.killpg(pgid, 0)` alive) AND no other member survives in `pgid`.
    deadline = time.monotonic() + max(0.05, grace_sec)
    while True:
        reaped = proc.poll() is not None
        if reaped and not _pgid_alive(pgid):
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return proc.poll() is not None and not _pgid_alive(pgid)

    kill_deadline = time.monotonic() + max(0.1, post_kill_wait_sec)
    while True:
        reaped = proc.poll() is not None
        if reaped and not _pgid_alive(pgid):
            return True
        if time.monotonic() >= kill_deadline:
            break
        time.sleep(0.02)

    return proc.poll() is not None and not _pgid_alive(pgid)


def run_guarded(
    command: Sequence[str],
    *,
    max_footprint_bytes: int | None = None,
    max_swap_delta_bytes: int | None = None,
    timeout_sec: float | None = None,
    poll_sec: float = 0.1,
    kill_grace_sec: float = 3.0,
    post_kill_wait_sec: float = 2.0,
    lock_path: str | None = DEFAULT_LOCK_PATH,
    lock_timeout_sec: float | None = 600.0,
    decode_intervals_json: str | None = None,
    events_jsonl: str | None = None,
) -> GuardSummary:
    if not command:
        raise ValueError("command must be non-empty")

    lease: GpuLease | None = None
    lease_wait = 0.0
    if lock_path:
        lease = GpuLease(
            lock_path=lock_path,
            timeout_sec=lock_timeout_sec,
            command=command,
        )
        lease_wait = lease.acquire()

    baseline_swap = read_swap_usage()
    baseline_swap_used = baseline_swap.used if baseline_swap is not None else None
    iogpu_limit = read_iogpu_wired_limit_bytes()

    peak_phys = 0
    peak_res = 0
    peak_swap_used = baseline_swap_used
    peak_swap_delta: int | None = 0 if baseline_swap_used is not None else None
    samples = 0
    aborted = False
    abort_reason: str | None = None
    returncode = 0
    terminated_tried = False
    cleanup_ok = True

    start = time.monotonic()
    proc: subprocess.Popen[Any] | None = None

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal aborted, abort_reason, terminated_tried, cleanup_ok
        aborted = True
        abort_reason = f"signal:{signum}"
        if proc is not None and (proc.poll() is None or _pgid_alive(proc.pid)):
            terminated_tried = True
            cleanup_ok = _terminate_pgrp(
                proc.pid,
                proc,
                min(1.0, kill_grace_sec),
                post_kill_wait_sec=post_kill_wait_sec,
            )

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        proc = subprocess.Popen(list(command), start_new_session=True)
        pgid = proc.pid
        if lease is not None and not lease.record_running_pgid(pgid):
            aborted = True
            abort_reason = "lease_state_write_failed"
            terminated_tried = True
            cleanup_ok = _terminate_pgrp(
                pgid, proc, kill_grace_sec, post_kill_wait_sec=post_kill_wait_sec
            )
            returncode = EXIT_RESOURCE_ABORT
        else:
            while True:
                polled = proc.poll()
                now = time.monotonic()
                elapsed = now - start

                group = sample_pgrp_memory(pgid, proc.pid)
                samples += 1
                if group.phys_footprint > peak_phys:
                    peak_phys = group.phys_footprint
                if group.resident_size > peak_res:
                    peak_res = group.resident_size

                swap = read_swap_usage()
                swap_delta: int | None = None
                if swap is not None:
                    if peak_swap_used is None or swap.used > peak_swap_used:
                        peak_swap_used = swap.used
                    if baseline_swap_used is not None:
                        swap_delta = max(0, swap.used - baseline_swap_used)
                        if peak_swap_delta is None or swap_delta > peak_swap_delta:
                            peak_swap_delta = swap_delta

                if polled is not None:
                    returncode = polled
                    break

                if aborted and terminated_tried:
                    if returncode == 0:
                        returncode = EXIT_RESOURCE_ABORT
                    break

                if (
                    max_footprint_bytes is not None
                    and group.phys_footprint > max_footprint_bytes
                ):
                    aborted = True
                    abort_reason = (
                        f"footprint_exceeded:{group.phys_footprint}>{max_footprint_bytes}"
                    )
                    terminated_tried = True
                    cleanup_ok = _terminate_pgrp(
                        pgid, proc, kill_grace_sec, post_kill_wait_sec=post_kill_wait_sec
                    )
                    returncode = EXIT_RESOURCE_ABORT
                    break

                if (
                    max_swap_delta_bytes is not None
                    and swap_delta is not None
                    and swap_delta > max_swap_delta_bytes
                ):
                    aborted = True
                    abort_reason = (
                        f"swap_delta_exceeded:{swap_delta}>{max_swap_delta_bytes}"
                    )
                    terminated_tried = True
                    cleanup_ok = _terminate_pgrp(
                        pgid, proc, kill_grace_sec, post_kill_wait_sec=post_kill_wait_sec
                    )
                    returncode = EXIT_RESOURCE_ABORT
                    break

                if timeout_sec is not None and elapsed >= timeout_sec:
                    aborted = True
                    abort_reason = f"timeout:{elapsed:.2f}s>={timeout_sec:.2f}s"
                    terminated_tried = True
                    cleanup_ok = _terminate_pgrp(
                        pgid, proc, kill_grace_sec, post_kill_wait_sec=post_kill_wait_sec
                    )
                    returncode = EXIT_TIMEOUT
                    break

                time.sleep(max(0.01, poll_sec))
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if proc is not None:
            if not terminated_tried and (proc.poll() is None or _pgid_alive(proc.pid)):
                cleanup_ok = _terminate_pgrp(
                    proc.pid,
                    proc,
                    min(1.0, kill_grace_sec),
                    post_kill_wait_sec=post_kill_wait_sec,
                )
            elif terminated_tried and (proc.poll() is None or _pgid_alive(proc.pid)):
                cleanup_ok = proc.poll() is not None and not _pgid_alive(proc.pid)
        if not cleanup_ok:
            aborted = True
            if abort_reason is None:
                abort_reason = "cleanup_failed_group_still_alive"
            elif "cleanup_failed_group_still_alive" not in abort_reason:
                abort_reason = f"{abort_reason};cleanup_failed_group_still_alive"
            if returncode == 0:
                returncode = EXIT_RESOURCE_ABORT
            surviving_pgid = proc.pid if proc is not None else 0
            print(
                f"bench_guard: ERROR: process group {surviving_pgid} still alive after SIGKILL; "
                "marking run aborted and GPU lease dirty",
                file=sys.stderr,
            )
            if lease is not None and surviving_pgid > 0:
                lease.mark_dirty(surviving_pgid)
        elif lease is not None:
            lease.mark_clean()
        if lease is not None:
            lease.release()

    elapsed_sec = time.monotonic() - start
    summary = GuardSummary(
        command=list(command),
        returncode=returncode,
        aborted=aborted,
        abort_reason=abort_reason,
        elapsed_sec=round(elapsed_sec, 6),
        lease_wait_sec=round(lease_wait, 6),
        samples=samples,
        peak_group_phys_footprint_bytes=peak_phys,
        peak_group_resident_bytes=peak_res,
        baseline_swap_used_bytes=baseline_swap_used,
        peak_swap_used_bytes=peak_swap_used,
        peak_swap_delta_bytes=peak_swap_delta,
        iogpu_wired_limit_bytes=iogpu_limit,
    )

    intervals: list[tuple[float, float]] = []
    tokens: int | None = None
    if decode_intervals_json and os.path.exists(decode_intervals_json):
        ivs, toks = load_decode_intervals_json(decode_intervals_json)
        intervals.extend(ivs)
        if toks is not None:
            tokens = (tokens or 0) + toks
    if events_jsonl and os.path.exists(events_jsonl):
        ivs, toks = load_decode_events_jsonl(events_jsonl)
        intervals.extend(ivs)
        if toks is not None:
            tokens = (tokens or 0) + toks
    if intervals:
        union_s = decode_union_seconds(intervals)
        summary.decode_union_sec = round(union_s, 6)
        summary.decode_interval_count = len(intervals)
        summary.total_output_tokens = tokens
        if tokens is not None and union_s > 0.0:
            summary.aggregate_decode_tps = round(tokens / union_s, 4)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a benchmark under a cross-worktree GPU lease and Darwin footprint/swap watchdog."
    )
    p.add_argument(
        "--lock-file",
        default=DEFAULT_LOCK_PATH,
        help="Path to the shared cross-worktree flock GPU lease file.",
    )
    p.add_argument(
        "--no-lock",
        action="store_true",
        help="Skip acquiring the cross-worktree GPU lease.",
    )
    p.add_argument(
        "--lock-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for the GPU lease before failing (default: 600).",
    )
    p.add_argument(
        "--max-footprint-gb",
        type=float,
        default=None,
        help="Abort child process group if combined ri_phys_footprint exceeds this many GiB.",
    )
    p.add_argument(
        "--max-swap-delta-mb",
        type=float,
        default=None,
        help="Abort child process group if host vm.swapusage grows by more than this many MiB.",
    )
    p.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Hard wall-clock timeout in seconds for the child process group.",
    )
    p.add_argument(
        "--poll-ms",
        type=int,
        default=100,
        help="Watchdog sampling cadence in milliseconds (default: 100).",
    )
    p.add_argument(
        "--kill-grace-sec",
        type=float,
        default=3.0,
        help="Grace period between SIGTERM and SIGKILL on abort (default: 3.0).",
    )
    p.add_argument(
        "--decode-intervals-json",
        default=None,
        help="Optional JSON file of decode [start, end] intervals for decode_union_seconds.",
    )
    p.add_argument(
        "--events-jsonl",
        default=None,
        help="Optional JSONL trace containing decode_start/decode_end intervals.",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="Write the GuardSummary JSON to this path.",
    )
    p.add_argument(
        "--print-json",
        action="store_true",
        help="Print the GuardSummary JSON to stderr on completion.",
    )
    p.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (prefix with `--`).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command to execute (pass `-- <command> ...`)")

    max_fp = (
        int(args.max_footprint_gb * GIB)
        if args.max_footprint_gb is not None
        else None
    )
    max_swap = (
        int(args.max_swap_delta_mb * MIB)
        if args.max_swap_delta_mb is not None
        else None
    )

    try:
        summary = run_guarded(
            cmd,
            max_footprint_bytes=max_fp,
            max_swap_delta_bytes=max_swap,
            timeout_sec=args.timeout_sec,
            poll_sec=max(0.01, args.poll_ms / 1000.0),
            kill_grace_sec=args.kill_grace_sec,
            lock_path=None if args.no_lock else args.lock_file,
            lock_timeout_sec=args.lock_timeout,
            decode_intervals_json=args.decode_intervals_json,
            events_jsonl=args.events_jsonl,
        )
    except (LeaseTimeoutError, LeaseStateError) as exc:
        print(f"bench_guard: {exc}", file=sys.stderr)
        return EXIT_LEASE_TIMEOUT

    payload = json.dumps(summary.to_dict(), indent=2, sort_keys=True)
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    if args.print_json:
        print(payload, file=sys.stderr)
    return summary.returncode


if __name__ == "__main__":
    raise SystemExit(main())
