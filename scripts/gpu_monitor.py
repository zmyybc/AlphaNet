"""Optional high-frequency NVML memory trace, restricted to one GPU UUID.

The samples include the driver and all clients of this GPU. The time
between samples can be longer than the requested interval. A maximum
from a finite trace is a lower bound on the true instantaneous peak.
"""

import ctypes as ct
import os
import re
import threading
import time


class Memory(ct.Structure):
    _fields_ = [
        ("version", ct.c_uint),
        ("total", ct.c_ulonglong),
        ("reserved", ct.c_ulonglong),
        ("free", ct.c_ulonglong),
        ("used", ct.c_ulonglong),
    ]


def ok(status):
    if status:
        raise RuntimeError(f"NVML query failed with code {status}")


class Trace:
    def __init__(self, path, ms):
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            raise ValueError("For NVML sampling set CUDA_VISIBLE_DEVICES to one full GPU UUID")
        if not 10 <= ms <= 10000:
            raise ValueError("Set a 10 to 10000 millisecond interval")
        self.device = ct.c_void_p()
        self.lib = lib = ct.CDLL("libnvidia-ml.so.1")
        self.ms = ms
        self.path = path
        self.worker = None
        self.error = None
        self.rows = []
        self.stop = threading.Event()
        lib.nvmlDeviceGetHandleByUUID.argtypes = [ct.c_char_p, ct.POINTER(ct.c_void_p)]
        lib.nvmlDeviceGetMemoryInfo_v2.argtypes = [ct.c_void_p, ct.POINTER(Memory)]
        ok(lib.nvmlInit_v2())
        try:
            ok(lib.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), ct.byref(self.device)))
            self.measure()
            with path.open("x", encoding="ascii") as f:
                f.write(
                    "step,relative_ns,used_bytes,reserved_bytes,total_bytes,free_bytes,raw_used_bytes\n"
                )
        except BaseException:
            lib.nvmlShutdown()
            raise

    def measure(self):
        info = Memory()
        info.version = ct.sizeof(info) | (2 << 24)
        ok(self.lib.nvmlDeviceGetMemoryInfo_v2(self.device, ct.byref(info)))
        # Compare with nvidia-smi's memory.used, excluding memory.reserved.
        # Preserve all native fields so the accounting is independently auditable.
        live = int(info.total - info.free - info.reserved)
        if (
            info.total <= 0
            or info.used > info.total
            or live < 0
            or min(abs(live - info.used), abs(live + info.reserved - info.used)) > 2**20
        ):
            raise ValueError("Invalid device memory data")
        return time.monotonic_ns(), live, info.reserved, info.total, info.free, info.used

    def poll(self):
        try:
            while not self.stop.wait(self.ms * 0.001):
                self.rows.append(self.measure())
        except Exception as error:
            self.error = str(error)

    def begin(self):
        if self.worker is not None:
            raise RuntimeError("Trace already active")
        self.stop.clear()
        self.rows = [self.measure()]
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.worker.start()

    def end(self, step):
        if self.worker is None:
            raise RuntimeError("Trace not started")
        self.stop.set()
        self.worker.join()
        self.worker = None
        self.rows.append(self.measure())
        start = self.rows[0][0]
        with self.path.open("a", encoding="ascii") as f:
            for ts, used, res, total, free, raw in self.rows:
                f.write(f"{step},{ts - start},{used},{res},{total},{free},{raw}\n")
        gaps = [(y[0] - x[0]) * 1.0e-6 for x, y in zip(self.rows, self.rows[1:])]
        return dict(
            file=self.path.name,
            interval_ms=self.ms,
            samples=len(self.rows),
            device_peak_bytes=max(row[1] for row in self.rows),
            reserved_by_driver_bytes=max(row[2] for row in self.rows),
            peak_including_reserved_bytes=max(row[3] - row[4] for row in self.rows),
            duration_s=(self.rows[-1][0] - start) * 1.0e-9,
            longest_gap_ms=max(gaps),
            error=self.error,
        )

    def close(self):
        if self.worker is not None:
            self.stop.set()
            self.worker.join()
            self.worker = None
        ok(self.lib.nvmlShutdown())


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--ms", type=int, default=50)
    a = parser.parse_args()
    trace = Trace(a.output, a.ms)
    try:
        trace.begin()
        time.sleep(a.duration)
        data = trace.end(0)
        print(data)
        if data["error"] or data["samples"] < 2:
            raise RuntimeError("Incomplete trace")
    finally:
        trace.close()
