"""Effective CPU and memory budgets (FR-RES-01, spec section 10.2).

Linux: CPU affinity, cgroup v2/v1 CPU quota and memory limit, PSI.  macOS: ``os.cpu_count`` and
``sysctl hw.memsize``.  Windows: ``os.cpu_count`` and ``GlobalMemoryStatusEx`` (best effort).
A quantity that cannot be determined is ``None`` with the reason in ``unknown``; budgets then
fall back to conservative values (CPU 1; no memory-based admission).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union


@dataclass
class Resources:
    platform: str
    cpu_count: Optional[int]            # os.cpu_count(): all CPUs of the host
    cpus_allowed: Optional[int]         # affinity / process_cpu_count
    cpu_quota: Optional[float]          # cgroup quota in CPUs, None = unlimited or unknown
    cpu_eff: int                        # effective CPUs, at least 1
    memory_bytes: Optional[int]
    memory_source: Optional[str]
    pressure: Optional[Dict[str, float]]
    unknown: Dict[str, str] = field(default_factory=dict)

    def to_dict(self, cpu_reserve: Union[str, int] = "auto") -> Dict[str, Any]:
        reserve = cpu_reserve_for(self.cpu_eff, cpu_reserve)
        return {
            "schema": 1,
            "platform": self.platform,
            "cpu_count": self.cpu_count,
            "cpus_allowed": self.cpus_allowed,
            "cpu_quota": self.cpu_quota,
            "cpu_eff": self.cpu_eff,
            "cpu_reserve": reserve,
            "cpu_permits": cpu_permits(self.cpu_eff, cpu_reserve),
            "memory_bytes": self.memory_bytes,
            "memory_source": self.memory_source,
            "pressure": self.pressure,
            "unknown": dict(self.unknown),
        }


def cpu_reserve_for(cpu_eff: int, reserve: Union[str, int] = "auto") -> int:
    """``auto`` reserves one CPU when ``cpu_eff >= 4`` (section 10.3)."""
    if reserve == "auto":
        return 1 if cpu_eff >= 4 else 0
    return int(reserve)


def cpu_permits(cpu_eff: int, reserve: Union[str, int] = "auto") -> int:
    """CPU permits: ``cpu_eff`` minus the reserve, never below 1."""
    return max(1, cpu_eff - cpu_reserve_for(cpu_eff, reserve))


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="ascii", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _cgroup_dirs(root: str) -> list:
    """cgroup v2 directories to try: the process's own path first, then the mount root."""
    base = os.path.join(root, "sys/fs/cgroup")
    dirs = []
    own = _read(os.path.join(root, "proc/self/cgroup"))
    for line in (own or "").splitlines():
        if line.startswith("0::"):
            relative = line[3:].strip().lstrip("/")
            if relative:
                dirs.append(os.path.join(base, relative))
    dirs.append(base)
    return dirs


def _cpu_quota(root: str) -> Optional[float]:
    for folder in _cgroup_dirs(root):                         # v2: "max 100000" | "200000 100000"
        text = _read(os.path.join(folder, "cpu.max"))
        if text:
            parts = text.split()
            if len(parts) == 2 and parts[0] != "max":
                try:
                    return int(parts[0]) / int(parts[1])
                except (ValueError, ZeroDivisionError):
                    pass
            return None
    for folder in ("cpu", "cpu,cpuacct"):                     # v1
        base = os.path.join(root, "sys/fs/cgroup", folder)
        quota, period = _read(os.path.join(base, "cpu.cfs_quota_us")), \
            _read(os.path.join(base, "cpu.cfs_period_us"))
        if quota is not None and period is not None:
            try:
                if int(quota) > 0 and int(period) > 0:
                    return int(quota) / int(period)
            except ValueError:
                pass
            return None
    return None


def _mem_total(root: str) -> Optional[int]:
    for line in (_read(os.path.join(root, "proc/meminfo")) or "").splitlines():
        if line.startswith("MemTotal:"):
            try:
                return int(line.split()[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def _linux_memory(root: str):
    total = _mem_total(root)
    limit, source = None, None
    for folder in _cgroup_dirs(root):
        text = _read(os.path.join(folder, "memory.max"))
        if text is not None:
            source = "cgroup v2 memory.max"
            limit = int(text) if text.isdigit() else None
            break
    else:
        text = _read(os.path.join(root, "sys/fs/cgroup/memory/memory.limit_in_bytes"))
        if text is not None and text.isdigit():
            source, limit = "cgroup v1 memory.limit_in_bytes", int(text)
    if limit is not None and (total is None or limit < total):
        return limit, source
    if total is not None:
        return total, "/proc/meminfo MemTotal"
    return None, None


def _pressure(root: str) -> Optional[Dict[str, float]]:
    out: Dict[str, float] = {}
    for resource in ("cpu", "memory"):
        for line in (_read(os.path.join(root, "proc/pressure", resource)) or "").splitlines():
            kind, _, rest = line.partition(" ")
            for item in rest.split():
                name, _, number = item.partition("=")
                if name == "avg10":
                    try:
                        out[f"{resource}_{kind}_avg10"] = float(number)
                    except ValueError:
                        pass
    return out or None


def _darwin_memory() -> Optional[int]:
    try:
        text = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                              timeout=5, check=True).stdout.strip()
        return int(text)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _windows_memory() -> Optional[int]:
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong),
                        ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_ext", ctypes.c_ulonglong)]

        status = _Status()
        status.length = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore
            return int(status.total_phys)
    except Exception:
        pass
    return None


def discover(root: str = "/", *, system: Optional[str] = None,
             cpu_count: Optional[int] = None, allowed: Optional[int] = None) -> Resources:
    """Discover budgets.  ``root`` is the filesystem root read on Linux (tests pass a fixture
    tree); ``system``, ``cpu_count`` and ``allowed`` override detection."""
    system = system or sys.platform
    unknown: Dict[str, str] = {}
    cpus = cpu_count if cpu_count is not None else os.cpu_count()
    if cpus is None:
        unknown["cpu_count"] = "os.cpu_count() returned None"

    if allowed is None:
        if hasattr(os, "process_cpu_count") and root == "/":
            allowed = os.process_cpu_count()                  # 3.13+, honours affinity
        elif system.startswith("linux") and root == "/" and hasattr(os, "sched_getaffinity"):
            allowed = len(os.sched_getaffinity(0))
        else:
            allowed = cpus
    if allowed is None:
        unknown["cpus_allowed"] = "no CPU count available"

    quota = None
    memory, source, pressure = None, None, None
    if system.startswith("linux"):
        quota = _cpu_quota(root)
        memory, source = _linux_memory(root)
        pressure = _pressure(root)
        if pressure is None:
            unknown["pressure"] = "/proc/pressure not available"
    elif system == "darwin":
        memory, source = _darwin_memory(), "sysctl hw.memsize"
        unknown["pressure"] = "not available on macOS"
    elif system in ("win32", "cygwin"):
        memory, source = _windows_memory(), "GlobalMemoryStatusEx"
        unknown["pressure"] = "not available on Windows"
    else:
        unknown["pressure"] = f"not supported on {system}"
    if memory is None:
        unknown["memory_bytes"] = "could not be determined; no memory-based admission"
        source = None

    effective = allowed if allowed else 1
    if quota is not None:
        effective = min(effective, math.ceil(quota))
    return Resources(platform=system, cpu_count=cpus, cpus_allowed=allowed,
                     cpu_quota=quota, cpu_eff=max(1, effective), memory_bytes=memory,
                     memory_source=source, pressure=pressure, unknown=unknown)
