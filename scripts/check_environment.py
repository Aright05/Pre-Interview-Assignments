"""Environment verification script for the Offline Multilingual Agriculture Assistant.

Checks Python version, core ML dependencies, CUDA availability (without crashing
if unavailable), and system RAM where supported.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib
import os
import platform
import sys
from typing import Optional


@dataclass
class CheckResult:
    """Represents a single environment check outcome."""

    name: str
    status: str  # "OK" | "WARN" | "MISSING"
    detail: str


def check_python_version() -> CheckResult:
    """Verify the active Python interpreter version against Python 3.11."""
    major, minor, micro = sys.version_info[:3]
    version_str = f"{major}.{minor}.{micro}"
    if (major, minor) == (3, 11):
        return CheckResult("Python Version", "OK", f"{version_str} (matches target 3.11)")
    return CheckResult(
        "Python Version",
        "WARN",
        f"{version_str} detected (project targets Python 3.11)",
    )


def check_package(import_name: str, display_name: str) -> tuple[CheckResult, Optional[object]]:
    """Safely import a package and return its version if installed."""
    try:
        module = importlib.import_module(import_name)
    except ImportError:
        return CheckResult(display_name, "MISSING", "Not installed"), None
    except Exception as exc:
        return CheckResult(display_name, "WARN", f"Import failed: {exc}"), None

    version = getattr(module, "__version__", "installed (version unknown)")
    return CheckResult(display_name, "OK", f"v{version}" if not str(version).startswith("v") else str(version)), module


def check_cuda(torch_module: Optional[object]) -> CheckResult:
    """Check CUDA availability safely without crashing if GPU/CUDA is absent."""
    if torch_module is None:
        return CheckResult("CUDA Availability", "WARN", "Skipped (PyTorch not installed)")

    try:
        is_available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        return CheckResult("CUDA Availability", "WARN", f"Check error: {exc}")

    if not is_available:
        return CheckResult("CUDA Availability", "WARN", "Unavailable (CPU mode will be used)")

    try:
        device_count = torch_module.cuda.device_count()
        device_name = torch_module.cuda.get_device_name(0) if device_count > 0 else "Unknown GPU"
        return CheckResult(
            "CUDA Availability",
            "OK",
            f"Available ({device_count} device(s), primary: {device_name})",
        )
    except Exception as exc:
        return CheckResult("CUDA Availability", "WARN", f"Available, device query failed: {exc}")


def get_system_memory_gb() -> Optional[tuple[float, float]]:
    """Return (available_gb, total_gb) if supported on the host OS, else None."""
    # Prefer psutil if installed
    try:
        psutil = importlib.import_module("psutil")
        mem = psutil.virtual_memory()
        gb = 1024**3
        return (mem.available / gb, mem.total / gb)
    except Exception:
        pass

    # Windows fallback using Win32 GlobalMemoryStatusEx
    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024**3
                return (stat.ullAvailPhys / gb, stat.ullTotalPhys / gb)
        except Exception:
            return None

    # POSIX /proc/meminfo fallback
    if os.path.exists("/proc/meminfo"):
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val = parts[1].strip().split()[0]
                        info[key] = int(val)
            if "MemTotal" in info and "MemAvailable" in info:
                kb_to_gb = 1024**2
                return (info["MemAvailable"] / kb_to_gb, info["MemTotal"] / kb_to_gb)
        except Exception:
            return None

    return None


def check_system_memory() -> CheckResult:
    """Report available and total system memory if supported."""
    mem = get_system_memory_gb()
    if mem is None:
        return CheckResult("System Memory", "WARN", "Memory detection not supported on this environment")
    avail_gb, total_gb = mem
    return CheckResult("System Memory", "OK", f"{avail_gb:.2f} GB available / {total_gb:.2f} GB total")


def main() -> int:
    """Run all environment checks and print a formatted report."""
    print("Environment Verification - Offline Multilingual Agriculture Assistant")
    print("=" * 72)

    results: list[CheckResult] = [check_python_version()]

    torch_result, torch_module = check_package("torch", "PyTorch")
    results.append(torch_result)
    results.append(check_cuda(torch_module))

    for import_name, display_name in [
        ("transformers", "Transformers"),
        ("pandas", "Pandas"),
        ("faiss", "FAISS"),
    ]:
        pkg_result, _ = check_package(import_name, display_name)
        results.append(pkg_result)

    results.append(check_system_memory())

    for item in results:
        print(f"[{item.status:<7}] {item.name:<20}: {item.detail}")

    missing_count = sum(1 for item in results if item.status == "MISSING")
    print("-" * 72)
    if missing_count > 0:
        print(
            f"Summary: {missing_count} required package(s) missing. "
            "Install via: pip install -r requirements.txt"
        )
        return 1

    print("Summary: Core environment checks completed with no missing packages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
