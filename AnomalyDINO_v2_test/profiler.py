"""
COMP 4610SEF Final Year Project
Memory-Efficient Few-Shot Anomaly Detection with DINOv2
Module: System & Memory Bank Profiler (Proposal Section 4.1.3)
Author: Chan Wai Nok
"""

import time
import tracemalloc
import torch
from typing import Callable, Tuple, Dict, Any

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class MemoryBankProfiler:
    """
    Measures wall-clock execution latency (ms), tensor memory footprint (MB),
    peak GPU VRAM (MB), and host RAM (MB) following Proposal Section 4.1.3.
    """

    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def tensor_storage_mb(tensor: torch.Tensor) -> float:
        return (tensor.numel() * tensor.element_size()) / (1024 ** 2)

    def _get_host_ram_mb(self) -> float:
        if HAS_PSUTIL:
            return psutil.Process().memory_info().rss / (1024 ** 2)
        current, peak = tracemalloc.get_traced_memory()
        return max(current, peak) / (1024 ** 2)

    def profile_call(self, func: Callable, *args, **kwargs) -> Tuple[Any, Dict[str, float]]:
        if not HAS_PSUTIL and not tracemalloc.is_tracing():
            tracemalloc.start()

        start_ram_mb = self._get_host_ram_mb()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        result = func(*args, **kwargs)

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_vram_mb = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        end_ram_mb = self._get_host_ram_mb()

        stats = {
            "latency_ms": round(elapsed_ms, 3),
            "peak_gpu_vram_mb": round(peak_vram_mb, 2),
            "peak_host_ram_mb": round(max(start_ram_mb, end_ram_mb), 2),
        }
        return result, stats
