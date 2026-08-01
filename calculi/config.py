"""
calculi/config.py
~~~~~~~~~~~~~~~~~
Runs configuration — GPU / CPU / parallelism credentials.
"""
import os
import multiprocessing


class _RunsConfig:
    """Global settings for Calculi runs."""

    def __init__(self):
        self._gpu_enabled    = os.getenv("CALCULI_GPU", "0") == "1"
        self._parallel_backend = os.getenv("CALCULI_BACKEND", "threads")
        self._max_workers    = int(os.getenv("CALCULI_WORKERS",
                                              min(multiprocessing.cpu_count(), 8)))
        self._precision      = os.getenv("CALCULI_PRECISION", "float32")

    # ── properties ─────────────────────────────────────────────────────
    @property
    def gpu(self):
        return self._gpu_enabled

    @gpu.setter
    def gpu(self, v):
        self._gpu_enabled = bool(v)

    @property
    def backend(self):
        return self._parallel_backend  # "threads" | "processes"

    @backend.setter
    def backend(self, v):
        self._parallel_backend = v

    @property
    def max_workers(self):
        return self._max_workers

    @max_workers.setter
    def max_workers(self, v):
        self._max_workers = int(v)

    @property
    def precision(self):
        return self._precision  # "float16" | "float32" | "float64"

    @precision.setter
    def precision(self, v):
        self._precision = v

    def __repr__(self):
        return (
            f"RunsConfig("
            f"gpu={self._gpu_enabled}, "
            f"backend={self._parallel_backend}, "
            f"workers={self._max_workers}, "
            f"precision={self._precision})"
        )


RunsConfig = _RunsConfig()
