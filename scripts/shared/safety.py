"""Memory guards for MLX jobs on the 36 GB M3 Max.

An unbounded training step once filled swap and kernel-panicked the machine.
Call guard() at the top of every GPU script, BEFORE loading a model.
"""

import mlx.core as mx

GB = 1024**3


def guard(mem_gb: float = 18, cache_gb: float = 4):
    mx.set_memory_limit(int(mem_gb * GB))   # allocations beyond this raise instead of swapping
    mx.set_cache_limit(int(cache_gb * GB))
    mx.set_wired_limit(0)


def peak_gb() -> float:
    return mx.get_peak_memory() / GB
