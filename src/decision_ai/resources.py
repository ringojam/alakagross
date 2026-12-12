"""CPU / memory sampling during benchmarks (psutil, from inside the agent container).

- `system_cpu_percent`: /proc/stat is not namespaced, so inside the container this
  is host-wide CPU utilisation (includes the Showdown container).
- `agent_*`: this Python process (agent side only).
- `system_mem_used_mb`: host memory in use (/proc/meminfo is host-wide as well).
Per-container figures for Showdown must be taken from the host (`docker stats`,
see scripts/benchmark_matrix.sh).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field
from typing import Any

import psutil


@dataclass
class ResourceSampler:
    interval_s: float = 1.0
    samples: list[dict[str, float]] = field(default_factory=list)
    _task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        proc = psutil.Process()
        proc.cpu_percent(None)
        psutil.cpu_percent(None)
        t0 = time.perf_counter()
        while True:
            await asyncio.sleep(self.interval_s)
            vm = psutil.virtual_memory()
            self.samples.append(
                {
                    "t_s": round(time.perf_counter() - t0, 3),
                    "system_cpu_percent": psutil.cpu_percent(None),
                    "agent_cpu_percent": proc.cpu_percent(None),
                    "agent_rss_mb": proc.memory_info().rss / 2**20,
                    "system_mem_used_mb": (vm.total - vm.available) / 2**20,
                }
            )

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"samples": 0}

        def stat(key: str) -> dict[str, float]:
            xs = [s[key] for s in self.samples]
            return {"mean": round(sum(xs) / len(xs), 2), "max": round(max(xs), 2)}

        return {
            "samples": len(self.samples),
            "interval_s": self.interval_s,
            "cpu_count_logical": psutil.cpu_count(),
            "system_cpu_percent": stat("system_cpu_percent"),
            "agent_cpu_percent": stat("agent_cpu_percent"),
            "agent_rss_mb": stat("agent_rss_mb"),
            "system_mem_used_mb": stat("system_mem_used_mb"),
        }
