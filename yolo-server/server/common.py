from __future__ import annotations

import bisect
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Generic, Iterable, Optional, TypeVar

T = TypeVar("T")


def load_yaml_config(path: Optional[str]) -> dict:
    """Load a YAML file into a dict. Returns {} when path is falsy."""
    if not path:
        return {}
    import yaml  # lazy — PyYAML
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path!r} must be a YAML mapping, got {type(data).__name__}")
    return data


def cfg_get(data: dict, dotted: str, default: Any = None) -> Any:
    """Read `a.b.c` from a nested dict; return default when any segment is missing."""
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def cfg_resolve(cli_value: Any, data: dict, dotted: str, default: Any) -> Any:
    """Precedence: CLI > YAML > default. CLI value sentinel is None."""
    if cli_value is not None:
        return cli_value
    val = cfg_get(data, dotted, None)
    if val is not None:
        return val
    return default


class LatestSlot(Generic[T]):
    """Queue depth = 1. New writes overwrite the unread item.

    Per doc §4: "队列深度为 1 或很小 / 最新帧优先 / 过期帧丢弃". Use this
    between pipeline stages whenever only the most-recent item matters.
    """

    __slots__ = ("_value", "_lock", "_event", "_closed")

    def __init__(self) -> None:
        self._value: Optional[T] = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._closed = False

    def put(self, value: T) -> None:
        with self._lock:
            self._value = value
            self._event.set()

    def get(self, timeout: Optional[float] = None) -> Optional[T]:
        if not self._event.wait(timeout=timeout):
            return None
        with self._lock:
            value = self._value
            self._value = None
            self._event.clear()
            return value

    def peek(self) -> Optional[T]:
        with self._lock:
            return self._value

    def close(self) -> None:
        self._closed = True
        self._event.set()

    @property
    def closed(self) -> bool:
        return self._closed


@dataclass(slots=True)
class LatencySnapshot:
    name: str
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


class LatencyStat:
    """Rolling latency window with P50/P95/P99 readout. No numpy required."""

    __slots__ = ("name", "_window", "_capacity", "_lock")

    def __init__(self, name: str, capacity: int = 512) -> None:
        self.name = name
        self._window: deque[float] = deque(maxlen=capacity)
        self._capacity = capacity
        self._lock = threading.Lock()

    def record_ms(self, ms: float) -> None:
        if ms < 0:
            return
        with self._lock:
            self._window.append(ms)

    def record_ns(self, start_ns: int, end_ns: int) -> None:
        self.record_ms((end_ns - start_ns) / 1_000_000.0)

    def snapshot(self) -> LatencySnapshot:
        with self._lock:
            data = sorted(self._window)
        if not data:
            return LatencySnapshot(self.name, 0, 0.0, 0.0, 0.0, 0.0)
        return LatencySnapshot(
            name=self.name,
            count=len(data),
            p50_ms=_percentile(data, 0.50),
            p95_ms=_percentile(data, 0.95),
            p99_ms=_percentile(data, 0.99),
            max_ms=data[-1],
        )


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0.0:
        return sorted_values[0]
    if q >= 1.0:
        return sorted_values[-1]
    idx = bisect.bisect_left(
        [i / (len(sorted_values) - 1 or 1) for i in range(len(sorted_values))], q
    )
    idx = min(idx, len(sorted_values) - 1)
    return sorted_values[idx]


class MetricsRegistry:
    """Bundle of named LatencyStats with a single one-line dump."""

    def __init__(self, names: Iterable[str], capacity: int = 512) -> None:
        self._stats: dict[str, LatencyStat] = {
            name: LatencyStat(name, capacity=capacity) for name in names
        }

    def __getitem__(self, name: str) -> LatencyStat:
        return self._stats[name]

    def record_ms(self, name: str, ms: float) -> None:
        self._stats[name].record_ms(ms)

    def record_ns(self, name: str, start_ns: int, end_ns: int) -> None:
        self._stats[name].record_ns(start_ns, end_ns)

    def format_line(self) -> str:
        parts = []
        for stat in self._stats.values():
            snap = stat.snapshot()
            parts.append(
                f"{snap.name}:p50={snap.p50_ms:.1f}/p95={snap.p95_ms:.1f}/p99={snap.p99_ms:.1f}ms"
            )
        return " ".join(parts)
