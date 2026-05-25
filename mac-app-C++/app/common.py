from __future__ import annotations

import bisect
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Generic, Iterable, Literal, Optional, TypeVar, Union

T = TypeVar("T")

# Metric value kinds. Each kind picks the unit suffix and float precision used
# by MetricsRegistry.format_line — so a 0..1 confidence score doesn't get
# printed with a misleading "ms" tail. "count" is special: those metrics go
# into a windowed Counter (cleared on each format_line read) instead of into a
# rolling-window distribution.
StatKind = Literal["latency_ms", "distance_px", "ratio", "score", "count"]

_UNITS: dict[str, str] = {
    "latency_ms": "ms",
    "distance_px": "px",
    "ratio": "",
    "score": "",
    "count": "",
}
_FORMATS: dict[str, str] = {
    "latency_ms": ".1f",
    "distance_px": ".1f",
    "ratio": ".2f",
    "score": ".2f",
}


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
class StatSpec:
    """Declarative metric definition. `kind` decides the unit suffix and float
    precision in `MetricsRegistry.format_line`. Use it when constructing a
    registry: any element of the `specs` iterable can also be a bare string
    (= latency_ms) for back-compat with the original all-ms call sites.
    """

    name: str
    kind: StatKind = "latency_ms"

    @property
    def unit(self) -> str:
        return _UNITS.get(self.kind, "")


@dataclass(slots=True)
class LatencySnapshot:
    name: str
    count: int
    p50: float
    p95: float
    p99: float
    max: float
    kind: StatKind = "latency_ms"


class LatencyStat:
    """Rolling-window distribution stat. Despite the legacy name, this aggregates
    any non-negative scalar (ms latency, px distance, 0..1 score) — the `kind`
    on the StatSpec / snapshot carries the unit so format_line labels it
    correctly. No numpy required.
    """

    __slots__ = ("name", "kind", "_window", "_capacity", "_lock")

    def __init__(self, name: str, kind: StatKind = "latency_ms", capacity: int = 512) -> None:
        self.name = name
        self.kind = kind
        self._window: deque[float] = deque(maxlen=capacity)
        self._capacity = capacity
        self._lock = threading.Lock()

    def record_value(self, value: float) -> None:
        if value < 0:
            return
        with self._lock:
            self._window.append(value)

    # Back-compat alias for ms callers — semantically identical to record_value.
    def record_ms(self, ms: float) -> None:
        self.record_value(ms)

    def record_ns(self, start_ns: int, end_ns: int) -> None:
        self.record_value((end_ns - start_ns) / 1_000_000.0)

    def snapshot(self) -> LatencySnapshot:
        with self._lock:
            data = sorted(self._window)
        if not data:
            return LatencySnapshot(self.name, 0, 0.0, 0.0, 0.0, 0.0, self.kind)
        return LatencySnapshot(
            name=self.name,
            count=len(data),
            p50=_percentile(data, 0.50),
            p95=_percentile(data, 0.95),
            p99=_percentile(data, 0.99),
            max=data[-1],
            kind=self.kind,
        )


class WindowedCounter:
    """Event counter cleared on each `consume()`.

    Cumulative counts are uninformative in a periodic log line (the number
    just keeps growing); `consume()` returns the count accumulated since the
    last read, so each `[metrics] …` line reports per-interval activity.
    """

    __slots__ = ("name", "_count", "_lock")

    def __init__(self, name: str) -> None:
        self.name = name
        self._count = 0
        self._lock = threading.Lock()

    def add(self, n: int = 1) -> None:
        with self._lock:
            self._count += n

    def peek(self) -> int:
        with self._lock:
            return self._count

    def consume(self) -> int:
        with self._lock:
            value = self._count
            self._count = 0
            return value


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
    """Bundle of named distribution stats + windowed counters with a single
    one-line dump. Each entry is declared via a `StatSpec` (or a bare string
    for the default `latency_ms` kind). The kind determines unit / format and
    whether the metric is windowed-distribution or windowed-count.
    """

    def __init__(
        self,
        specs: Iterable[Union[StatSpec, str]],
        capacity: int = 512,
    ) -> None:
        self._stats: dict[str, LatencyStat] = {}
        self._counters: dict[str, WindowedCounter] = {}
        for raw in specs:
            spec = StatSpec(raw) if isinstance(raw, str) else raw
            if spec.kind == "count":
                self._counters[spec.name] = WindowedCounter(spec.name)
            else:
                self._stats[spec.name] = LatencyStat(spec.name, spec.kind, capacity=capacity)

    def __getitem__(self, name: str) -> LatencyStat:
        return self._stats[name]

    def record_ms(self, name: str, ms: float) -> None:
        self._stats[name].record_ms(ms)

    def record_value(self, name: str, value: float) -> None:
        self._stats[name].record_value(value)

    def record_ns(self, name: str, start_ns: int, end_ns: int) -> None:
        self._stats[name].record_ns(start_ns, end_ns)

    def increment(self, name: str, n: int = 1) -> None:
        self._counters[name].add(n)

    def format_line(self) -> str:
        """One-line metrics dump. Stats with no samples in the current window
        and counters at 0 are skipped so the log stays readable.

        Side effect: consumes (resets) every counter so the next call reports
        per-interval activity. This makes the registry stateful — only the
        periodic logger should call format_line.
        """
        parts: list[str] = []
        for stat in self._stats.values():
            snap = stat.snapshot()
            if snap.count == 0:
                continue
            fmt = _FORMATS.get(snap.kind, ".1f")
            unit = _UNITS.get(snap.kind, "")
            parts.append(
                f"{snap.name}:p50={snap.p50:{fmt}}/p95={snap.p95:{fmt}}/p99={snap.p99:{fmt}}{unit}"
            )
        for counter in self._counters.values():
            n = counter.consume()
            if n == 0:
                continue
            parts.append(f"{counter.name}:count={n}")
        return " ".join(parts)
