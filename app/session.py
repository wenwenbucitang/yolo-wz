"""Thread-safe UI settings, frame invalidation and interruptible capture pacing."""

from dataclasses import dataclass
from threading import Condition, Event

from server.protocol import ControlPacket, VideoPacket, now_ns

from .diagnostics import Diagnostics
from .recoil import CompensationPlan


@dataclass(frozen=True, slots=True)
class Settings:
    conf: float | None = None
    speed_x: float = 1.0
    speed_y: float = 1.0
    fps: float = 60.0

    def __post_init__(self):
        if self.conf is not None and not 0.01 <= self.conf <= 1:
            raise ValueError("conf must be 0.01..1")
        if not (0 <= self.speed_x <= 1 and 0 <= self.speed_y <= 1):
            raise ValueError("speed_x and speed_y must be 0..1")
        if not 1 <= self.fps <= 240:
            raise ValueError("FPS must be 1..240")


class Session:
    def __init__(self, settings, stop=None):
        self.settings = settings
        self.stop = stop or Event()
        self.condition = Condition()
        self.paused = False
        self.cutoff = 0
        self.error = None
        self.ready = False
        self.replay_finished = False
        self.backend: tuple[str, str] | None = None
        self.degraded = False
        self.latest = None
        self.lock_since_ns = 0
        self.pointer_status = "仅观察"
        self.pointer_moves = 0
        self.compensation: CompensationPlan | None = None
        self.compensation_result = ("等待按键", 0, (0, 0))
        self.on_controls = False
        self.capture_fps = 0.0
        self.replay_fps = 0.0
        self.replay_total = 0
        self.replay_frame = 0
        self.diagnostics = Diagnostics()
        self._preview_enabled = False
        self.preview: tuple[VideoPacket, ControlPacket] | None = None
        self._next_preview_ns = 0

    @property
    def preview_enabled(self):
        return self._preview_enabled

    @preview_enabled.setter
    def preview_enabled(self, enabled):
        with self.condition:
            self._preview_enabled = bool(enabled)
            if not enabled:
                self.preview = None

    def publish_preview(self, frame, control, end_ns):
        """Hand off one matching pair by reference. Rendering lives on the UI thread."""
        if not self._preview_enabled or end_ns < self._next_preview_ns:
            return
        with self.condition:
            if self._preview_enabled and self.accepts(frame.timestamp_capture_ns):
                self.preview = frame, control
                self._next_preview_ns = end_ns + 125_000_000

    def _invalidate(self):
        self.cutoff = now_ns()
        self.preview = None
        self.compensation_result = ("等待按键", 0, (0, 0))
        self.diagnostics.break_series()

    def set_compensation(self, plan: CompensationPlan | None):
        with self.condition:
            if self.stop.is_set():
                return
            self.compensation = plan
            self.compensation_result = ("等待按键", 0, (0, 0))

    def update(self, settings):
        with self.condition:
            if settings.conf != self.settings.conf:
                self._invalidate()
            self.settings = settings
            self.condition.notify_all()

    def pause(self, value):
        with self.condition:
            self.paused = value
            self._invalidate()
            self.condition.notify_all()

    def cancel(self, error=None):
        with self.condition:
            if error is not None and self.error is None:
                self.error = error
            self.stop.set()
            self.compensation = None
            self.preview = None
            self.diagnostics.finish()
            self.condition.notify_all()

    def accepts(self, ts):
        return not self.stop.is_set() and not self.paused and ts > self.cutoff

    def wait_ready(self):
        with self.condition:
            while self.paused and not self.stop.is_set():
                self.condition.wait()
            return not self.stop.is_set()
