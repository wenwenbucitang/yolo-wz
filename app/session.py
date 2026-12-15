"""Thread-safe UI settings, frame invalidation and interruptible capture pacing."""

from dataclasses import dataclass
from threading import Condition, Event

from server.protocol import now_ns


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
        self.latest = None
        self.capture_fps = 0.0

    def update(self, settings):
        with self.condition:
            if settings.conf != self.settings.conf:
                self.cutoff = now_ns()
            self.settings = settings
            self.condition.notify_all()

    def pause(self, value):
        with self.condition:
            self.paused = value
            self.cutoff = now_ns()
            self.condition.notify_all()

    def cancel(self, error=None):
        with self.condition:
            if error is not None and self.error is None:
                self.error = error
            self.stop.set()
            self.condition.notify_all()

    def accepts(self, ts):
        return not self.stop.is_set() and not self.paused and ts > self.cutoff

    def wait_ready(self):
        with self.condition:
            while self.paused and not self.stop.is_set():
                self.condition.wait()
            return not self.stop.is_set()
