"""Threaded wrapper around `main.run()` for the GUI.

The capture loop is long-lived and blocks on its own pace; the GUI needs to
remain responsive while it runs and be able to stop it. This module:

  - spins up a daemon thread that calls `run(cfg, stop_event, log)`,
  - exposes a `log_queue` the GUI tails from the Tk event loop,
  - rewires `sys.stdout` / `sys.stderr` for the worker thread's lifetime so
    that prints from the transport receive thread (which we don't pipe a
    `log` callback into) still surface in the GUI.
"""
from __future__ import annotations

import queue
import sys
import threading
import traceback
from typing import Optional

from .main import RunConfig, run


class _QueueWriter:
    """Minimal file-like that pushes whole lines into a queue."""

    def __init__(self, q: "queue.Queue[str]") -> None:
        self._q = q
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._q.put(line)
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._q.put(self._buf)
            self._buf = ""


class ClientRunner:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, cfg: RunConfig) -> bool:
        if self.is_running():
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_safe, args=(cfg,), name="client-runner", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run_safe(self, cfg: RunConfig) -> None:
        # Capture stdout/stderr so anything printed by background threads
        # (e.g. transport receive thread) still ends up in the GUI log.
        old_stdout, old_stderr = sys.stdout, sys.stderr
        writer = _QueueWriter(self.log_queue)
        sys.stdout = writer
        sys.stderr = writer
        try:
            run(cfg, stop_event=self._stop, log=lambda s: self.log_queue.put(str(s)))
        except Exception:
            self.log_queue.put("[runner] crashed:")
            for line in traceback.format_exc().splitlines():
                self.log_queue.put(line)
        finally:
            writer.flush()
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            self.log_queue.put("[runner] stopped")
