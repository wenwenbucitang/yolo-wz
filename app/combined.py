"""A single desktop write per control tick when both mouse features are armed."""

from __future__ import annotations

import time

from .recoil import SHOTS, Burst


class CombinedMotion:
    """The control thread owns both the burst clock and the pending follow step."""

    def __init__(self, session, pointer, roi, key_reader):
        self.session = session
        self.pointer = pointer
        self.roi = roi
        self.key_reader = key_reader
        self.plan = self.reader = self.burst = None
        self.cutoff = None
        self.offset = (0, 0)
        self.pending = None

    def begin(self, now=None):
        self.pending = None
        session = self.session
        plan = session.compensation
        if plan is not self.plan or self.cutoff != session.cutoff:
            self.plan = plan
            self.cutoff = session.cutoff
            self.offset = (0, 0)
            self.reader = self.burst = None
            if plan is not None:
                self.reader = self.key_reader(plan.key)
                self.burst = Burst(plan.steps, plan.rpm, toggle=plan.toggle)
        if plan is None:
            return
        pressed = self.reader.held()
        b = self.burst
        if session.on_controls:
            b.reset(pressed)
            self.offset = self.delta = (0, 0)
            session.compensation_result = ("等待按键", 0, (0, 0))
            return
        active = b.started is not None
        self.delta = b.sample(pressed, time.monotonic() if now is None else now)
        # Keep the offset for the final sample and until a held trigger is released.
        completed = b.progress == SHOTS and (active or (pressed and not plan.toggle))
        if b.started is None and not completed:
            self.offset = (0, 0)
        elif not active and b.started is not None:
            self.offset = (0, 0)

    def _inside(self, x, y):
        r = self.roi
        return max(r.x, min(r.x + r.w - 1, x)), max(r.y, min(r.y + r.h - 1, y))

    def adjust(self, x, y):
        # The next feedback sample includes our own previous displacement. Preserve
        # that displacement instead of letting follow pull it back on the next frame.
        return self._inside(x + self.offset[0], y + self.offset[1])

    def stage(self, x, y, settings, fresh):
        self.pending = (x, y, settings, fresh)

    def commit(self):
        if self.plan is None:
            return
        s, b = self.session, self.burst
        with s.condition:
            if (
                s.stop.is_set()
                or s.paused
                or s.on_controls
                or s.cutoff != self.cutoff
                or s.compensation is not self.plan
            ):
                return
            if self.pointer.escape():
                s.cancel()
                return
            dst = None
            if self.pending is not None:
                x, y, settings, fresh = self.pending
                if self.pointer.held() and fresh() and settings is s.settings:
                    dst = (x, y)
            dx, dy = self.delta
            if (dx or dy) and not self.plan.toggle and not self.reader.held():
                dx = dy = 0
                self.offset = (0, 0)
                b.reset(False)
            state = "等待按键"
            if b.started is not None:
                state = "补偿中"
            elif b.progress == SHOTS:
                state = "已完成"
            elif b.pressed:
                state = "请松开按键"
            if dst is not None or dx or dy:
                current = self.pointer.position()
                if not self.roi.contains(*current):
                    b.reset(b.pressed)
                    self.offset = (0, 0)
                    s.compensation_result = ("请移入选区", 0, self.offset)
                    return
                x, y = dst or current
                end = self._inside(x + dx, y + dy)
                if end != current:
                    self.pointer.move(*end)
                    if dst is not None:
                        s.pointer_moves += 1
                        s.pointer_status = "锁定跟随中"
                # Only accumulate the compensation that fit inside the selected region.
                self.offset = self.offset[0] + end[0] - x, self.offset[1] + end[1] - y
            s.compensation_result = state, int(b.progress), self.offset
