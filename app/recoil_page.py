"""Opt-in desktop mouse output for the bundled PUBG PC curves."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from .gui_theme import AMBER, BG, FONT, LINE, MINT, MUTED, TEXT
from .recoil import SHOTS, Burst, CompensationPlan, load_profiles

KEYS = {"鼠标左键": "mouse1", "鼠标右键": "mouse2", "侧键 1": "mouse4", "侧键 2": "mouse5"}
HOLD, TOGGLE = "长按生效", "单击切换"


class RecoilPanel(ttk.Frame):
    def __init__(self, parent, show_csv):
        super().__init__(parent, padding=(16, 12))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(7, weight=1)
        self.pointer = self.burst = self._timer = None
        self._origin = None
        self._testing = False
        self._sent = (0, 0)
        self._blocked = False
        self.linked = None  # None = independent panel, False/True = controlled by a lock session.
        self.on_change = None
        self._bars = []
        self._steps = ()
        try:
            self.profiles = load_profiles()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self.profiles = {}

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        self.enable = ttk.Button(bar, command=self.toggle, width=9)
        self.enable.pack(side="left")
        self.state = ttk.Label(bar, font=(FONT, -14, "bold"))
        self.state.pack(side="left", padx=12)
        self.csv_btn = ttk.Button(bar, text="CSV 分析", width=7, command=show_csv)
        self.csv_btn.pack(side="right")
        self.notice = ttk.Label(self, style="Small.TLabel", width=1)
        self.notice.grid(row=1, column=0, sticky="ew", pady=(6, 8))
        tk.Frame(self, bg=LINE, height=1).grid(row=2, column=0, sticky="ew")

        form = ttk.Frame(self)
        form.grid(row=3, column=0, sticky="ew", pady=(6, 7))
        form.columnconfigure((1, 3), weight=1, uniform="selector")

        def selector(row, col, label, choices=()):
            ttk.Label(form, text=label).grid(row=row, column=col, sticky="w", padx=(12 if col else 0, 7))
            box = ttk.Combobox(form, width=8, values=choices, state="readonly")
            box.grid(row=row, column=col + 1, sticky="ew", pady=4)
            if choices:
                box.current(0)
            box.bind("<<ComboboxSelected>>", self._changed)
            return box

        self.gun = selector(0, 0, "枪械", tuple(self.profiles))
        self.parts = (
            selector(0, 2, "枪口"),
            selector(1, 0, "下挂"),
            selector(1, 2, "枪托"),
        )
        self.key = selector(2, 0, "启动键", tuple(KEYS))
        self.mode = selector(2, 2, "模式", (HOLD, TOGGLE))

        tk.Frame(self, bg=LINE, height=1).grid(row=4, column=0, sticky="ew")
        gains = ttk.Frame(self)
        gains.grid(row=5, column=0, sticky="ew", pady=(6, 8))
        gains.columnconfigure(1, weight=1)
        self.gains = []
        for row, text in enumerate(("垂直倍率", "水平倍率")):
            ttk.Label(gains, text=text).grid(row=row, column=0, sticky="w", pady=5)
            value = tk.DoubleVar(self, 10.0)
            ttk.Scale(gains, variable=value, from_=0, to=40).grid(
                row=row, column=1, sticky="ew", padx=12
            )
            label = ttk.Label(gains, width=4, anchor="e", foreground=MINT)
            label.grid(row=row, column=2)
            self.gains.append((value, label))
            value.trace_add("write", self._changed)

        info = ttk.Frame(self)
        info.grid(row=6, column=0, sticky="ew")
        self.rate = ttk.Label(info, style="Small.TLabel")
        self.rate.pack(side="left")
        self.total = ttk.Label(info, foreground=TEXT, font=(FONT, -13, "bold"))
        self.total.pack(side="right")
        self.chart = tk.Canvas(self, bg=BG, height=74, width=1, highlightthickness=0)
        self.chart.grid(row=7, column=0, sticky="nsew", pady=(6, 4))
        self.chart.bind("<Configure>", self._draw)
        self.chart.bind("<Map>", self._draw)
        self.readout = ttk.Label(self, style="Small.TLabel", width=1)
        self.readout.grid(row=8, column=0, sticky="ew")
        self._changed()

    def _changed(self, *_):
        if not self.profiles:
            self._unavailable = "内置曲线读取失败，请检查 configs/pubg_ar.json。"
            self.stop()
            return
        # Refine allowed choices from left to right, retaining compatible selections.
        profile = self.profiles[self.gun.get()]
        choices = list(profile.combinations)
        for index, box in enumerate(self.parts):
            options = tuple(dict.fromkeys(parts[index] for parts in choices))
            selected = box.get()
            box.configure(values=options, state="readonly" if len(options) > 1 else "disabled")
            box.set(selected if selected in options else options[0])
            choices = [parts for parts in choices if parts[index] == box.get()]
        rate = profile.rpm
        self.rate.configure(text=f"{rate} RPM  ·  {60000 / rate:.1f} ms/发")
        scales = []
        for value, label in self.gains:
            scale = round(value.get(), 1)
            scales.append(scale)
            label.configure(text=f"{scale:.1f}")
        try:
            self._steps = profile.steps(choices[0], *scales)
        except ValueError as exc:
            self._steps = ()
            self._unavailable = str(exc)
        else:
            self._unavailable = ""
        if self._steps:
            dx, dy = (round(sum(axis)) for axis in zip(*self._steps))
            direction = "右" if dx > 0 else "左"
            self.total.configure(
                text=f"30 发  ·  下 {dy}  ·  {direction} {abs(dx)}" if dx else f"30 发  ·  下 {dy}"
            )
            if not (dx or dy):
                self._unavailable = "当前倍率没有位移，请调高倍率。"
        else:
            self.total.configure(text="数据不完整")
        self._draw()
        self.readout.configure(text="每发下移量（估算） · 开启后可在图内按启动键试动")
        if self.pointer is None or self._unavailable:
            self.stop()
        elif self.key.get() != self._armed_key:
            self._arm()
        else:
            self._new_burst()
        if self.on_change:
            self.on_change()

    def _draw(self, _event=None):
        c = self.chart
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        self._bars.clear()
        if not self._steps:
            c.create_text(w / 2, h / 2, text="暂无垂直数据", fill=MUTED, font=(FONT, -13))
            return
        if h < 40 or w < 120:
            return
        width = (w - 42) / SHOTS
        peak = max(10, *(y for x, y in self._steps))
        bottom = h - 22
        for ratio in (0.5, 1):
            y = bottom - (bottom - 12) * ratio
            c.create_line(32, y, w - 8, y, fill=LINE, dash=(3, 4))
            c.create_text(26, y, text=f"{peak * ratio:.1f}", anchor="e", fill=MUTED, font=(FONT, -10))
        for i, (_, dy) in enumerate(self._steps):
            x = 32 + i * width
            top = bottom - (bottom - 12) * dy / peak
            if i + 1 in (1, 10, 20, 30):
                c.create_text(x + width / 2, h - 11, text=str(i + 1), fill=MUTED, font=(FONT, -11))
            self._bars.append(
                c.create_rectangle(x + 1, top, x + width - 1, bottom, fill=MINT, outline="")
            )

    def set_blocked(self, blocked):
        if self._blocked != blocked:
            self._blocked = blocked
            self.stop()

    def plan(self):
        if self._unavailable:
            return None
        name = self.gun.get()
        return CompensationPlan(
            name, KEYS[self.key.get()], self.mode.get() == TOGGLE, self.profiles[name].rpm, self._steps
        )

    def set_linked(self, enabled):
        if enabled is None and self.linked is None:
            return
        self.linked = enabled
        # The standalone Tk timer must never write alongside the control thread.
        self.stop()
        if enabled is None or self._blocked or self._unavailable:
            return
        self.enable.configure(
            text="关闭联动" if enabled else "联动压枪",
            style="Stop.TButton" if enabled else "Start.TButton",
        )
        self.state.configure(
            text="随锁定启动" if enabled else "联动已关", foreground=MINT if enabled else MUTED
        )
        self.notice.configure(
            text=f"{self.key.get()}  ·  {self.mode.get()}  ·  联动时仅在选区内生效",
            foreground=AMBER if enabled else MUTED,
        )
        self.readout.configure(text="联动时两键可分别按下，也可同时按住。Esc 停止全部。")

    def show_link_result(self, result):
        state, count, (dx, dy) = result
        self.state.configure(text=state)
        self.readout.configure(text=f"进度 {count} / {SHOTS}   ·   补偿偏移 ({dx:+d}, {dy:+d})")
        for i, bar in enumerate(self._bars):
            self.chart.itemconfigure(bar, fill=AMBER if i < count else MINT)

    def toggle(self):
        if self.linked is not None:
            self.on_change(not self.linked)
            return
        if self.pointer is None:
            self._changed()
            self._arm()
        else:
            self.stop()

    def _arm(self):
        from .platform_io import make_pointer, select_platform

        self.stop()
        if self._blocked or self._unavailable:
            return
        try:
            self.pointer = make_pointer(select_platform(), KEYS[self.key.get()])
        except PermissionError:
            self.stop("请在系统设置 → 隐私与安全性 → 辅助功能中授权后重试。")
            return
        except (ValueError, OSError, AttributeError):
            self.stop("无法初始化系统鼠标，请检查系统及输入权限。")
            return
        self._armed_key = self.key.get()
        self._new_burst()
        self.enable.configure(text="关闭压枪", style="Stop.TButton")
        self._tick()

    def _new_burst(self):
        self._origin = None
        self._testing = False
        self.burst = Burst(
            self._steps, self.profiles[self.gun.get()].rpm, toggle=self.mode.get() == TOGGLE
        )
        action = "按一次开始，再按停止" if self.burst.toggle else "按住生效，松开停止"
        self.notice.configure(text=f"{self._armed_key}  ·  {action}  ·  Esc 关闭", foreground=AMBER)

    def _surface(self):
        """Ignore our own controls, but allow a deliberate press on the chart."""
        if not self.tk.call("focus", "-displayof", self._w):
            return "external"
        x, y = self.winfo_pointerxy()
        widget = str(self.tk.call("winfo", "containing", "-displayof", self._w, x, y))
        if widget == str(self.chart):
            return "chart"
        return "controls" if widget else "external"

    def _read_motion(self):
        x, y = self.pointer.position()
        dx, dy = self._sent
        sx, sy = x - self._origin[0], y - self._origin[1]
        self.readout.configure(text=f"发送 ({dx:+d}, {dy:+d})   ·   光标净移 ({sx:+d}, {sy:+d})")

    def _sample(self, now):
        burst = self.burst
        pressed = self.pointer.held()
        surface = self._surface()
        active = burst.started is not None
        if not active and self._origin is not None:
            # Native posts can be asynchronous. Read the final location on the next poll.
            self._read_motion()
            self._origin = None
        if surface == "controls" and not (active and self._testing):
            # Keep the physical release while interacting with the UI. Otherwise the first
            # press that transfers focus to another window is mistaken for a held key.
            burst.reset(pressed)
            return "等待启动键"
        dx, dy = burst.sample(pressed, now)
        if not active and burst.started is not None:
            self._testing = surface == "chart"
            self._origin = self.pointer.position()
            self._read_at = now
            self._sent = (0, 0)
        if dx or dy:
            self.pointer.move_relative(dx, dy)
            self._sent = burst.sent
        if burst.started is not None:
            if now >= self._read_at:
                self._read_motion()
                self._read_at = now + 0.08
            return f"补偿中  {int(burst.progress) + 1} / {SHOTS}"
        if burst.progress == SHOTS:
            return "已完成 30 发"
        return "请松开启动键" if pressed else "等待启动键"

    def _tick(self):
        self._timer = None
        try:
            if self.pointer.escape():
                self.stop()
                return
            state = self._sample(time.monotonic())
            if state != self.state.cget("text"):
                self.state.configure(text=state, foreground=MINT)
                for i, bar in enumerate(self._bars):
                    self.chart.itemconfigure(bar, fill=AMBER if i < self.burst.progress else MINT)
        except (OSError, ValueError, tk.TclError):
            self.stop("系统鼠标读写失败，已关闭。请检查输入权限。")
            return
        self._timer = self.after(8, self._tick)

    def stop(self, error=""):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        self.pointer = self.burst = None
        self._origin = None
        problem = "联动需要在本机屏幕模式启动锁定。" if self._blocked else self._unavailable
        self.enable.configure(
            text="开启压枪", style="Start.TButton", state="disabled" if problem else "normal"
        )
        self.state.configure(text="已关闭", foreground=MUTED)
        self.notice.configure(
            text=error or problem or "选择配置后开启，启动键在其他窗口全局生效。Esc 关闭。",
            foreground=AMBER if error or problem else MUTED,
        )
        for bar in self._bars:
            self.chart.itemconfigure(bar, fill=MINT)

    def destroy(self):
        self.stop()
        super().destroy()
