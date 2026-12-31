"""A self-contained illustration. The only input is the state of the page buttons."""

import math
import tkinter as tk
from tkinter import ttk

from .gui_theme import AMBER, BG, FONT, LINE, MINT, MUTED


class StabilityDemo(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self._timer = None
        self._phase = 0.0
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        self.enabled = tk.BooleanVar(self, False)
        self.toggle = ttk.Checkbutton(bar, text="离线演示", variable=self.enabled, command=self.end)
        self.toggle.pack(side="left")
        for caption, color in (("●  稳定后", MINT), ("●  原始波动", AMBER)):
            ttk.Label(bar, text=caption, style="Small.TLabel", foreground=color).pack(
                side="right", padx=(12, 0)
            )
        self.canvas = tk.Canvas(self, bg=BG, width=1, height=82, highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", pady=(5, 0))
        self.canvas.bind("<Configure>", lambda _: self._draw())
        ttk.Label(
            self,
            text="仅用合成曲线，与所选配置及实战无关，不输出控制参数。",
            style="Small.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(4, 7))
        controls = ttk.Frame(self)
        controls.grid(row=3, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)
        self.start_btn = ttk.Button(controls, style="Start.TButton", command=self.start)
        self.pause_btn = ttk.Button(controls, width=7, text="暂停", command=self.pause)
        self.end_btn = ttk.Button(controls, width=7, text="结束", style="Stop.TButton", command=self.end)
        self.start_btn.grid(row=0, column=0, sticky="ew")
        self.pause_btn.grid(row=0, column=1, padx=7)
        self.end_btn.grid(row=0, column=2)
        self.bind("<Unmap>", lambda _: self.pause())
        self.end()

    def start(self):
        if self.enabled.get() and self._timer is None:
            self.start_btn.configure(state="disabled", text="演示中")
            self.pause_btn.configure(state="normal")
            self.end_btn.configure(state="normal")
            self._tick()

    def _tick(self):
        self._phase += 0.08
        self._draw()
        self._timer = self.after(40, self._tick)

    def pause(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
            self.start_btn.configure(state="normal", text="继续演示")
            self.pause_btn.configure(state="disabled")

    def end(self):
        self.pause()
        self._phase = 0.0
        self.start_btn.configure(text="开始演示", state="normal" if self.enabled.get() else "disabled")
        self.pause_btn.configure(state="disabled")
        self.end_btn.configure(state="disabled")
        self._draw()

    def _draw(self):
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 4 or height < 4:
            return
        canvas.delete("all")
        if not self.enabled.get():
            canvas.create_text(
                width / 2,
                height / 2,
                text="勾选离线演示，即可预览合成曲线",
                fill=MUTED,
                font=(FONT, -13),
            )
            return
        for y in (height / 4, height / 2, height * 3 / 4):
            canvas.create_line(0, y, width, y, fill=LINE, dash=(3, 5))
        # Two decorative waves in canvas coordinates. No file data, units or calibration.
        rough, calm = [], []
        for x in range(0, width + 3, 3):
            t = self._phase + x / width * math.tau * 2
            drift = math.sin(t) * 0.09
            ripple = 0.21 * math.sin(4 * t) + 0.10 * math.sin(9 * t)
            rough.extend((x, height * (0.5 + drift + ripple)))
            calm.extend((x, height * (0.5 + drift)))
        canvas.create_line(rough, fill=AMBER, width=1.5, smooth=True)
        canvas.create_line(calm, fill=MINT, width=2.5, smooth=True)

    def destroy(self):
        self.pause()
        super().destroy()
