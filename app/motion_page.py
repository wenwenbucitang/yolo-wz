"""Game controls and a separate local CSV viewer."""

from __future__ import annotations

import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from tkinter import filedialog, ttk

from .gui_theme import AMBER, FIELD, FONT, LINE, MINT, MUTED, TEXT, apply_theme
from .motion_demo import StabilityDemo
from .motion_stats import CsvError, Report, read_csv
from .recoil_page import RecoilPanel


def _options(box, choices, placeholder):
    box.configure(values=choices, state="readonly" if choices else "disabled")
    if choices:
        box.current(0)
    else:
        box.set(placeholder)


class MotionPage(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.controls = RecoilPanel(self, self.show_csv)
        self.analysis = AnalysisPage(self, self.show_controls)
        self.controls.grid(row=0, column=0, sticky="nsew")
        self.analysis.grid(row=0, column=0, sticky="nsew")
        self.show_controls()

    def show_controls(self):
        self.analysis.demo.pause()
        self.analysis.grid_remove()
        self.controls.grid()

    def show_csv(self):
        if self.controls.linked:
            self.controls.on_change(False)
        elif self.controls.linked is None:
            self.controls.stop()
        self.controls.grid_remove()
        self.analysis.grid()

    def leave(self):
        if self.controls.linked is None:
            self.controls.stop()
        self.analysis.demo.pause()


class AnalysisPage(ttk.Frame):
    def __init__(self, parent, back):
        super().__init__(parent, padding=(16, 11, 16, 12))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(6, weight=1)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="csv")
        self._poll_id = self._job = None
        self.paths = ()
        self.report: Report | None = None

        files = ttk.Frame(self)
        files.grid(row=0, column=0, sticky="ew")
        files.columnconfigure(2, weight=1)
        self.back_btn = ttk.Button(files, text="返回压枪", width=7, command=back)
        self.back_btn.grid(row=0, column=0, padx=(0, 7))
        self.browse_btn = ttk.Button(files, text="选择 CSV", width=7, command=self._browse)
        self.browse_btn.grid(row=0, column=1)
        self.file = ttk.Combobox(files, width=5)
        self.file.grid(row=0, column=2, sticky="ew", padx=7)
        self.file.bind("<<ComboboxSelected>>", self._load)
        self.reset_btn = ttk.Button(files, text="重置", width=4, command=self.reset)
        self.reset_btn.grid(row=0, column=3)
        self.status = ttk.Label(self, style="Small.TLabel", width=1)
        self.status.grid(row=1, column=0, sticky="ew", pady=(4, 7))

        filters = ttk.Frame(self)
        filters.grid(row=2, column=0, sticky="ew")
        filters.columnconfigure(1, weight=2)
        filters.columnconfigure(2, weight=3)
        ttk.Label(filters, text="配置").grid(row=0, column=0, padx=(0, 8))
        self.category = ttk.Combobox(filters, width=7)
        self.category.grid(row=0, column=1, sticky="ew")
        self.category.bind("<<ComboboxSelected>>", self._category_changed)
        self.config_box = ttk.Combobox(filters, width=9)
        self.config_box.grid(row=0, column=2, sticky="ew", padx=(7, 0))
        self.config_box.bind("<<ComboboxSelected>>", self._display)

        stats = ttk.Frame(self)
        stats.grid(row=3, column=0, sticky="ew", pady=8)
        self.metrics = []
        for i, title in enumerate(("样本行数", "缺失单元格", "单元格完整率")):
            stats.columnconfigure(i, weight=1, uniform="metric")
            card = tk.Frame(stats, bg=FIELD, pady=5)
            card.grid(row=0, column=i, sticky="ew", padx=5 if i == 1 else 0)
            tk.Label(card, text=title, bg=FIELD, fg=MUTED, font=(FONT, -12)).pack()
            value = tk.Label(
                card, width=1, bg=FIELD, fg=MINT if i == 2 else TEXT, font=(FONT, -16, "bold")
            )
            value.pack(fill="x")
            self.metrics.append(value)

        columns = ttk.Frame(self)
        columns.grid(row=4, column=0, sticky="ew")
        columns.columnconfigure(1, weight=1)
        ttk.Label(columns, text="列名").grid(row=0, column=0, padx=(0, 8))
        self.column = ttk.Combobox(columns, width=10)
        self.column.grid(row=0, column=1, sticky="ew")
        self.column.bind("<<ComboboxSelected>>", self._display)
        self.missing = ttk.Label(columns, style="Small.TLabel", anchor="e", width=17)
        self.missing.grid(row=0, column=2, padx=(7, 0))
        tk.Frame(self, bg=LINE, height=1).grid(row=5, column=0, sticky="ew", pady=10)
        self.demo = StabilityDemo(self)
        self.demo.grid(row=6, column=0, sticky="nsew")
        self.reset()

    def _browse(self):
        names = filedialog.askopenfilenames(
            parent=self.winfo_toplevel(),
            title="选择本地 CSV（可多选）",
            filetypes=[("CSV", ("*.csv", "*.CSV"))],
        )
        if names:
            self.paths = tuple(dict.fromkeys(Path(name) for name in names))
            _options(self.file, [f"{i} · {p.name}" for i, p in enumerate(self.paths, 1)], "")
            self._load()

    def _cancel(self):
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        if self._job is not None:
            self._cancelled.set()
            self._job.cancel()
            self._job = None

    def _clear_stats(self, message):
        self.report = None
        self.status.configure(text=message, foreground=MUTED)
        _options(self.category, (), "分组列")
        _options(self.config_box, (), "全部配置")
        _options(self.column, (), "所有列")
        self.missing.configure(text="缺失行  —")
        for metric in self.metrics:
            metric.configure(text="—")

    def _load(self, _event=None):
        index = self.file.current()
        if index < 0:
            return
        self._cancel()
        self._clear_stats("正在读取本地 CSV…")
        self._cancelled = Event()
        self._job = self._pool.submit(read_csv, self.paths[index], self._cancelled)
        self._poll()

    def _poll(self):
        if not self._job.done():
            self._poll_id = self.after(40, self._poll)
            return
        job, self._job, self._poll_id = self._job, None, None
        try:
            report = job.result()
        except CsvError as exc:
            self.status.configure(text=f"读取失败 · {exc}", foreground=AMBER)
            return
        self.report = report
        _options(self.category, tuple(report.groups), "无分组列")
        columns = [f"{i} · {h}" for i, h in enumerate(report.headers, 1)]
        _options(self.column, ["所有列", *columns], "")
        self._category_changed()

    def _category_changed(self, _event=None):
        report = self.report
        if report is None:
            return
        choices = report.groups.get(self.category.get(), {})
        _options(self.config_box, ["全部配置（合计）", *choices] if choices else (), "全表汇总")
        detail = f"{len(choices):,} 个配置" if choices else "无可用配置列，仅显示全表"
        self.status.configure(
            text=f"全表 {report.total.rows:,} 行 · {len(report.headers)} 列 · {detail}", foreground=MINT
        )
        self._display()

    def _display(self, _event=None):
        if self.report is None:
            return
        stats = self.report.total
        if self.config_box.current() > 0:
            stats = self.report.groups[self.category.get()][self.config_box.get()]
        values = (f"{stats.rows:,}", f"{stats.missing_cells:,}", f"{stats.completeness:.2%}")
        for label, text in zip(self.metrics, values):
            label.configure(text=text)
        index = self.column.current() - 1
        count = stats.missing[index] if index >= 0 else stats.missing_rows
        self.missing.configure(text=f"缺失行  {count:,}")

    def reset(self):
        self._cancel()
        self.paths = ()
        _options(self.file, (), "未加载文件")
        self._clear_stats("本地分析 · 可多选 CSV，逐份查看统计")
        self.demo.enabled.set(False)
        self.demo.end()

    def destroy(self):
        self._cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().destroy()


def main():
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.withdraw()
    apply_theme(root)
    root.title("YOLO WZ  ·  游戏压枪")
    page = MotionPage(root)
    root.bind("<Escape>", lambda _: page.controls.stop())
    page.pack(fill="both", expand=True)
    root.update_idletasks()
    root.minsize(max(424, page.winfo_reqwidth()), page.winfo_reqheight())
    root.geometry("460x530")
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
