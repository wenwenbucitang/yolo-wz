"""A compact desktop controller with an optional, throttled local preview."""

from __future__ import annotations

import sys
import tkinter as tk
from collections import deque
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from yaml import YAMLError

from server.common import cfg_get, load_yaml_config
from server.protocol import now_ns

from .gui_theme import AMBER, BG, FONT, MINT, MUTED, TEXT, apply_theme
from .local_pipeline import LocalPipelineError
from .main import ROOT, build_run_config, parse_args, run
from .motion_page import MotionPage
from .platform_io import select_platform
from .preview import pick_region, preview_image
from .replay import VIDEO_SUFFIXES
from .session import Session, Settings
from .tuning import TrackingOptions

LOCAL, VIDEO, REMOTE = "本机屏幕", "本地视频", "远程观察"
FULL_REGION, CENTER_REGION = "整个选区", "中心范围"
MOUSE_KEYS = {
    "right_mouse": "鼠标右键",
    "left_mouse": "鼠标左键",
    "middle_mouse": "鼠标中键",
    "mouse4": "侧键 1",
    "mouse5": "侧键 2",
}
MODELS = tuple(f"yolo26{size}-pose.pt" for size in "lms")


def preflight(cfg):
    """Check only the selected source, without opening devices or loading the model."""
    cfg.validate()
    if cfg.replay_path is None:
        select_platform(cfg.platform)
    if cfg.local_enabled:
        if cfg.local_server_config and not Path(cfg.local_server_config).is_file():
            raise ValueError("找不到模型配置，请检查 client.yaml 中的 local.server_config")
        model = Path(cfg.model)
        candidates = [model]
        if cfg.precision != "fp32" and cfg.device in ("auto", "cuda"):
            candidates.append(model.with_suffix(".engine"))
        if not any(path.is_file() and path.stat().st_size for path in candidates):
            raise ValueError(f"找不到可用权重 {model.name}，请选择已安装模型或检查 model 目录")
        required = ("cv2", "numpy", "torch", "torchvision", "ultralytics", "scipy")
    else:
        if not cfg.server:
            raise ValueError("请填写远程地址")
        required = ("PIL", "aioquic") if cfg.protocol == "quic" else ("PIL",)
        if cfg.protocol == "quic" and cfg.quic_ca_file and not Path(cfg.quic_ca_file).is_file():
            raise ValueError("找不到 QUIC 证书，请检查 client.yaml 中的 quic.ca_file")
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        hint = "请安装 quic 可选依赖" if "aioquic" in missing else "请按部署文档修复当前环境"
        raise ValueError(f"缺少模块 {', '.join(missing)}。{hint}，再运行 --check")


def _failure(cfg, exc):
    # Never send a traceback, local path or raw backend exception to the UI.
    if isinstance(exc, PermissionError):
        if cfg.replay_path is not None:
            return "没有视频读取权限，请重新选择可读的本机文件"
        if cfg.execute:
            return "请检查本次操作所需的屏幕录制和辅助功能权限，然后重启程序"
        return "请检查屏幕录制权限，然后重启程序"
    if isinstance(exc, ImportError):
        return f"依赖加载失败（{exc.name or '动态库'}），请检查当前环境并运行 --check"
    if isinstance(exc, LocalPipelineError):
        return "模型加载失败，请检查模型配置、权重及 torch / torchvision 版本，运行 --check 排查"
    if not cfg.local_enabled:
        return "连接失败，请检查地址、端口、协议和证书"
    if cfg.replay_path is not None:
        return "回放失败，请检查本机视频格式和解码器，可尝试 H.264 MP4"
    return "会话失败，请检查区域、采集后端和模型，运行 --check 排查"


def _run_session(cfg, session, messages):
    def log(line):
        if line.startswith("[model]"):
            if "failed:" in line or "unavailable" in line:
                session.degraded = True
                messages.append("[模型] 后端不可用，正在尝试其他设备或精度")
            else:
                messages.append(line)
        elif line.startswith("[capture]") and ("unavailable" in line or "failed:" in line):
            session.degraded = True
            messages.append(
                "[采集] MSS 不可用，改用 Pillow"
                if "Using ImageGrab" in line
                else "[采集] DXGI 不可用，请检查实际采集方式"
            )
        elif line.startswith("[network]"):
            messages.append("[网络] 发送失败，请检查连接")
        elif line.startswith("[hotkey]"):
            messages.append("[指针] " + ("启用键按下" if line.endswith("engaged") else "启用键松开"))
        elif line.startswith(("[replay]", "[local]", "[capture]")):
            messages.append(line)

    try:
        run(cfg, session=session, log=log)
    except Exception as exc:
        session.cancel(exc)
        messages.append(f"[错误] {type(exc).__name__} · {_failure(cfg, exc)}")
    finally:
        session.cancel()


def parse_region(value):
    if not value.strip():
        return None
    try:
        raw = tuple(map(int, value.replace(",", " ").split()))
        if len(raw) == 4:
            return raw
    except ValueError:
        pass
    raise ValueError("区域需要四个整数 x y 宽 高，也可以直接框选")


def _header(parent, variable, color, size=13, bold=False):
    return tk.Label(
        parent,
        textvariable=variable,
        bg=BG,
        fg=color,
        anchor="w",
        font=(FONT, -size, "bold" if bold else "normal"),
    )


class Window:
    def __init__(self, *, hidden=False):
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        root = self.root = tk.Tk()
        root.withdraw()
        apply_theme(root)
        root.title("YOLO WZ  ·  姿态跟踪")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop())
        self.worker = self.session = None
        self.closing = False
        self.messages = deque(maxlen=100)
        self.fields = {}
        self.sliders = {}
        self.state = tk.StringVar(value="就绪")
        self.state.trace_add("write", self._state_color)
        self.summary = tk.StringVar(value="选择输入后启动")
        self.source = tk.StringVar(value="仅观察")
        self.authorize = tk.BooleanVar(value=False)
        self.combine = tk.BooleanVar(value=False)
        self.show_preview = tk.BooleanVar(value=False)
        self.details = tk.StringVar(value="尚无本次会话数据")
        self.still = tk.StringVar(value="请在目标静止时测量")
        self.path = tk.StringVar(value="")
        self.preview_window = self.photo = None
        self.last_preview = None
        self.after_id = None
        config = ROOT / "configs/client.yaml"
        cfg = self.cfg = build_run_config(
            parse_args(["--config", str(config)] if config.is_file() else [])
        )
        server_file = Path(cfg.local_server_config or ROOT / "configs/server.yaml")
        self.server = load_yaml_config(str(server_file)) if server_file.is_file() else {}
        self.weights = (
            server_file.parent / (cfg_get(self.server, "model.model_path") or "../model/" + MODELS[0])
        ).resolve()
        # Only a non-editable wheel needs the documented external model folder.
        if (
            not self.weights.is_file()
            and self.weights.parent == ROOT / "model"
            and not getattr(sys, "frozen", False)
            and not (ROOT / "launcher.py").is_file()
        ):
            self.weights = Path.cwd() / "model" / self.weights.name
        self.defaults = TrackingOptions.from_config(self.server)
        self.defaults.validate()
        self.cfg.settings()
        self._layout()
        self.motion_page.controls.on_change = self._joint_changed
        for sequence in ("<Enter>", "<Leave>", "<FocusIn>", "<FocusOut>"):
            root.bind(sequence, self._pointer_surface, add="+")
        # Only ordinary form values are resettable. Never snapshot consent or the selected file.
        self.initial = {
            k: (var, var.get()) for k, (var, *_) in (self.fields | self.sliders).items() if k != "mode"
        }
        self.mode.trace_add("write", self._source_changed)
        self.path.trace_add(
            "write", lambda *_: self.filename.configure(text=Path(self.path.get()).name or "未选择视频")
        )
        self.authorize.trace_add("write", lambda *_: self._output_label())
        # All source panels still share grid cells here. Reserve the tallest before hiding any.
        root.update_idletasks()
        width = max(424, root.winfo_reqwidth())
        height = root.winfo_reqheight()
        self.sync()
        root.minsize(width, height)
        root.geometry(f"{width}x{height}+12+42")
        if not hidden:
            root.deiconify()
        self.after_id = root.after(100, self.drain)

    @property
    def running(self):
        return self.worker is not None

    def _field(self, panel, row, key, label, value, options=None):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        var = tk.StringVar(value=value)
        widget = (
            ttk.Combobox(panel, textvariable=var, values=options, width=15)
            if options
            else ttk.Entry(panel, textvariable=var, width=14)
        )
        widget.grid(row=row, column=1, sticky="ew", pady=4)
        self.fields[key] = (var, widget, "readonly" if options else "normal")
        return var

    def _scale(self, panel, row, key, title, initial, low, high, step):
        label = ttk.Label(panel, text=title)
        label.grid(row=row, column=0, sticky="w", pady=(9, 2))
        value = tk.DoubleVar(value=initial)
        reading = ttk.Label(panel, foreground=MINT)
        reading.grid(row=row, column=1, sticky="e", pady=(9, 2))

        def adjust(*_):
            n = round(value.get() / step) * step
            reading.configure(text=f"{n:.2f}" if step < 1 else str(int(n)))
            if self.running:
                self.session.update(self.settings())

        scale = ttk.Scale(panel, variable=value, from_=low, to=high)
        value.trace_add("write", adjust)
        scale.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        self.sliders[key] = (value, scale)
        adjust()

    def _page(self, name):
        page = ttk.Frame(self.book, padding=(16, 11, 16, 12))
        self.book.add(page, text=name)
        page.columnconfigure(1, weight=1)
        return page

    def _layout(self):
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        top = tk.Frame(root, bg=BG)
        top.grid(row=0, column=0, sticky="ew", padx=17, pady=(14, 5))
        tk.Label(top, text="姿态跟踪", bg=BG, fg=TEXT, font=(FONT, -22, "bold")).pack(side="left")
        _header(top, self.source, MUTED).pack(side="left", padx=10)
        self.status_label = _header(top, self.state, MINT, 14, True)
        self.status_label.pack(side="right")
        actions = tk.Frame(root, bg=BG)
        actions.grid(row=1, column=0, sticky="ew", padx=17, pady=(7, 14))
        actions.columnconfigure(0, weight=1)
        self.start_btn = ttk.Button(actions, text="启动跟踪", style="Start.TButton", command=self.start)
        self.pause_btn = ttk.Button(actions, text="暂停", width=6, command=self.pause)
        self.stop_btn = ttk.Button(
            actions, text="停止 Esc", style="Stop.TButton", width=8, command=self.stop
        )
        self.start_btn.grid(row=0, column=0, sticky="ew")
        self.pause_btn.grid(row=0, column=1, padx=7)
        self.stop_btn.grid(row=0, column=2)
        self.book = ttk.Notebook(root)
        self.book.grid(row=2, column=0, sticky="nsew", padx=15)
        base = self._page("输入")
        tune = self._page("跟踪")
        output = self._page("指针")
        detail = self._page("诊断")
        self.detail_page = detail
        self.motion_page = MotionPage(self.book)
        self.book.add(self.motion_page, text="游戏压枪")
        cfg = self.cfg
        field = self._field
        self.mode = field(base, 0, "mode", "输入来源", LOCAL, (LOCAL, VIDEO, REMOTE))
        self.screen_area = ttk.Frame(base)
        self.screen_area.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.screen_area.columnconfigure(1, weight=1)
        roi = field(
            self.screen_area, 0, "roi", "屏幕区域", " ".join(map(str, cfg.roi)) if cfg.roi else ""
        )
        self.pick_btn = ttk.Button(
            self.screen_area, text="框选区域", command=lambda: pick_region(root, roi.set)
        )
        self.pick_btn.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        self.center_btn = ttk.Button(
            self.screen_area, text="恢复主屏中心 640 × 640", command=lambda: roi.set("")
        )
        self.center_btn.grid(row=1, column=1, sticky="ew")
        self.video_area = ttk.Frame(base)
        self.video_area.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.video_area.columnconfigure(1, weight=1)
        self.browse_btn = ttk.Button(self.video_area, text="选择文件", command=self._browse)
        self.browse_btn.grid(row=0, column=0, sticky="w", padx=(0, 10), pady=5)
        self.filename = ttk.Label(self.video_area, text="未选择视频", width=18)
        self.filename.grid(row=0, column=1, sticky="ew")
        ttk.Label(
            self.video_area, text="本机静音回放，按源帧率播放，采集上限生效。", style="Small.TLabel"
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
        self.local_options = ttk.Frame(base)
        self.local_options.columnconfigure(1, weight=1)
        self.local_options.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        field(
            self.local_options,
            0,
            "model",
            "姿态模型",
            self.weights.name,
            tuple(dict.fromkeys((self.weights.name, *MODELS))),
        )
        field(
            self.local_options,
            1,
            "device",
            "推理设备",
            cfg_get(self.server, "model.device", "auto"),
            ("auto", "mps", "cuda", "cpu"),
        )
        field(
            self.local_options,
            2,
            "precision",
            "计算精度",
            cfg_get(self.server, "model.precision", "auto"),
            ("auto", "fp32", "fp16"),
        )
        self.remote_options = ttk.Frame(base)
        self.remote_options.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        self.remote_options.columnconfigure(1, weight=1)
        field(self.remote_options, 0, "host", "远程地址", cfg.server)
        field(self.remote_options, 1, "protocol", "传输协议", cfg.protocol, ("quic", "tcp", "udp"))
        field(self.remote_options, 2, "port", "视频端口", cfg.video_port)
        field(self.remote_options, 3, "control", "控制端口", cfg.control_port)
        self._scale(base, 3, "fps", "帧率上限  FPS", cfg.fps, 1, 240, 1)
        self.preview_btn = ttk.Checkbutton(
            base, text="浮窗预览跟踪点", variable=self.show_preview, command=self.toggle_preview
        )
        self.preview_btn.grid(row=5, column=0, sticky="w", pady=(11, 2))
        self.restore_btn = ttk.Button(base, text="恢复启动设置", command=self._restore_settings)
        self.restore_btn.grid(row=5, column=1, sticky="e", pady=(8, 2))
        self.hint = ttk.Label(base, style="Small.TLabel")
        self.hint.grid(row=6, column=0, columnspan=2, sticky="w")
        self.lock_check = ttk.Checkbutton(
            base, text="本次启用锁定，允许在选区内移动鼠标", variable=self.authorize
        )
        self.lock_check.grid(row=7, column=0, columnspan=2, sticky="w", pady=(7, 0))
        self.combine_check = ttk.Checkbutton(
            base, text="同时启用反向补偿", variable=self.combine, command=self._joint_changed
        )
        self.combine_check.grid(row=8, column=0, columnspan=2, sticky="w", pady=(3, 0))
        conf = cfg_get(self.server, "model.det_conf") or cfg_get(
            self.server, "tracker.track_low_thresh", 0.10
        )
        self.default_conf = float(conf)
        Settings(conf=self.default_conf)
        self._scale(tune, 0, "conf", "检测置信度", self.default_conf, 0.01, 1, 0.01)
        t = self.defaults
        field(tune, 2, "new", "新建轨迹门槛", t.new_track_thresh)
        field(tune, 3, "kpt", "单点置信度", t.min_keypoint_conf)
        field(tune, 4, "head", "头部平均置信度", t.min_head_conf)
        field(tune, 5, "count", "最少头点数", t.min_visible_head_keypoints, (1, 2, 3, 4, 5))
        field(tune, 6, "memory", "遮挡补偿  ms", f"{t.visibility_memory_s * 1000:g}")
        field(tune, 7, "lead", "预测提前量  ms", f"{t.latency_comp_ms:g}")
        ttk.Label(tune, text="降低建轨门槛可更早发现目标，也可能增加误检。", style="Small.TLabel").grid(
            row=8, column=0, columnspan=2, sticky="w", pady=4
        )
        self.reset_btn = ttk.Button(tune, text="恢复跟踪默认值", command=self._reset_tune)
        self.reset_btn.grid(row=9, column=0, columnspan=2, sticky="ew", pady=5)
        self.check = ttk.Checkbutton(
            output, text="本次启用锁定，允许在选区内移动鼠标", variable=self.authorize
        )
        self.check.grid(row=0, column=0, columnspan=2, sticky="w", pady=(4, 9))
        field(
            output,
            1,
            "key",
            "按住启用",
            cfg.hotkey,
            (*MOUSE_KEYS, "shift", "ctrl", "alt", "space"),
        )
        self._scale(output, 2, "speed_x", "水平速度", cfg.limits.speed_x, 0, 1, 0.01)
        self._scale(output, 4, "speed_y", "垂直速度", cfg.limits.speed_y, 0, 1, 0.01)
        field(output, 6, "scope", "锁定范围", FULL_REGION, (FULL_REGION, CENTER_REGION))
        field(output, 7, "age", "时效上限  ms", cfg.max_control_age_ms)
        field(output, 8, "platform", "本机系统", cfg.platform, ("auto", "windows", "macos"))
        field(
            output,
            9,
            "method",
            "采集后端",
            "mss" if sys.platform == "darwin" else cfg.capture_method,
            ("mss", "dxgi", "native_dxgi") if sys.platform == "win32" else ("mss",),
        )
        self.pointer_info = tk.StringVar(value="将鼠标移入选区并按住启用键，松开即停。Esc 结束。")
        ttk.Label(output, textvariable=self.pointer_info, style="Small.TLabel", width=1).grid(
            row=10, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )
        detail.rowconfigure(0, minsize=100)
        ttk.Label(detail, textvariable=self.details, justify="left", style="Small.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="ew"
        )
        self.still_btn = ttk.Button(detail, text="测静止抖动  3 秒", command=self._measure)
        self.still_btn.grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)
        ttk.Label(detail, textvariable=self.still, style="Small.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(detail, text="会话日志 · 仅保留在窗口内", foreground=MUTED).grid(
            row=3, column=0, sticky="w", pady=(12, 5)
        )
        ttk.Button(detail, text="清空", command=self._clear_log).grid(
            row=3, column=1, sticky="e", pady=4
        )
        self.log = ScrolledText(
            detail,
            width=32,
            height=6,
            font=(FONT, -12),
            bg=BG,
            fg=TEXT,
            wrap="word",
            padx=9,
            pady=7,
            relief="flat",
            state="disabled",
        )
        self.log.grid(row=4, column=0, columnspan=2, sticky="nsew")
        detail.rowconfigure(4, weight=1)
        footer = _header(root, self.summary, MUTED, 13)
        footer.grid(row=3, column=0, sticky="ew", padx=18, pady=(11, 13))
        self.tracking_controls = (top, actions, footer)
        self.motion_title = tk.Frame(root, bg=BG)
        tk.Label(self.motion_title, text="游戏压枪", bg=BG, fg=TEXT, font=(FONT, -22, "bold")).pack(
            side="left"
        )
        tk.Label(self.motion_title, text="PUBG  ·  PC", bg=BG, fg=MINT, font=(FONT, -14, "bold")).pack(
            side="right"
        )
        self.book.bind("<<NotebookTabChanged>>", self._show_page)

    def _show_page(self, _event=None):
        # Keep stop/pause accessible throughout any existing tracking session.
        selected = self.book.select() == str(self.motion_page)
        if not selected:
            self.motion_page.leave()
        self.motion_page.controls.set_blocked(
            self.closing or (self.running and not self.authorize.get())
        )
        show_motion = selected and not self.running
        for widget in self.tracking_controls:
            if show_motion:
                widget.grid_remove()
            else:
                widget.grid()
        if show_motion:
            self.motion_title.grid(row=0, column=0, sticky="ew", padx=17, pady=(14, 12))
        else:
            self.motion_title.grid_remove()

    def _state_color(self, *_):
        state = self.state.get()
        color = "#ffc2c8" if "失败" in state else AMBER if "降级" in state or state == "已暂停" else MINT
        self.status_label.configure(fg=color)

    def _browse(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择本地视频",
            filetypes=[("视频", tuple("*" + s for s in VIDEO_SUFFIXES))],
        )
        if path:
            self.path.set(path)

    def _reset_tune(self):
        if self.running:
            return
        for key in ("conf", "new", "kpt", "head", "count", "memory", "lead"):
            variable, value = self.initial[key]
            variable.set(value)

    def _restore_settings(self):
        if self.running:
            return
        for variable, value in self.initial.values():
            variable.set(value)
        self.path.set("")
        self._source_changed()

    def _source_changed(self, *_):
        self.authorize.set(False)
        self._hide_preview()
        self.state.set("就绪")
        self.summary.set("选择本机文件后启动" if self.mode.get() == VIDEO else "请确认输入区域后启动")
        self.sync()

    def _output_label(self):
        enabled = self.mode.get() == LOCAL and self.authorize.get()
        self.source.set("锁定已启用" if enabled else "仅观察")
        self._joint_changed()
        self.pointer_info.set("将鼠标移入选区并按住启用键，松开即停。Esc 结束。")

    def _pointer_surface(self, _event=None):
        if self.session and self.session.compensation is not None:
            self.session.on_controls = self.motion_page.controls._surface() != "external"

    def _joint_changed(self, enabled=None):
        panel = self.motion_page.controls
        can_link = self.mode.get() == LOCAL and self.authorize.get() and not self.closing
        plan = panel.plan()
        if enabled is None:
            enabled = self.combine.get()
        linked = can_link and plan is not None and enabled
        self.combine.set(linked)
        self.combine_check.configure(
            text=f"同时启用反向补偿  ·  {panel.gun.get()}  /  {panel.key.get()}",
            state="normal" if can_link and plan else "disabled",
        )
        panel.set_linked(linked if can_link else None)
        self.start_btn.configure(text="启动联动" if linked else "启动锁定" if can_link else "启动跟踪")
        if self.session:
            selected = plan if linked else None
            if selected != self.session.compensation:
                self.session.set_compensation(selected)
                self._pointer_surface()

    def sync(self):
        self._show_page()
        mode = self.mode.get()
        remote, video = mode == REMOTE, mode == VIDEO
        for panel, visible in (
            (self.video_area, video),
            (self.screen_area, not video),
            (self.remote_options, remote),
            (self.local_options, not remote),
        ):
            if visible:
                panel.grid()
            else:
                panel.grid_remove()
        if mode != LOCAL:
            self.authorize.set(False)
        self._output_label()
        self.hint.configure(
            text={
                VIDEO: "仅本机解码，不录屏、不联网。预览最多 8 FPS。",
                LOCAL: "留空使用主屏中心。启动后才会检查录屏权限。",
                REMOTE: "确认后将发送所选区域画面。仅在可信网络使用。",
            }[mode]
        )
        idle = not self.running and not self.closing
        active = self.running and not self.session.stop.is_set()
        for key, (_, widget, state) in self.fields.items():
            enabled = idle
            if key in ("host", "port", "protocol", "control"):
                enabled &= remote
            elif key in ("roi", "platform", "method"):
                enabled &= not video
            elif key in ("key", "scope"):
                enabled &= mode == LOCAL
            elif key not in ("age", "mode"):
                enabled &= not remote
            widget.configure(state=state if enabled else "disabled")
        for key, (_, slider) in self.sliders.items():
            enabled = key == "fps" or (key == "conf" and not remote) or mode == LOCAL
            slider.configure(state="normal" if enabled and (active or idle) else "disabled")
        for widget, enabled in (
            (self.start_btn, idle),
            (self.restore_btn, idle),
            (self.stop_btn, active),
            (self.pause_btn, active),
            (self.check, idle and mode == LOCAL),
            (self.lock_check, idle and mode == LOCAL),
            (self.pick_btn, idle and not video),
            (self.center_btn, idle and not video),
            (self.browse_btn, idle and video),
            (self.reset_btn, idle and not remote),
            (self.preview_btn, not remote and (active or idle)),
            (self.still_btn, active and not self.session.paused and self.session.ready),
        ):
            widget.configure(state="normal" if enabled else "disabled")
        self.pause_btn.configure(text="恢复" if active and self.session.paused else "暂停")

    def settings(self):
        return Settings(
            **{key: round(v.get(), 0 if key == "fps" else 2) for key, (v, _) in self.sliders.items()}
        )

    def build(self):
        f = {key: var.get().strip() for key, (var, *_) in self.fields.items()}
        live = self.settings()
        remote, video = f["mode"] == REMOTE, f["mode"] == VIDEO
        if f["mode"] not in (LOCAL, VIDEO, REMOTE):
            raise ValueError("请选择输入来源")
        roi = None if video else parse_region(f["roi"])
        try:
            common = replace(
                self.cfg,
                platform=f["platform"],
                capture_method=f["method"],
                max_control_age_ms=float(f["age"]),
                roi=roi,
                fps=live.fps,
                capture_output_index=0 if video else self.cfg.capture_output_index,
                replay_path=self.path.get() if video else None,
                local_enabled=not remote,
                execute=f["mode"] == LOCAL and self.authorize.get(),
            )
            if remote:
                return replace(
                    common,
                    server=f["host"],
                    protocol=f["protocol"],
                    video_port=int(f["port"]),
                    control_port=int(f["control"]),
                )
            tune = TrackingOptions(
                float(f["new"]),
                float(f["kpt"]),
                float(f["head"]),
                int(f["count"]),
                float(f["memory"]) / 1000,
                float(f["lead"]),
                full_region=common.execute and f["scope"] == FULL_REGION,
            )
        except ValueError as exc:
            raise ValueError("请检查时效、端口和跟踪参数，端口和头点数需为整数") from exc
        return replace(
            common,
            model=str(self.weights.with_name(f["model"])),
            device=f["device"],
            precision=f["precision"],
            hotkey=f["key"],
            conf=live.conf,
            tune=tune,
            limits=replace(self.cfg.limits, speed_x=live.speed_x, speed_y=live.speed_y),
        )

    def start(self):
        if self.running or self.closing:
            return
        if self.motion_page.controls.linked is None:
            self.motion_page.controls.stop()
        try:
            cfg = self.build()
            preflight(cfg)
            if not cfg.local_enabled and not messagebox.askokcancel(
                "确认远程观察",
                f"将通过 {cfg.protocol.upper()} 向 {cfg.server}:{cfg.video_port} 发送选定区域画面。"
                "TCP 和 UDP 为明文。仅在可信网络继续。",
                parent=self.root,
            ):
                return
            if cfg.replay_path is None and sys.platform == "darwin":
                from .platform_io import check_screen_permission

                check_screen_permission(request=True)
            self.display_age_ns = cfg.max_control_age_ms * 1e6
            session = Session(cfg.settings())
            if cfg.execute and self.combine.get():
                session.set_compensation(self.motion_page.controls.plan())
                session.on_controls = self.motion_page.controls._surface() != "external"
            session.preview_enabled = self.show_preview.get() and cfg.local_enabled
            worker = Thread(
                target=_run_session, args=(cfg, session, self.messages), name="capture", daemon=True
            )
            self._clear_log()
            worker.start()
        except (ValueError, OSError, RuntimeError) as exc:
            self.authorize.set(False)
            self.state.set("启动失败")
            self.summary.set("请检查输入和配置后重试")
            messagebox.showerror("无法启动", str(exc), parent=self.root)
            return
        self.worker, self.session = worker, session
        self.state.set("正在启动")
        self.summary.set("正在加载本地模型…" if cfg.local_enabled else "正在连接远程服务…")
        self.details.set("等待输入")
        self.still.set("请在目标静止时测量")
        self.sync()

    def pause(self):
        if self.running and not self.session.stop.is_set():
            self.session.pause(not self.session.paused)
            self.state.set("已暂停" if self.session.paused else "正在恢复")
            self._clear_image()
            self.sync()

    def stop(self):
        self.motion_page.controls.stop()
        if self.running:
            self.session.cancel()
            self.authorize.set(False)
            self._hide_preview()
            self.state.set("正在停止")
            self.summary.set("等待后台线程退出…")
            self.sync()

    def close(self):
        self.closing = True
        self.stop()
        if not self.running:
            self.root.after_cancel(self.after_id)
            self.root.destroy()

    def _measure(self):
        if self.running and self.session.ready and not self.session.paused:
            self.session.diagnostics.measure_stillness()

    def _clear_log(self):
        self.messages.clear()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _clear_image(self):
        if self.preview_window:
            self.preview_label.configure(image="", text="等待新画面")
        self.last_preview = self.photo = None

    def _hide_preview(self):
        self.show_preview.set(False)
        if self.session:
            self.session.preview_enabled = False
        self._clear_image()
        if self.preview_window:
            self.preview_window.destroy()
            self.preview_window = None

    def toggle_preview(self):
        if not self.show_preview.get() or self.mode.get() == REMOTE:
            self._hide_preview()
        elif self.running:
            self.session.preview_enabled = True

    def _render_preview(self):
        pair = self.session.preview
        if pair is None:
            if self.photo:
                self._clear_image()
            return
        frame, control = pair
        if frame.frame_id == self.last_preview or not self.show_preview.get():
            return
        from PIL import ImageTk

        image = preview_image(frame, control, (480, 360))
        if not self.preview_window:
            window = self.preview_window = tk.Toplevel(self.root)
            window.title("本机预览 · 最多 8 FPS")
            window.protocol("WM_DELETE_WINDOW", self._hide_preview)
            window.bind("<Escape>", lambda _: self.stop())
            self.preview_label = tk.Label(window, bg=BG, fg=MUTED)
            self.preview_label.pack(fill="both", expand=True)
        self.photo = ImageTk.PhotoImage(image, master=self.preview_window)
        self.preview_label.configure(image=self.photo)
        self.last_preview = frame.frame_id

    def _refresh(self):
        s = self.session
        d = s.diagnostics.snapshot()
        latency = f"{d['p50_ms']:.1f} / {d['p95_ms']:.1f} ms" if d["latency_samples"] else "暂无样本"
        backend = (
            " · ".join(s.backend).upper()
            if s.backend
            else ("远程" if self.mode.get() == REMOTE else "本机")
        )
        fallback = "已降级 · " if s.degraded else ""
        self.details.set(
            f"{fallback}{backend}    输入 {d['captured']}    决策 {d['decisions']}\n"
            f"延迟 P50 / P95   {latency}   最近 {d['latency_samples']} 帧\n"
            f"实测 {d['measured']}    预测 {d['predicted']}    丢失 {d['lost']}\n"
            f"覆盖 {d['input_overwrites']} 输入 / {d['result_overwrites']} 结果    超时 {d['stale']}\n"
            f"失效 {d['invalidated']}    回放跳帧 {d['replay_skipped']}    切换 {d['target_switches']}"
        )
        still = d["stillness"]
        if still["state"] == "running":
            self.still.set(f"测量中 · 剩余 {still['remaining_s']:.1f} 秒 · 有效 {still['samples']} 帧")
        elif still["state"] == "done":
            self.still.set(
                f"静止 RMS {still['rms_px']:.2f} px · 有效 {still['samples']} / {still['total']} 帧"
            )
        elif still["state"] == "invalid":
            self.still.set(still["reason"])
        if s.stop.is_set():
            return
        if s.paused:
            self.summary.set("已暂停 · 恢复后等待新画面")
            if self.authorize.get():
                self.source.set("锁定已暂停")
            if s.compensation:
                self.motion_page.controls.show_link_result(("已暂停", 0, (0, 0)))
            return
        if not s.ready:
            return
        if self.authorize.get():
            key = self.fields["key"][0].get()
            key = MOUSE_KEYS.get(key, key)
            status = f"请按住{key}" if s.pointer_status == "等待按键" else s.pointer_status
            if s.compensation:
                self._pointer_surface()
                result = s.compensation_result
                if self.book.select() == str(self.motion_page):
                    self.motion_page.controls.show_link_result(result)
                status += " · " + ("补偿中" if result[0] == "补偿中" else "联动")
            self.source.set(status)
            self.pointer_info.set(f"{key}  ·  {status}  ·  已发送 {s.pointer_moves} 次移动")
        state = "运行中 · 已降级" if s.degraded else "运行中"
        if self.state.get() != state:
            self.state.set(state)
        self.still_btn.configure(state="disabled" if still["state"] == "running" else "normal")
        prefix = (
            f"{s.replay_frame}/{s.replay_total or '?'} 帧"
            if s.replay_fps
            else f"采集 {d['capture_fps']} FPS"
        )
        message = f"{prefix} · 决策 {d['decision_fps']} FPS"
        latest = s.latest
        if (
            latest
            and s.accepts(latest[0].timestamp_capture_ns)
            and 0 <= now_ns() - latest[0].timestamp_capture_ns <= self.display_age_ns
        ):
            result, end = latest
            message += f" · {(end - result.timestamp_capture_ns) / 1e6:.1f} ms"
            if result.valid and result.keypoint_valid:
                message += f" · ID {result.track_id} ({result.head_x:.0f}, {result.head_y:.0f})"
        else:
            message += " · 等待新结果"
        self.summary.set(message)

    def drain(self):
        # Only the Tk thread renders frames and changes widgets. Reap before allowing restart.
        finished = self.running and not self.worker.is_alive()
        if self.messages:
            self.log.configure(state="normal")
            while self.messages:
                self.log.insert("end", self.messages.popleft() + "\n")
            self.log.delete("1.0", "end-160l")
            self.log.see("end")
            self.log.configure(state="disabled")
        if self.running:
            self._refresh()
            try:
                self._render_preview()
            except (ImportError, ValueError, OSError, RuntimeError, tk.TclError):
                self._hide_preview()
                self.messages.append("[预览] 无法显示，已关闭浮窗。请检查 Pillow 和 Tk。")
        if finished:
            self.worker.join()
            s = self.session
            self._hide_preview()
            self.authorize.set(False)
            if s.error is not None:
                self.state.set("运行失败")
                self.summary.set("请查看诊断日志，修正后重新启动")
                self.book.select(self.detail_page)
            else:
                self.state.set("回放结束" if s.replay_finished else "已停止")
                d = s.diagnostics.snapshot()
                self.summary.set(f"本次输入 {d['captured']} 帧 · 决策 {d['decisions']} 帧 · 详见诊断")
            self.worker = self.session = None
            self.sync()
        if self.closing and not self.running:
            self.root.destroy()
        else:
            self.after_id = self.root.after(100, self.drain)


def main():
    try:
        window = Window()
    except (ValueError, TypeError, OSError, ImportError, YAMLError) as exc:
        messagebox.showerror("无法启动", f"请检查 configs 下的 YAML 和项目依赖。\n{exc}")
        raise SystemExit(1) from exc
    window.root.mainloop()


if __name__ == "__main__":
    main()
