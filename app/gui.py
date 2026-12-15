"""Desktop configuration and live controls. All Tk calls stay on the UI thread."""

from __future__ import annotations

import sys
import tkinter as tk
from collections import deque
from dataclasses import replace
from pathlib import Path
from threading import Thread
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from server.common import cfg_get, load_yaml_config
from server.protocol import now_ns

from .main import ROOT, build_run_config, parse_args, run
from .platform_io import select_platform
from .session import Session, Settings

LOCAL = "本机推理"
REMOTE = "远程观察"
MODELS = tuple(f"yolo26{size}-pose.pt" for size in "lms")


def _run_session(cfg, session, messages):
    try:
        run(cfg, session=session, log=messages.append)
    except Exception as exc:
        messages.append(f"[错误] {type(exc).__name__} · {exc}")
    finally:
        session.cancel()
        messages.append("已停止")


class Window:
    def __init__(self):
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        self.root = root = tk.Tk()
        root.title("YOLO 26  ·  实时姿态跟踪")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop())
        self.worker = None
        self.session = None
        self.messages = deque(maxlen=128)
        self.closing = False
        self.fields = {}
        self.sliders = {}
        self.summary = tk.StringVar(value="等待采集")
        self.state = tk.StringVar(value="就绪")
        self.authorize = tk.BooleanVar(value=False)
        config = ROOT / "configs/client.yaml"
        self.cfg = build_run_config(parse_args(["--config", str(config)] if config.is_file() else []))
        server_file = Path(self.cfg.local_server_config or ROOT / "configs/server.yaml")
        server = load_yaml_config(str(server_file)) if server_file.is_file() else {}
        self.weights = (
            server_file.parent / (cfg_get(server, "model.model_path") or "../model/" + MODELS[0])
        ).resolve()
        if not self.weights.is_file():
            base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
            self.weights = base / "model" / self.weights.name
        cfg = self.cfg
        frame = ttk.Frame(root, padding=(18, 14))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="实时姿态跟踪", font=("TkDefaultFont", 18, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(frame, textvariable=self.state).grid(row=0, column=1, sticky="e")
        frame.columnconfigure((0, 1), weight=1)
        frame.rowconfigure(6, weight=1)

        def section(row, title):
            area = ttk.LabelFrame(frame, text=title, padding=(10, 6))
            area.grid(row=row, column=0, columnspan=2, sticky="nsew", pady=(9, 0))
            area.columnconfigure((1, 3), weight=1)
            return area

        def field(area, index, key, label, value, options=None):
            row, col = divmod(index, 2)
            ttk.Label(area, text=label).grid(row=row, column=col * 2, padx=(4, 10), pady=3, sticky="w")
            var = tk.StringVar(root, value=value)
            widget = (
                ttk.Combobox(area, textvariable=var, values=options, width=19)
                if options
                else ttk.Entry(area, textvariable=var, width=20)
            )
            widget.grid(row=row, column=col * 2 + 1, sticky="ew", padx=(0, 8), pady=3)
            self.fields[key] = (var, widget, "readonly" if options else "normal")
            return var

        profile = section(1, "会话配置")
        self.mode = field(profile, 0, "mode", "运行方式", LOCAL, (LOCAL, REMOTE))
        field(profile, 1, "platform", "系统", cfg.platform, ("auto", "windows", "macos"))
        field(
            profile,
            2,
            "model",
            "姿态模型",
            self.weights.name,
            tuple(dict.fromkeys((self.weights.name, *MODELS))),
        )
        field(
            profile,
            3,
            "device",
            "推理设备",
            cfg_get(server, "model.device", "auto"),
            ("auto", "mps", "cuda", "cpu"),
        )
        field(
            profile,
            4,
            "precision",
            "计算精度",
            cfg_get(server, "model.precision", "auto"),
            ("auto", "fp32", "fp16"),
        )
        field(
            profile,
            5,
            "method",
            "画面采集",
            "mss" if sys.platform == "darwin" else cfg.capture_method,
            ("mss", "dxgi", "native_dxgi") if sys.platform == "win32" else ("mss",),
        )
        field(profile, 6, "roi", "区域 x y w h", " ".join(map(str, cfg.roi)) if cfg.roi else "")
        field(profile, 7, "age", "时效上限 ms", cfg.max_control_age_ms)
        field(profile, 8, "host", "远程地址", cfg.server)
        field(profile, 9, "protocol", "传输协议", cfg.protocol, ("quic", "tcp", "udp"))
        field(profile, 10, "port", "视频端口", cfg.video_port)
        field(profile, 11, "control", "控制端口", cfg.control_port)
        self.mode.trace_add("write", lambda *_: self.sync())

        live = section(2, "实时参数")
        conf = cfg_get(server, "model.det_conf") or cfg_get(server, "tracker.track_low_thresh", 0.1)
        for i, (key, label, value, low, high, res) in enumerate(
            (
                ("conf", "检测置信度  conf", conf, 0.01, 1, 0.01),
                ("fps", "采集上限  FPS", cfg.fps, 1, 240, 1),
                ("speed_x", "水平速度  speed_x", cfg.limits.speed_x, 0, 1, 0.01),
                ("speed_y", "垂直速度  speed_y", cfg.limits.speed_y, 0, 1, 0.01),
            )
        ):
            row, col = divmod(i, 2)
            ttk.Label(live, text=label).grid(row=row * 2, column=col * 2, sticky="w", padx=6)
            var = tk.DoubleVar(root, value=value)
            scale = tk.Scale(
                live,
                variable=var,
                from_=low,
                to=high,
                resolution=res,
                orient="horizontal",
                length=235,
                highlightthickness=0,
                borderwidth=0,
                command=self.update_settings,
            )
            scale.grid(row=row * 2 + 1, column=col * 2, columnspan=2, sticky="ew", padx=5)
            self.sliders[key] = (var, scale)

        output = section(3, "鼠标授权  ·  留空区域时仅使用主屏中央 640 × 640")
        self.check = ttk.Checkbutton(output, text="仅本次允许在区域内移动鼠标", variable=self.authorize)
        self.check.grid(row=0, column=0, columnspan=2, sticky="w")
        field(
            output,
            1,
            "key",
            "按住启用",
            cfg.hotkey,
            ("right_mouse", "middle_mouse", "mouse4", "mouse5", "shift", "ctrl", "alt", "space"),
        )
        ttk.Label(output, text="默认仅观察。松开启用键即停止移动，Esc 急停并结束会话。").grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 0)
        )
        actions = ttk.Frame(frame)
        actions.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        actions.columnconfigure((0, 1, 2), weight=1)
        self.start_btn = ttk.Button(actions, text="启动", command=self.start)
        self.pause_btn = ttk.Button(actions, text="暂停", command=self.pause)
        self.stop_btn = ttk.Button(actions, text="急停  Esc", command=self.stop)
        for col, btn in enumerate((self.start_btn, self.pause_btn, self.stop_btn)):
            btn.grid(row=0, column=col, sticky="ew", padx=3)
        ttk.Label(frame, textvariable=self.summary).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        self.log = ScrolledText(frame, height=4, width=72, wrap="word", state="disabled")
        self.log.grid(row=6, column=0, columnspan=2, sticky="nsew", pady=(10, 0))
        self.sync()
        self.root.after(80, self.drain)

    @property
    def running(self):
        return self.worker is not None

    def sync(self):
        local = self.mode.get() == LOCAL
        if not local:
            self.authorize.set(False)
        for key, (_, widget, state) in self.fields.items():
            remote = key in ("host", "protocol", "port", "control")
            only_local = key in ("model", "device", "precision", "key")
            enabled = not self.running and not (local and remote or not local and only_local)
            widget.configure(state=state if enabled else "disabled")
        self.check.configure(state="normal" if local and not self.running else "disabled")
        for key, (_, scale) in self.sliders.items():
            scale.configure(state="normal" if local or key == "fps" else "disabled")
        self.start_btn.configure(state="disabled" if self.running else "normal")
        self.pause_btn.configure(state="normal" if self.running else "disabled", text="暂停")
        self.stop_btn.configure(state="normal" if self.running else "disabled")

    def settings(self):
        return Settings(**{key: v.get() for key, (v, _) in self.sliders.items()})

    def update_settings(self, *_):
        if self.running:
            self.session.update(self.settings())

    def build(self):
        f = {k: v.get().strip() for k, (v, *_) in self.fields.items()}
        live = self.settings()
        local = f["mode"] == LOCAL
        select_platform(f["platform"])
        roi = tuple(map(int, f["roi"].replace(",", " ").split())) if f["roi"] else None
        if roi is not None and len(roi) != 4:
            raise ValueError("区域需要四个整数 x y w h")
        return replace(
            self.cfg,
            platform=f["platform"],
            local_enabled=local,
            model=str(self.weights.with_name(f["model"])),
            device=f["device"],
            precision=f["precision"],
            capture_method=f["method"],
            max_control_age_ms=float(f["age"]),
            roi=roi,
            server=f["host"],
            video_port=int(f["port"]),
            control_port=int(f["control"]),
            protocol=f["protocol"],
            execute=local and self.authorize.get(),
            hotkey=f["key"],
            conf=live.conf,
            fps=live.fps,
            limits=replace(self.cfg.limits, speed_x=live.speed_x, speed_y=live.speed_y),
        )

    def start(self):
        if self.running or self.closing:
            return
        try:
            cfg = self.build()
            if not cfg.local_enabled and not messagebox.askokcancel(
                "确认远程观察",
                f"将向 {cfg.server}:{cfg.video_port} 发送选定区域的画面。仅在可信网络继续。",
            ):
                return
            cfg.validate()
            if sys.platform == "darwin":
                from .platform_io import check_screen_permission

                check_screen_permission(request=True)
            self.display_age_ns = cfg.max_control_age_ms * 1e6
            self.session = Session(cfg.settings())
            worker = Thread(
                target=_run_session, args=(cfg, self.session, self.messages), name="capture", daemon=True
            )
            worker.start()
            self.worker = worker
            self.state.set("正在启动")
            self.sync()
        except (ValueError, OSError) as exc:
            messagebox.showerror("检查参数", str(exc))

    def pause(self):
        session = self.session
        if session:
            session.pause(not session.paused)
            self.pause_btn.configure(text="恢复" if session.paused else "暂停")
            self.state.set("已暂停" if session.paused else "运行中")

    def stop(self):
        if self.running:
            self.session.cancel()
            self.state.set("正在停止")
            self.pause_btn.configure(state="disabled")

    def close(self):
        self.closing = True
        self.stop()

    def drain(self):
        lines = self.messages
        if lines:
            self.log.configure(state="normal")
            while lines:
                line = lines.popleft()
                if (
                    line.startswith(("[macos]", "[windows]"))
                    and self.running
                    and not self.session.paused
                ):
                    self.state.set("运行中")
                self.log.insert("end", line + "\n")
            self.log.delete("1.0", "end-160l")
            self.log.see("end")
            self.log.configure(state="disabled")
        if self.running:
            session = self.session
            latest = session.latest
            message = f"采集 {session.capture_fps:.1f} FPS"
            if latest and session.accepts(latest[0].timestamp_capture_ns):
                result, end = latest
                if 0 <= now_ns() - result.timestamp_capture_ns <= self.display_age_ns:
                    message += f"    处理 {(end - result.timestamp_capture_ns) / 1e6:.1f} ms"
                    if result.valid and result.keypoint_valid:
                        message += f"    ID {result.track_id}    位置 ({result.head_x:.0f}, {result.head_y:.0f})    置信度 {result.confidence:.2f}"
                else:
                    message += "    等待新结果"
            self.summary.set("已暂停" if session.paused else message)
        if self.running and not self.worker.is_alive():
            self.worker = self.session = None
            self.authorize.set(False)
            self.state.set("已停止")
            self.summary.set("等待采集")
            self.sync()
        if self.closing and not self.running:
            self.root.destroy()
        else:
            self.root.after(80, self.drain)


def main():
    Window().root.mainloop()


if __name__ == "__main__":
    main()
