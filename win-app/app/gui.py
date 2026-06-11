"""Tkinter front-end for the Windows aim-assist client.

Layout (top → bottom):
  - Server / port / protocol
  - Speed knobs (fps, max_dx, max_dy, max_rate, max_predict_age_ms)
  - Hotkey toggle + key entry
  - [Test connection] button + status label
  - [Start] [Stop] buttons
  - Live log tail (scrollable read-only text)

The window keeps Tk's mainloop responsive by:
  - running the capture loop in `ClientRunner` (its own thread),
  - polling the log queue every 50 ms via `after()`,
  - running the TCP self-check in a one-shot worker thread (so DNS / connect
    timeouts don't freeze the UI).
"""
from __future__ import annotations

import queue
import socket
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
from typing import Optional

from .main import RunConfig
from .runner import ClientRunner


DEFAULTS = dict(
    # local = run the yolo-server pipeline in-process (no network). If the
    # local stack can't start (missing torch/weights/yolo-server), the runner
    # automatically falls back to the remote server below and logs why.
    mode="local",
    server="connect.bjb2.seetacloud.com",
    video_port="44253",
    protocol="tcp",
    fps="60",
    max_dx="256",
    max_dy="256",
    max_rate="18000",
    # 120 ms ≈ 7 frames of velocity-extrapolated server prediction: rides
    # through motion-blur dropout bursts on fast targets instead of freezing
    # at 2.4 frames. Matches configs/client_windows.yaml.
    max_predict_age_ms="120",
    hotkey_enabled=True,
    hotkey="right_mouse",
)


class AimAssistApp:
    def __init__(self) -> None:
        self.runner = ClientRunner()
        self.root = tk.Tk()
        self.root.title("YOLO Aim Assist")
        self.root.geometry("560x640")
        self.root.minsize(520, 560)

        # Form state
        self.mode_var = tk.StringVar(value=DEFAULTS["mode"])
        self.server_var = tk.StringVar(value=DEFAULTS["server"])
        self.port_var = tk.StringVar(value=DEFAULTS["video_port"])
        self.protocol_var = tk.StringVar(value=DEFAULTS["protocol"])
        self.fps_var = tk.StringVar(value=DEFAULTS["fps"])
        self.max_dx_var = tk.StringVar(value=DEFAULTS["max_dx"])
        self.max_dy_var = tk.StringVar(value=DEFAULTS["max_dy"])
        self.max_rate_var = tk.StringVar(value=DEFAULTS["max_rate"])
        self.max_predict_age_ms_var = tk.StringVar(value=DEFAULTS["max_predict_age_ms"])
        self.hotkey_enabled_var = tk.BooleanVar(value=DEFAULTS["hotkey_enabled"])
        self.hotkey_key_var = tk.StringVar(value=DEFAULTS["hotkey"])
        self.status_var = tk.StringVar(value="idle")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(50, self._drain_log)

    # ---- layout ----
    def _build_ui(self) -> None:
        pad = dict(padx=8, pady=4)
        frm = ttk.Frame(self.root)
        frm.pack(fill="both", expand=True, padx=10, pady=10)

        # --- Inference / Server ---
        srv = ttk.LabelFrame(frm, text="Inference")
        srv.pack(fill="x", **pad)
        srv.columnconfigure(1, weight=1)

        ttk.Label(srv, text="Mode:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.mode_combo = ttk.Combobox(
            srv, textvariable=self.mode_var, values=("local", "remote"),
            state="readonly", width=8,
        )
        self.mode_combo.grid(row=0, column=1, sticky="w", padx=6, pady=4)
        self.mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_mode_state())
        ttk.Label(
            srv,
            text="local = in-process pipeline (falls back to the server below on failure)",
            foreground="#666",
        ).grid(row=0, column=2, columnspan=2, sticky="w", padx=6, pady=4)

        ttk.Label(srv, text="Host:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.server_entry = ttk.Entry(srv, textvariable=self.server_var)
        self.server_entry.grid(row=1, column=1, columnspan=3, sticky="ew", padx=6, pady=4)

        ttk.Label(srv, text="Port:").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        self.port_entry = ttk.Entry(srv, textvariable=self.port_var, width=10)
        self.port_entry.grid(row=2, column=1, sticky="w", padx=6, pady=4)

        ttk.Label(srv, text="Protocol:").grid(row=2, column=2, sticky="e", padx=6, pady=4)
        self.protocol_combo = ttk.Combobox(
            srv, textvariable=self.protocol_var, values=("tcp", "udp"),
            state="readonly", width=6,
        )
        self.protocol_combo.grid(row=2, column=3, sticky="w", padx=6, pady=4)

        self.test_btn = ttk.Button(srv, text="Test connection", command=self._on_test)
        self.test_btn.grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=4)
        ttk.Label(srv, textvariable=self.status_var, foreground="#555").grid(
            row=3, column=2, columnspan=2, sticky="w", padx=6, pady=4
        )

        # --- Speed ---
        spd = ttk.LabelFrame(frm, text="Speed")
        spd.pack(fill="x", **pad)
        for i in range(8):
            spd.columnconfigure(i, weight=1)

        ttk.Label(spd, text="FPS").grid(row=0, column=0, sticky="e", padx=6, pady=4)
        ttk.Entry(spd, textvariable=self.fps_var, width=8).grid(row=0, column=1, sticky="w", padx=6, pady=4)

        ttk.Label(spd, text="max-dx").grid(row=0, column=2, sticky="e", padx=6, pady=4)
        ttk.Entry(spd, textvariable=self.max_dx_var, width=8).grid(row=0, column=3, sticky="w", padx=6, pady=4)

        ttk.Label(spd, text="max-dy").grid(row=0, column=4, sticky="e", padx=6, pady=4)
        ttk.Entry(spd, textvariable=self.max_dy_var, width=8).grid(row=0, column=5, sticky="w", padx=6, pady=4)

        ttk.Label(spd, text="max-rate").grid(row=0, column=6, sticky="e", padx=6, pady=4)
        ttk.Entry(spd, textvariable=self.max_rate_var, width=8).grid(row=0, column=7, sticky="w", padx=6, pady=4)

        ttk.Label(spd, text="predict-age-ms").grid(row=1, column=0, sticky="e", padx=6, pady=4)
        ttk.Entry(spd, textvariable=self.max_predict_age_ms_var, width=8).grid(row=1, column=1, sticky="w", padx=6, pady=4)

        # --- Hotkey ---
        hk = ttk.LabelFrame(frm, text="Hold-to-aim")
        hk.pack(fill="x", **pad)
        hk.columnconfigure(2, weight=1)

        ttk.Checkbutton(
            hk, text="enabled", variable=self.hotkey_enabled_var,
            command=self._sync_hotkey_state,
        ).grid(row=0, column=0, sticky="w", padx=6, pady=4)

        ttk.Label(hk, text="Key:").grid(row=0, column=1, sticky="e", padx=6, pady=4)
        self.hotkey_entry = ttk.Entry(hk, textvariable=self.hotkey_key_var, width=18)
        self.hotkey_entry.grid(row=0, column=2, sticky="w", padx=6, pady=4)

        ttk.Label(
            hk,
            text="names: right_mouse / lmb / mouse4 / shift / ctrl / alt / f1..f24 / a..z / 0..9, or 0x.. raw VK",
            foreground="#666", wraplength=520, justify="left",
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 4))

        # --- Buttons ---
        btns = ttk.Frame(frm)
        btns.pack(fill="x", **pad)
        self.start_btn = ttk.Button(btns, text="Start", command=self._on_start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        # --- Log ---
        log_frame = ttk.LabelFrame(frm, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_widget = scrolledtext.ScrolledText(
            log_frame, wrap="word", state="disabled", height=16, font=("Consolas", 9),
        )
        self.log_widget.pack(fill="both", expand=True, padx=4, pady=4)

    # ---- actions ----
    def _on_test(self) -> None:
        try:
            host, port, protocol = self._read_server()
        except ValueError as exc:
            self._set_status(f"input invalid: {exc}", ok=False)
            return
        self.test_btn.configure(state="disabled")
        self._set_status(f"connecting to {host}:{port} ({protocol}) …", ok=None)
        threading.Thread(
            target=self._do_test, args=(host, port, protocol), daemon=True, name="conn-test",
        ).start()

    def _do_test(self, host: str, port: int, protocol: str) -> None:
        if protocol == "tcp":
            try:
                sock = socket.create_connection((host, port), timeout=3.0)
                sock.close()
                self._post(lambda: self._set_status(f"✓ TCP reachable: {host}:{port}", ok=True))
            except (socket.timeout, OSError) as exc:
                self._post(lambda: self._set_status(f"✗ {type(exc).__name__}: {exc}", ok=False))
        else:
            # UDP has no handshake; resolve + send-then-recv a small probe so
            # the user at least learns the address is routable.
            try:
                addr = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM)[0][4]
                self._post(lambda: self._set_status(
                    f"⚠ UDP cannot be acked; resolved {host} → {addr[0]}:{addr[1]}",
                    ok=None,
                ))
            except OSError as exc:
                self._post(lambda: self._set_status(f"✗ DNS: {exc}", ok=False))
        self._post(lambda: self.test_btn.configure(state="normal"))

    def _on_start(self) -> None:
        if self.runner.is_running():
            self._append_log("[gui] already running")
            return
        try:
            cfg = self._build_cfg()
        except ValueError as exc:
            self._append_log(f"[gui] config invalid: {exc}")
            return
        if not self.runner.start(cfg):
            self._append_log("[gui] start refused (already running)")
            return
        self._set_running(True)
        if cfg.local_enabled:
            self._append_log(
                f"[gui] starting local in-process pipeline "
                f"(fallback: {cfg.server}:{cfg.video_port} {cfg.protocol})"
            )
        else:
            self._append_log(f"[gui] starting {cfg.server}:{cfg.video_port} ({cfg.protocol})")

    def _on_stop(self) -> None:
        if not self.runner.is_running():
            self._set_running(False)
            return
        self._append_log("[gui] stop requested")
        self.runner.stop()
        # Keep buttons in transitional state; the runner emits "[runner] stopped"
        # when the loop actually exits and `_drain_log` will flip _set_running(False).
        self.stop_btn.configure(state="disabled")

    def _on_close(self) -> None:
        if self.runner.is_running():
            self.runner.stop()
            self.runner.join(timeout=2.0)
        self.root.destroy()

    # ---- helpers ----
    def _read_server(self) -> tuple[str, int, str]:
        host = self.server_var.get().strip()
        if not host:
            raise ValueError("host is empty")
        try:
            port = int(self.port_var.get().strip())
        except ValueError as exc:
            raise ValueError(f"port not an integer: {exc}") from exc
        if not (1 <= port <= 65535):
            raise ValueError("port must be in [1, 65535]")
        protocol = self.protocol_var.get().strip().lower()
        if protocol not in ("tcp", "udp"):
            raise ValueError(f"unknown protocol {protocol!r}")
        return host, port, protocol

    def _build_cfg(self) -> RunConfig:
        host, port, protocol = self._read_server()
        try:
            fps = float(self.fps_var.get())
            max_dx = float(self.max_dx_var.get())
            max_dy = float(self.max_dy_var.get())
            max_rate = float(self.max_rate_var.get())
            max_predict_age_ms = float(self.max_predict_age_ms_var.get())
        except ValueError as exc:
            raise ValueError(f"speed field not a number: {exc}") from exc

        hotkey: Optional[str]
        if self.hotkey_enabled_var.get():
            hotkey = self.hotkey_key_var.get().strip() or "right_mouse"
        else:
            hotkey = "none"

        return RunConfig(
            server=host,
            video_port=port,
            control_port=port,  # ignored under TCP, harmless under UDP for the loopback case
            protocol=protocol,
            # local mode: in-process pipeline; the remote fields above stay as
            # the automatic fallback target. server_config/server_dir are
            # auto-discovered from the monorepo layout (see local_pipeline.py).
            local_enabled=self.mode_var.get().strip().lower() == "local",
            fps=fps,
            jpeg_quality=72,
            roi=None,
            execute=True,
            max_dx=max_dx,
            max_dy=max_dy,
            max_rate=max_rate,
            deadzone_px=1.0,
            max_predict_age_ms=max_predict_age_ms,
            watchdog_ms=100.0,
            max_control_age_ms=120.0,
            metrics_interval_s=2.0,
            hotkey=hotkey,
        )

    def _sync_hotkey_state(self) -> None:
        self.hotkey_entry.configure(state="normal" if self.hotkey_enabled_var.get() else "disabled")

    def _sync_mode_state(self) -> None:
        """Grey out the remote-only widgets in local mode. They stay editable
        as the fallback target's settings, so 'disabled' (not hidden) — the
        user can still see where a failed local start would connect."""
        local = self.mode_var.get().strip().lower() == "local"
        self.server_entry.configure(state="disabled" if local else "normal")
        self.port_entry.configure(state="disabled" if local else "normal")
        self.protocol_combo.configure(state="disabled" if local else "readonly")
        self.test_btn.configure(state="disabled" if local else "normal")

    def _set_running(self, running: bool) -> None:
        if running:
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
        else:
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")

    def _set_status(self, text: str, ok: Optional[bool]) -> None:
        color = "#0a7d34" if ok else ("#b00020" if ok is False else "#555")
        self.status_var.set(text)
        # ttk.Label foreground is set via style; cheaper to recolor by recreating? No —
        # ttk doesn't expose direct fg override, but the default style respects state.
        # Simpler: use a tk.Label for status. We already used ttk.Label; recolor via
        # configure on the underlying widget by walking up.
        for child in self.root.winfo_children():
            self._recolor_status_labels(child, color)

    def _recolor_status_labels(self, widget: tk.Misc, color: str) -> None:
        for c in widget.winfo_children():
            if isinstance(c, ttk.Label) and c.cget("textvariable") == str(self.status_var):
                try:
                    c.configure(foreground=color)
                except tk.TclError:
                    pass
            self._recolor_status_labels(c, color)

    def _append_log(self, line: str) -> None:
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", line + "\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def _drain_log(self) -> None:
        try:
            while True:
                line = self.runner.log_queue.get_nowait()
                self._append_log(line)
                if line == "[runner] stopped":
                    self._set_running(False)
        except queue.Empty:
            pass
        self.root.after(50, self._drain_log)

    def _post(self, fn) -> None:
        """Marshal a call onto the Tk main thread."""
        self.root.after(0, fn)

    def run(self) -> None:
        self._sync_hotkey_state()
        self._sync_mode_state()
        self.root.mainloop()


def main() -> None:
    AimAssistApp().run()


if __name__ == "__main__":
    main()
