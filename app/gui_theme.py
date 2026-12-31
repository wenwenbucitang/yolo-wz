"""Shared dark Tk palette and widget styles."""

import sys
from tkinter import ttk

BG, PANEL, FIELD, LINE = "#10141c", "#1a202b", "#262f3e", "#344155"
TEXT, MUTED, MINT, AMBER = "#f1f5fb", "#acbbce", "#65e6c3", "#ffcc81"
FONT = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"


def apply_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", "#176351")
    root.option_add("*TCombobox*Listbox.font", (FONT, -14))
    style.configure(
        ".",
        font=(FONT, -14),
        background=PANEL,
        foreground=TEXT,
        bordercolor=LINE,
        lightcolor=PANEL,
        darkcolor=PANEL,
        focuscolor=MINT,
    )
    style.configure("TFrame", background=PANEL)
    style.configure("TLabel", background=PANEL)
    style.configure("Small.TLabel", font=(FONT, -12), foreground=MUTED)
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=0)
    style.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(13, 9), borderwidth=0)
    style.map(
        "TNotebook.Tab",
        background=[("selected", PANEL), ("active", FIELD)],
        foreground=[("selected", MINT), ("active", TEXT)],
    )
    for key in ("TEntry", "TCombobox"):
        style.configure(
            key,
            fieldbackground=FIELD,
            background=FIELD,
            foreground=TEXT,
            padding=6,
            arrowcolor=MUTED,
            insertcolor=TEXT,
            bordercolor=LINE,
            lightcolor=FIELD,
            darkcolor=FIELD,
        )
        style.map(
            key,
            fieldbackground=[("disabled", PANEL), ("readonly", FIELD)],
            foreground=[("disabled", "#8491a3"), ("readonly", TEXT)],
            bordercolor=[("focus", MINT)],
            background=[("active", LINE)],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", TEXT)],
        )
    style.configure(
        "TCheckbutton", background=PANEL, indicatorbackground=FIELD, indicatorforeground=TEXT
    )
    style.map(
        "TCheckbutton",
        background=[("active", PANEL)],
        foreground=[("disabled", "#8594a9")],
        indicatorbackground=[("selected", "#167962"), ("active", LINE)],
    )
    for name, color, ink, hover in (
        ("TButton", FIELD, TEXT, LINE),
        ("Start.TButton", MINT, "#0c2c25", "#8bf4d7"),
        ("Stop.TButton", "#492731", "#ffc2c8", "#66333e"),
    ):
        style.configure(
            name,
            padding=(10, 8),
            background=color,
            foreground=ink,
            anchor="center",
            borderwidth=0,
            relief="flat",
            font=(FONT, -14, "bold"),
        )
        style.map(
            name,
            background=[("disabled", "#1c2330"), ("pressed", LINE), ("active", hover)],
            foreground=[("disabled", "#778599")],
            focuscolor=[("focus", ink)],
        )
    style.configure("Horizontal.TScale", troughcolor=FIELD, background=MINT, borderwidth=0)
    style.map("Horizontal.TScale", background=[("disabled", LINE), ("active", "#91f6dc")])
