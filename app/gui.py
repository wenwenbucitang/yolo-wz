"""A compact desktop controller with an optional, throttled local preview."""

from __future__ import annotations

import sys
import tkinter as tk
from collections import deque
from dataclasses import replace
from pathlib import Path
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from server.common import cfg_get, load_yaml_config
from server.protocol import now_ns

from .main import ROOT, build_run_config, parse_args, run
from .platform_io import select_platform
from .preview import pick_region, preview_image
from .replay import VIDEO_SUFFIXES
from .session import Session, Settings
from .tuning import TrackingOptions

LOCAL, VIDEO, REMOTE = "本机屏幕", "本地视频", "远程观察"
MODELS = tuple(f"yolo26{size}-pose.pt" for size in "lms")
BG, PANEL, FIELD, LINE = "#10141c", "#1a202b", "#262f3e", "#344155"
TEXT, MUTED, MINT, AMBER = "#f1f5fb", "#acbbce", "#65e6c3", "#ffcc81"
FONT = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"


def _run_session(cfg, session, messages):
    try:
        run(cfg, session=session, log=messages.append)
    except Exception as exc:
        messages.append(f"[错误] {type(exc).__name__} · {exc}")
    finally:
        session.cancel()


def _theme(root):
    style=ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.background",FIELD)
    root.option_add("*TCombobox*Listbox.foreground",TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground","#176351")
    root.option_add("*TCombobox*Listbox.font",(FONT,-14))
    style.configure(".",font=(FONT,-14),background=PANEL,foreground=TEXT,
                    bordercolor=LINE,lightcolor=PANEL,darkcolor=PANEL,focuscolor=MINT)
    style.configure("TFrame",background=PANEL)
    style.configure("TLabel",background=PANEL)
    style.configure("Small.TLabel",font=(FONT,-12),foreground=MUTED)
    style.configure("TNotebook",background=BG,borderwidth=0,tabmargins=0)
    style.configure("TNotebook.Tab",background=BG,foreground=MUTED,padding=(13,9),borderwidth=0)
    style.map("TNotebook.Tab",background=[("selected",PANEL),("active",FIELD)],
              foreground=[("selected",MINT),("active",TEXT)])
    for key in ("TEntry","TCombobox"):
        style.configure(key, fieldbackground=FIELD,background=FIELD, foreground=TEXT, padding=6,
                        arrowcolor=MUTED,insertcolor=TEXT,bordercolor=LINE,lightcolor=FIELD,darkcolor=FIELD)
        style.map(key,fieldbackground=[("disabled",PANEL),("readonly",FIELD)],
                  foreground=[("disabled","#8491a3"),("readonly",TEXT)],
                  bordercolor=[("focus",MINT)],background=[("active",LINE)],
                  selectbackground=[("readonly",FIELD)],selectforeground=[("readonly",TEXT)])
    style.configure("TCheckbutton",background=PANEL,indicatorbackground=FIELD,indicatorforeground=TEXT)
    style.map("TCheckbutton",background=[("active",PANEL)],foreground=[("disabled","#8594a9")],
              indicatorbackground=[("selected","#167962"),("active",LINE)])
    for name,color,ink,hover in (
        ("TButton",FIELD,TEXT,LINE),
        ("Start.TButton",MINT,"#0c2c25","#8bf4d7"),
        ("Stop.TButton","#492731","#ffc2c8","#66333e"),
    ):
        style.configure(name,padding=(10,8),background=color,foreground=ink,anchor="center",
                        borderwidth=0,relief="flat",font=(FONT,-14,"bold"))
        style.map(name,background=[("disabled","#1c2330"),("pressed",LINE),("active",hover)],
                  foreground=[("disabled","#778599")],focuscolor=[("focus",ink)])
    style.configure("Horizontal.TScale",troughcolor=FIELD,background=MINT,borderwidth=0)
    style.map("Horizontal.TScale",background=[("disabled",LINE),("active","#91f6dc")])


def parse_region(value):
    if not value.strip():
        return None
    try:
        raw=tuple(map(int,value.replace(","," ").split()))
        if len(raw)==4:
            return raw
    except ValueError:
        pass
    raise ValueError("区域需要四个整数 x y 宽 高，也可以直接框选")


def _header(parent,variable,color,size=13,bold=False):
    return tk.Label(parent,textvariable=variable,bg=BG,fg=color,anchor="w",
                    font=(FONT,-size,"bold" if bold else "normal"))


class Window:
    def __init__(self):
        if sys.platform=="win32":
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        root=self.root=tk.Tk()
        _theme(root)
        root.title("YOLO WZ  ·  姿态跟踪")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>",lambda _:self.stop())
        self.worker=self.session=None
        self.closing=False
        self.messages=deque(maxlen=100)
        self.fields={}
        self.sliders={}
        self.state=tk.StringVar(value="就绪")
        self.summary=tk.StringVar(value="选择输入后启动")
        self.source=tk.StringVar(value="仅观察")
        self.authorize=tk.BooleanVar(value=False)
        self.show_preview=tk.BooleanVar(value=False)
        self.details=tk.StringVar(value="尚无本次会话数据")
        self.still=tk.StringVar(value="请在目标静止时测量")
        self.path=tk.StringVar(value="")
        self.preview_window=self.photo=None
        self.last_preview=None
        self.updated=0
        config=ROOT/"configs/client.yaml"
        cfg=self.cfg=build_run_config(parse_args(["--config",str(config)] if config.is_file() else []))
        server_file=Path(cfg.local_server_config or ROOT/"configs/server.yaml")
        self.server=load_yaml_config(str(server_file)) if server_file.is_file() else {}
        self.weights=(server_file.parent/(cfg_get(self.server,"model.model_path") or "../model/"+MODELS[0])).resolve()
        if not self.weights.is_file():
            base=Path(sys.executable).parent if getattr(sys,"frozen",False) else Path.cwd()
            self.weights=base/"model"/self.weights.name
        self.defaults=TrackingOptions.from_config(self.server)
        self._layout()
        self.mode.trace_add("write",self._source_changed)
        self.authorize.trace_add("write",lambda *_:self._output_label())
        self.sync()
        root.update_idletasks()
        width=max(424,root.winfo_reqwidth())
        height=root.winfo_reqheight()
        root.minsize(width,height)
        root.geometry(f"{width}x{height}+12+42")
        root.after(100,self.drain)

    @property
    def running(self):
        return self.worker is not None

    def _field(self,panel,row,key,label,value,options=None):
        ttk.Label(panel,text=label).grid(row=row,column=0,sticky="w",padx=(0,12),pady=5)
        var=tk.StringVar(value=value)
        widget=(ttk.Combobox(panel,textvariable=var,values=options,width=15)
                if options else ttk.Entry(panel,textvariable=var,width=14))
        widget.grid(row=row,column=1,sticky="ew",pady=4)
        self.fields[key]=(var,widget,"readonly" if options else "normal")
        return var

    def _scale(self,panel,row,key,title,initial,low,high,step):
        label=ttk.Label(panel,text=title)
        label.grid(row=row,column=0,sticky="w",pady=(9,2))
        value=tk.DoubleVar(value=initial)
        reading=ttk.Label(panel,foreground=MINT)
        reading.grid(row=row,column=1,sticky="e",pady=(9,2))
        def adjust(*_):
            n=round(value.get()/step)*step
            reading.configure(text=f"{n:.2f}" if step < 1 else str(int(n)))
            if self.running:
                self.session.update(self.settings())
        scale=ttk.Scale(panel,variable=value,from_=low,to=high,command=adjust)
        scale.grid(row=row+1,column=0,columnspan=2,sticky="ew")
        self.sliders[key]=(value,scale)
        adjust()

    def _page(self,name):
        page=ttk.Frame(self.book,padding=(16,11,16,12))
        self.book.add(page,text=name)
        page.columnconfigure(1,weight=1)
        return page

    def _layout(self):
        root=self.root
        root.columnconfigure(0,weight=1)
        root.rowconfigure(2,weight=1)
        top=tk.Frame(root,bg=BG)
        top.grid(row=0,column=0,sticky="ew",padx=17,pady=(14,5))
        tk.Label(top,text="姿态跟踪",bg=BG,fg=TEXT,font=(FONT,-22,"bold")).pack(side="left")
        _header(top,self.source,MUTED).pack(side="left",padx=10)
        _header(top,self.state,MINT,14,True).pack(side="right")
        actions=tk.Frame(root,bg=BG)
        actions.grid(row=1,column=0,sticky="ew",padx=17,pady=(7,14))
        actions.columnconfigure(0,weight=1)
        self.start_btn=ttk.Button(actions,text="启动跟踪",style="Start.TButton",command=self.start)
        self.pause_btn=ttk.Button(actions,text="暂停",width=6,command=self.pause)
        self.stop_btn=ttk.Button(actions,text="停止 Esc",style="Stop.TButton",width=8,command=self.stop)
        self.start_btn.grid(row=0,column=0,sticky="ew")
        self.pause_btn.grid(row=0,column=1,padx=7)
        self.stop_btn.grid(row=0,column=2)
        self.book=ttk.Notebook(root)
        self.book.grid(row=2,column=0,sticky="nsew",padx=15)
        base=self._page("输入")
        tune=self._page("跟踪")
        output=self._page("指针")
        detail=self._page("诊断")
        self.cfg_page=base
        cfg=self.cfg
        field=self._field
        self.mode=field(base,0,"mode","输入来源",LOCAL,(LOCAL,VIDEO,REMOTE))
        self.screen_area=ttk.Frame(base)
        self.screen_area.grid(row=1,column=0,columnspan=2,sticky="ew")
        self.screen_area.columnconfigure(1,weight=1)
        roi=field(self.screen_area,0,"roi","屏幕区域"," ".join(map(str,cfg.roi)) if cfg.roi else "")
        self.pick_btn=ttk.Button(self.screen_area,text="框选区域",command=lambda: pick_region(root,roi.set))
        self.pick_btn.grid(row=1,column=0,sticky="ew",padx=(0,10))
        self.center_btn=ttk.Button(self.screen_area,text="恢复主屏中心 640 × 640",command=lambda:roi.set(""))
        self.center_btn.grid(row=1,column=1,sticky="ew")
        self.video_area=ttk.Frame(base)
        self.video_area.grid(row=1,column=0,columnspan=2,sticky="ew")
        self.video_area.columnconfigure(1,weight=1)
        self.browse_btn=ttk.Button(self.video_area,text="选择文件",command=self._browse)
        self.browse_btn.grid(row=0,column=0,sticky="w",padx=(0,10),pady=5)
        self.filename=ttk.Label(self.video_area,text="未选择视频",width=18)
        self.filename.grid(row=0,column=1,sticky="ew")
        ttk.Label(self.video_area,text="本机静音回放，按源帧率播放，采集上限生效。",style="Small.TLabel").grid(row=1,column=0,columnspan=2,sticky="w",pady=4)
        self.local_options=ttk.Frame(base)
        self.local_options.columnconfigure(1,weight=1)
        self.local_options.grid(row=2,column=0,columnspan=2,sticky="ew",pady=(7,0))
        field(self.local_options,0,"model","姿态模型",self.weights.name,tuple(dict.fromkeys((self.weights.name,*MODELS))))
        field(self.local_options,1,"device","推理设备",cfg_get(self.server,"model.device","auto"),("auto","mps","cuda","cpu"))
        field(self.local_options,2,"precision","计算精度",cfg_get(self.server,"model.precision","auto"),("auto","fp32","fp16"))
        self.remote_options=ttk.Frame(base)
        self.remote_options.grid(row=2,column=0,columnspan=2,sticky="ew",pady=(7,0))
        self.remote_options.columnconfigure(1,weight=1)
        field(self.remote_options,0,"host","远程地址",cfg.server)
        field(self.remote_options,1,"protocol","传输协议",cfg.protocol,("quic","tcp","udp"))
        field(self.remote_options,2,"port","视频端口",cfg.video_port)
        field(self.remote_options,3,"control","控制端口",cfg.control_port)
        self._scale(base,3,"fps","帧率上限  FPS",cfg.fps,1,240,1)
        self.preview_btn=ttk.Checkbutton(base,text="浮窗预览跟踪点",variable=self.show_preview,command=self.toggle_preview)
        self.preview_btn.grid(row=5,column=0,columnspan=2,sticky="w",pady=(11,2))
        self.hint=ttk.Label(base,style="Small.TLabel")
        self.hint.grid(row=6,column=0,columnspan=2,sticky="w")
        conf=cfg_get(self.server,"model.det_conf") or cfg_get(self.server,"tracker.track_low_thresh",.10)
        self._scale(tune,0,"conf","检测置信度",conf,.01,1,.01)
        t=self.defaults
        field(tune,2,"new","新建轨迹门槛",t.new_track_thresh)
        field(tune,3,"kpt","单点置信度",t.min_keypoint_conf)
        field(tune,4,"head","头部平均置信度",t.min_head_conf)
        field(tune,5,"count","最少头点数",t.min_visible_head_keypoints,(1,2,3,4,5))
        field(tune,6,"memory","遮挡补偿  ms",f"{t.visibility_memory_s*1000:g}")
        field(tune,7,"lead","预测提前量  ms",f"{t.latency_comp_ms:g}")
        ttk.Label(tune,text="降低建轨门槛可更早发现目标，也可能增加误检。",style="Small.TLabel").grid(row=8,column=0,columnspan=2,sticky="w",pady=4)
        self.reset_btn=ttk.Button(tune,text="恢复跟踪默认值",command=self._reset_tune)
        self.reset_btn.grid(row=9,column=0,columnspan=2,sticky="ew",pady=5)
        self.check=ttk.Checkbutton(output,text="仅本次允许在区域内移动鼠标",variable=self.authorize)
        self.check.grid(row=0,column=0,columnspan=2,sticky="w",pady=(4,9))
        field(output,1,"key","按住启用",cfg.hotkey,("right_mouse","middle_mouse","mouse4","mouse5","shift","ctrl","alt","space"))
        self._scale(output,2,"speed_x","水平速度",cfg.limits.speed_x,0,1,.01)
        self._scale(output,4,"speed_y","垂直速度",cfg.limits.speed_y,0,1,.01)
        ttk.Label(output,text="仅本机屏幕支持指针跟随。启动后先松开再按住启用键，松开即停。按 Esc 结束会话。",style="Small.TLabel",wraplength=320).grid(row=6,column=0,columnspan=2,sticky="w",pady=12)
        field(output,7,"age","时效上限  ms",cfg.max_control_age_ms)
        field(output,8,"platform","本机系统",cfg.platform,("auto","windows","macos"))
        field(output,9,"method","采集后端","mss" if sys.platform=="darwin" else cfg.capture_method,("mss","dxgi","native_dxgi") if sys.platform=="win32" else ("mss",))
        ttk.Label(detail,textvariable=self.details,justify="left",height=5).grid(row=0,column=0,columnspan=2,sticky="ew")
        self.still_btn=ttk.Button(detail,text="测静止抖动  3 秒",command=self._measure)
        self.still_btn.grid(row=1,column=0,columnspan=2,sticky="ew",pady=6)
        ttk.Label(detail,textvariable=self.still,style="Small.TLabel").grid(row=2,column=0,columnspan=2,sticky="w")
        ttk.Label(detail,text="会话日志",foreground=MUTED).grid(row=3,column=0,columnspan=2,sticky="w",pady=(12,5))
        self.log=ScrolledText(detail,width=32,height=6,font=(FONT,-12),bg=BG,fg=TEXT,wrap="word",padx=9,pady=7,relief="flat",state="disabled")
        self.log.grid(row=4,column=0,columnspan=2,sticky="nsew")
        detail.rowconfigure(4,weight=1)
        _header(root,self.summary,MUTED,13).grid(row=3,column=0,sticky="ew",padx=18,pady=(11,13))
