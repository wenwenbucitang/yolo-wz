"""Optional local preview. No capture, file I/O or rendering on inference threads."""

from __future__ import annotations

import math
import tkinter as tk
from io import BytesIO

from .capture import Roi


def selection(a, b):
    return Roi(min(a[0], b[0]), min(a[1], b[1]), abs(b[0]-a[0]), abs(b[1]-a[1]))


def pick_region(root, callback):
    """Drag on a translucent overlay over the primary screen. No screenshot required."""
    shade = tk.Toplevel(root)
    shade.withdraw()
    shade.overrideredirect(True)
    shade.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
    shade.attributes("-topmost", True)
    shade.attributes("-alpha", .44)
    canvas = tk.Canvas(shade, bg="#081127", cursor="crosshair", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    caption = canvas.create_text(
        root.winfo_screenwidth()//2, 74, fill="white", font=("TkDefaultFont",-18,"bold"),
        text="拖动框选采集区域    ·    Esc 取消",
    )
    rect = canvas.create_rectangle(0,0,0,0,outline="#5effdd",width=4)
    origin = None

    def begin(event):
        nonlocal origin
        origin = (event.x_root, event.y_root)

    def drag(event):
        if origin is None:
            return
        canvas.coords(rect,origin[0]-canvas.winfo_rootx(),origin[1]-canvas.winfo_rooty(),event.x,event.y)
        w,h = abs(event.x_root - origin[0]), abs(event.y_root - origin[1])
        canvas.itemconfigure(caption,text=f"{w} × {h}    ·    松开确认    ·    Esc 取消")

    def finish(event=None):
        shade.grab_release()
        shade.destroy()
        root.deiconify()
        root.lift()
        if event is not None and origin:
            try:
                area = selection(origin,(event.x_root,event.y_root))
            except ValueError:
                return
            if min(area.w,area.h)>=16:
                callback(f"{area.x} {area.y} {area.w} {area.h}")

    canvas.bind("<ButtonPress-1>",begin)
    canvas.bind("<B1-Motion>",drag)
    canvas.bind("<ButtonRelease-1>",finish)
    shade.bind("<Escape>",lambda _:finish())
    shade.protocol("WM_DELETE_WINDOW",finish)
    root.withdraw()
    shade.deiconify()
    shade.lift()
    shade.wait_visibility()
    shade.grab_set()
    shade.focus_force()


def preview_image(frame, control, size):
    from PIL import Image, ImageDraw
    if frame.codec=="jpeg":
        image=Image.open(BytesIO(frame.payload)).convert("RGB")
    else:
        mode={"bgra":"BGRX","raw":"RGB","bgr":"BGR"}[frame.codec]
        image=Image.frombytes("RGB",(frame.width,frame.height),frame.payload,"raw",mode)
    image.thumbnail(size,Image.Resampling.BILINEAR)
    if not control.valid or control.mode != "track":
        return image
    draw=ImageDraw.Draw(image)
    if control.keypoint_valid:
        x,y=control.head_x, control.head_y
        color="#44ffcd"
    elif control.prediction_valid:
        x,y=control.predicted_x,control.predicted_y
        color="#ffc457"
    else:
        return image
    if math.isfinite(x) and math.isfinite(y) and 0<=x<frame.width and 0<=y<frame.height:
        x=round(x*image.width/frame.width)
        y=round(y*image.height/frame.height)
        draw.ellipse((x-7,y-7,x+7,y+7),outline="#10171e",width=4)
        draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
        draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
    return image
