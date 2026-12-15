"""Native APIs are loaded only on the matching host, and input only by opt-in."""

import ctypes as c
import sys
from functools import cache


def select_platform(requested="auto"):
    host = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
    if host is None or requested not in ("auto", host):
        raise ValueError(f"平台选择 {requested} 与运行环境 {sys.platform} 不匹配")
    return host


class _Point(c.Structure):
    _fields_ = [("x", c.c_double), ("y", c.c_double)]


class _Rect(c.Structure):
    _fields_ = [("origin", _Point), ("size", _Point)]


@cache
def _graphics():
    cg = c.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    for name, ret, args in (
        ("CGPreflightScreenCaptureAccess", c.c_bool, []),
        ("CGRequestScreenCaptureAccess", c.c_bool, []),
        ("CGMainDisplayID", c.c_uint32, []),
        ("CGDisplayBounds", _Rect, [c.c_uint32]),
        ("CGEventSourceButtonState", c.c_bool, [c.c_int, c.c_uint32]),
        ("CGEventSourceKeyState", c.c_bool, [c.c_int, c.c_uint16]),
        ("CGEventCreate", c.c_void_p, [c.c_void_p]),
        ("CGEventGetLocation", _Point, [c.c_void_p]),
        ("CGWarpMouseCursorPosition", c.c_int, [_Point]),
    ):
        fn = getattr(cg, name)
        fn.restype, fn.argtypes = ret, args
    return cg


def check_screen_permission(request=False):
    cg = _graphics()
    if not cg.CGPreflightScreenCaptureAccess() and not (request and cg.CGRequestScreenCaptureAccess()):
        raise PermissionError(
            "请在系统设置 → 隐私与安全性 → 屏幕与系统音频录制中允许启动程序，随后重启它。"
        )


def primary_size():
    cg = _graphics()
    bounds = cg.CGDisplayBounds(cg.CGMainDisplayID())
    return round(bounds.size.x), round(bounds.size.y)


class MacPointer:
    def __init__(self, vk):
        if vk not in (1, 2, 4, 5, 6, 0x10, 0x11, 0x12, 0x20):
            raise ValueError("macOS 支持鼠标按键、Shift、Ctrl、Alt 和空格")
        self.key = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4, 16: 56, 17: 59, 18: 58, 32: 49}[vk]
        self.cg = _graphics()
        self.key_state = self.cg.CGEventSourceButtonState if vk <= 6 else self.cg.CGEventSourceKeyState
        ax = c.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        ax.AXIsProcessTrusted.restype = c.c_bool
        if not ax.AXIsProcessTrusted():
            raise PermissionError("鼠标输出需要在系统设置 → 隐私与安全性 → 辅助功能中授权")
        cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self.release = cf.CFRelease
        self.release.argtypes = [c.c_void_p]
        self.release.restype = None

    def held(self):
        return self.key_state(1, self.key)

    def escape(self):
        return self.cg.CGEventSourceKeyState(1, 53)

    def position(self):
        event = self.cg.CGEventCreate(None)
        if not event:
            raise OSError("CGEventCreate failed")
        try:
            p = self.cg.CGEventGetLocation(event)
            return round(p.x), round(p.y)
        finally:
            self.release(event)

    def move(self, x, y):
        if self.cg.CGWarpMouseCursorPosition(_Point(x, y)):
            raise OSError("CGWarpMouseCursorPosition failed")


class WindowsPointer:
    def __init__(self, vk):
        from ctypes.wintypes import POINT

        self.vk = vk
        self.point = POINT()
        self.api = c.windll.user32

    def held(self):
        return bool(self.api.GetAsyncKeyState(self.vk) & 0x8000)

    def escape(self):
        return bool(self.api.GetAsyncKeyState(0x1B) & 0x8000)

    def position(self):
        if not self.api.GetCursorPos(c.byref(self.point)):
            raise c.WinError()
        return self.point.x, self.point.y

    def move(self, x, y):
        if not self.api.SetCursorPos(x, y):
            raise c.WinError()


_VK_NAMES: dict[str, int] = {
    # Mouse
    "left_mouse": 0x01,
    "lmb": 0x01,
    "mouse1": 0x01,
    "right_mouse": 0x02,
    "rmb": 0x02,
    "mouse2": 0x02,
    "middle_mouse": 0x04,
    "mmb": 0x04,
    "mouse3": 0x04,
    "mouse4": 0x05,
    "xbutton1": 0x05,
    "mouse5": 0x06,
    "xbutton2": 0x06,
    # Modifiers
    "shift": 0x10,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0x12,
    "menu": 0x12,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "capslock": 0x14,
    "caps": 0x14,
    # Misc
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
}
# F1..F24
for _i in range(1, 25):
    _VK_NAMES[f"f{_i}"] = 0x6F + _i  # F1 = 0x70
# A..Z (case-insensitive)
for _c in range(ord("A"), ord("Z") + 1):
    _VK_NAMES[chr(_c).lower()] = _c
# 0..9
for _c in range(ord("0"), ord("9") + 1):
    _VK_NAMES[chr(_c)] = _c


def parse_hotkey(spec: str | int | None) -> int | None:
    """Return a virtual key code. None means real output cannot be armed."""
    if spec is None:
        return None
    if isinstance(spec, int):
        return spec
    s = str(spec).strip().lower()
    if s in ("", "none", "off", "disabled"):
        return None
    if s.startswith("0x"):
        return int(s, 16)
    if s in _VK_NAMES:
        return _VK_NAMES[s]
    raise ValueError(
        f"unknown hotkey {spec!r}; use a name like 'right_mouse' / 'shift' / 'f6', "
        "or a raw VK code as '0x..' hex"
    )


def make_pointer(platform, hotkey):
    vk = parse_hotkey(hotkey)
    if not vk or vk == 0x1B or not 1 <= vk <= 254:
        raise ValueError("真实鼠标输出需要按住启用键，Esc 专用于急停")
    return (WindowsPointer if platform == "windows" else MacPointer)(vk)
