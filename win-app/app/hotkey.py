"""Hold-to-aim hotkey gating for the Windows client.

The OS-level "is this virtual-key currently down?" check uses
`GetAsyncKeyState(vk)`: the high-order bit (0x8000) reflects current state,
which is what we want for a hold-to-aim trigger. Reading it does not consume
the keystroke, so the game / target app sees the same input it would normally.
"""
from __future__ import annotations

import ctypes
from typing import Optional, Union


# Friendly name → Windows virtual-key code.
# Sources: Win32 docs, common aimbot conventions. Mouse buttons honor the
# system "primary/secondary" swap (VK_LBUTTON = primary, VK_RBUTTON = secondary).
_VK_NAMES: dict[str, int] = {
    # Mouse
    "left_mouse": 0x01, "lmb": 0x01, "mouse1": 0x01,
    "right_mouse": 0x02, "rmb": 0x02, "mouse2": 0x02,
    "middle_mouse": 0x04, "mmb": 0x04, "mouse3": 0x04,
    "mouse4": 0x05, "xbutton1": 0x05,
    "mouse5": 0x06, "xbutton2": 0x06,
    # Modifiers
    "shift": 0x10, "lshift": 0xA0, "rshift": 0xA1,
    "ctrl": 0x11, "control": 0x11, "lctrl": 0xA2, "rctrl": 0xA3,
    "alt": 0x12, "menu": 0x12, "lalt": 0xA4, "ralt": 0xA5,
    "capslock": 0x14, "caps": 0x14,
    # Misc
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D, "return": 0x0D,
    "esc": 0x1B, "escape": 0x1B,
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


def parse_hotkey(spec: Union[str, int, None]) -> Optional[int]:
    """Resolve a hotkey spec to a Windows VK code. Returns None to mean
    "no hotkey — always on" (back-compat with the original always-engaged
    behavior).

    Accepts:
      - None / "none" / "off" / "disabled" / ""           → None (always on)
      - int (already a VK code)                           → as-is
      - "0x02"                                            → raw VK code (hex only)
      - "right_mouse", "rmb", "shift", "f6", "x", "1"     → named lookup

    Note: bare decimal strings (e.g. "1") map to the **keyboard digit** of
    that name (VK_1 = 0x31), not raw VK code 1. Use "0x01" if you really
    want the raw code.
    """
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


def is_pressed(vk: int) -> bool:
    """True iff the OS reports the given virtual-key as currently down."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
