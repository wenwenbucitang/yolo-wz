"""Observation-only playback of one local video, paced by the capture thread."""

from __future__ import annotations

import math
from pathlib import Path

from server.protocol import VideoPacket, now_ns

from .capture import Roi
from .session import Session

VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm")


def local_video_path(value: str) -> Path:
    path = Path(value)
    if (
        not value
        or str(value).replace("\\", "/").startswith("//")
        or ":" in str(value)[len(path.drive) :]
        or path.suffix.lower() not in VIDEO_SUFFIXES
    ):
        raise ValueError("请选择本机 MP4、MOV、M4V、AVI、MKV 或 WebM 视频文件")
    resolved = path.resolve()
    if str(resolved).replace("\\", "/").startswith("//") or not resolved.is_file():
        raise ValueError("找不到本机视频，请重新选择文件")
    return resolved


def _supported_container(header: bytes):
    # Checking the suffix alone lets a renamed playlist reach the demuxer.
    return (
        header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide")
        or header.startswith(b"\x1a\x45\xdf\xa3")
        or (header.startswith(b"RIFF") and header[8:12] == b"AVI ")
    )


def _preview_size(width: int, height: int) -> Roi:
    if width < 1 or height < 1:
        raise ValueError("无法读取视频尺寸")
    scale = min(1.0, 640 / max(width, height))
    return Roi(0, 0, max(1, round(width * scale)), max(1, round(height * scale)))


class VideoReplay:
    def __init__(self, path: str, session: Session, log=print):
        self.path = path
        self.session = session
        self.log = log
        self.frame_id = 0
        self.eof = False
        self._phase = 0.0
        self._file = self._video = None

    def prepare(self):
        import cv2

        path = local_video_path(self.path)
        self._file = path.open("rb")
        if not _supported_container(self._file.read(12)):
            raise ValueError("文件格式不支持，不能使用播放列表或外部链接")
        self._file.seek(0)
        # Prefer a binary stream so no user-supplied URL can be interpreted by OpenCV.
        try:
            self._video = cv2.VideoCapture(self._file, cv2.CAP_FFMPEG, [])
        except (TypeError, cv2.error):
            # Older OpenCV wheels accept only filenames. Supply the validated absolute path.
            self._video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not self._video.isOpened():
            raise ValueError("无法解码视频，请检查文件或尝试 H.264 编码的 MP4")
        fps = self._video.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 1000:
            self.log("[replay] 视频帧率无效，采用 30 FPS 回放")
            fps = 30.0
        count = self._video.get(cv2.CAP_PROP_FRAME_COUNT)
        self.session.replay_total = int(count) if math.isfinite(count) and count > 0 else 0
        self.session.replay_fps = fps
        self.roi = _preview_size(
            int(self._video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.log(f"[replay] 原视频 {fps:.2f} FPS，输入 {self.roi.w} × {self.roi.h}，静音回放")

    def capture(self) -> VideoPacket | None:
        import cv2

        started = now_ns()
        if not self._video.grab():
            if not self.frame_id:
                raise ValueError("视频中没有可读取的画面")
            self.eof = True
            return None
        session = self.session
        session.replay_frame += 1
        # Always include frame one. Carry the fractional remainder to support
        # non-integral source rates and changes to the FPS limit during playback.
        if session.replay_frame > 1:
            self._phase += min(1.0, session.settings.fps / session.replay_fps)
            if self._phase < 1.0 - 1e-9:
                session.diagnostics.drop("replay_skipped")
                return None
            self._phase = max(0.0, self._phase - 1.0)
        ok, image = self._video.retrieve()
        if not ok or image is None:
            raise ValueError(f"第 {session.replay_frame} 帧解码失败")
        decoded = now_ns()
        h, w = image.shape[:2]
        self.roi = _preview_size(w, h)
        r = self.roi
        if (w, h) != (r.w, r.h):
            image = cv2.resize(image, (r.w, r.h), interpolation=cv2.INTER_AREA)
        payload = image.tobytes()
        end = now_ns()
        self.frame_id += 1
        self.last_grab_ms = (decoded - started) / 1e6
        self.last_encode_ms = (end - decoded) / 1e6
        return VideoPacket(self.frame_id, started, end, 0, r.w, r.h, 0, 0, r.w, r.h, "bgr", payload)

    def wait_for_last_result(self, max_age_ms):
        """Bound the drain wait even if inference discards the final input."""
        s = self.session
        with s.condition:
            s.condition.wait_for(
                lambda: (
                    s.stop.is_set() or s.paused or (s.latest and s.latest[0].frame_id >= self.frame_id)
                ),
                timeout=max_age_ms / 1000 + 0.05,
            )
        if not s.stop.is_set():
            self.log(f"[replay] 回放结束，读取 {s.replay_frame} 帧，提交 {self.frame_id} 帧")

    def close(self):
        if self._video is not None:
            self._video.release()
            self._video = None
        if self._file is not None:
            self._file.close()
            self._file = None
