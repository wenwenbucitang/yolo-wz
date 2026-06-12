from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from typing import Any

PROTOCOL_VERSION = 2
MAX_UDP_PACKET_BYTES = 65_000


def now_ns() -> int:
    return time.time_ns()


@dataclass(slots=True)
class VideoPacket:
    frame_id: int
    timestamp_capture_ns: int
    timestamp_encode_ns: int
    timestamp_client_send_ns: int
    width: int
    height: int
    roi_x: int
    roi_y: int
    roi_w: int
    roi_h: int
    codec: str
    payload: bytes


@dataclass(slots=True)
class ControlPacket:
    frame_id: int
    timestamp_capture_ns: int
    timestamp_server_recv_ns: int
    timestamp_infer_end_ns: int
    timestamp_track_end_ns: int
    timestamp_control_end_ns: int
    timestamp_server_send_ns: int
    valid: bool
    target_id: int
    dx: float
    dy: float
    confidence: float
    mode: str
    latency_estimate_ms: float
    # Pose targeting payload (Stage-2: head keypoint center). Defaults
    # keep this dataclass back-compatible with any caller that constructs
    # a ControlPacket without pose fields (tests, future bbox-only modes).
    target_type: str = "head"
    track_id: int = -1
    head_x: float = 0.0
    head_y: float = 0.0
    head_confidence: float = 0.0
    keypoint_valid: bool = False
    prediction_valid: bool = False
    predicted_x: float = 0.0
    predicted_y: float = 0.0
    predicted_vx: float = 0.0
    predicted_vy: float = 0.0
    # Total predict-ahead horizon the server already applied to predicted_x/y,
    # in ms (latency compensation + extrapolated coast since last measurement).
    # The client uses it to extrapolate the residual, UNMODELED delay —
    # (now - capture_ts) - pred_horizon_ms — along predicted_vx/vy, so the aim
    # point corresponds to "now" instead of "capture + fixed 30 ms" no matter
    # how long inference/transport/queueing actually took this frame. 0 (old
    # servers) disables client-side extrapolation: fully backward compatible.
    pred_horizon_ms: float = 0.0
    # Assist-zone output authority in [0,1] (server-side smoothed). The live
    # client follows predicted_x/y directly and never consumed PID dx/dy, so
    # gating only the PID output left the assist zone with no effect on the
    # real cursor; publishing the weight lets the executor scale its step.
    # 1.0 (old servers / assist disabled) = legacy full-authority behaviour.
    aim_weight: float = 1.0


def _pack(header: dict[str, Any], payload: bytes = b"") -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("!I", len(header_bytes)) + header_bytes + payload


def _unpack(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 4:
        raise ValueError("packet too small")
    header_len = struct.unpack("!I", data[:4])[0]
    header_end = 4 + header_len
    if header_end > len(data):
        raise ValueError("truncated packet header")
    header = json.loads(data[4:header_end].decode("utf-8"))
    return header, data[header_end:]


def encode_video(packet: VideoPacket, max_packet_bytes: int | None = MAX_UDP_PACKET_BYTES) -> bytes:
    header = {
        "type": "video",
        "v": PROTOCOL_VERSION,
        "frame_id": packet.frame_id,
        "timestamp_capture_ns": packet.timestamp_capture_ns,
        "timestamp_encode_ns": packet.timestamp_encode_ns,
        "timestamp_client_send_ns": packet.timestamp_client_send_ns,
        "width": packet.width,
        "height": packet.height,
        "roi_x": packet.roi_x,
        "roi_y": packet.roi_y,
        "roi_w": packet.roi_w,
        "roi_h": packet.roi_h,
        "codec": packet.codec,
    }
    data = _pack(header, packet.payload)
    if max_packet_bytes is not None and len(data) > max_packet_bytes:
        raise ValueError(f"UDP packet too large: {len(data)} bytes")
    return data


def decode_video(data: bytes) -> VideoPacket:
    header, payload = _unpack(data)
    if header.get("type") != "video":
        raise ValueError(f"unexpected packet type: {header.get('type')}")
    return VideoPacket(
        frame_id=int(header["frame_id"]),
        timestamp_capture_ns=int(header["timestamp_capture_ns"]),
        timestamp_encode_ns=int(header["timestamp_encode_ns"]),
        timestamp_client_send_ns=int(header.get("timestamp_client_send_ns", 0)),
        width=int(header["width"]),
        height=int(header["height"]),
        roi_x=int(header["roi_x"]),
        roi_y=int(header["roi_y"]),
        roi_w=int(header["roi_w"]),
        roi_h=int(header["roi_h"]),
        codec=str(header["codec"]),
        payload=payload,
    )


def encode_control(packet: ControlPacket) -> bytes:
    return _pack(
        {
            "type": "control",
            "v": PROTOCOL_VERSION,
            "frame_id": packet.frame_id,
            "timestamp_capture_ns": packet.timestamp_capture_ns,
            "timestamp_server_recv_ns": packet.timestamp_server_recv_ns,
            "timestamp_infer_end_ns": packet.timestamp_infer_end_ns,
            "timestamp_track_end_ns": packet.timestamp_track_end_ns,
            "timestamp_control_end_ns": packet.timestamp_control_end_ns,
            "timestamp_server_send_ns": packet.timestamp_server_send_ns,
            "valid": packet.valid,
            "target_id": packet.target_id,
            "dx": packet.dx,
            "dy": packet.dy,
            "confidence": packet.confidence,
            "mode": packet.mode,
            "latency_estimate_ms": packet.latency_estimate_ms,
            "target_type": packet.target_type,
            "track_id": packet.track_id,
            "head_x": packet.head_x,
            "head_y": packet.head_y,
            "head_confidence": packet.head_confidence,
            "keypoint_valid": packet.keypoint_valid,
            "prediction_valid": packet.prediction_valid,
            "predicted_x": packet.predicted_x,
            "predicted_y": packet.predicted_y,
            "predicted_vx": packet.predicted_vx,
            "predicted_vy": packet.predicted_vy,
            "pred_horizon_ms": packet.pred_horizon_ms,
            "aim_weight": packet.aim_weight,
        }
    )


def decode_control(data: bytes) -> ControlPacket:
    header, _ = _unpack(data)
    if header.get("type") != "control":
        raise ValueError(f"unexpected packet type: {header.get('type')}")
    return ControlPacket(
        frame_id=int(header["frame_id"]),
        timestamp_capture_ns=int(header.get("timestamp_capture_ns", 0)),
        timestamp_server_recv_ns=int(header.get("timestamp_server_recv_ns", 0)),
        timestamp_infer_end_ns=int(header.get("timestamp_infer_end_ns", 0)),
        timestamp_track_end_ns=int(header.get("timestamp_track_end_ns", 0)),
        timestamp_control_end_ns=int(header.get("timestamp_control_end_ns", 0)),
        timestamp_server_send_ns=int(header["timestamp_server_send_ns"]),
        valid=bool(header["valid"]),
        target_id=int(header["target_id"]),
        dx=float(header["dx"]),
        dy=float(header["dy"]),
        confidence=float(header["confidence"]),
        mode=str(header["mode"]),
        latency_estimate_ms=float(header["latency_estimate_ms"]),
        target_type=str(header.get("target_type", "head")),
        track_id=int(header.get("track_id", header.get("target_id", -1))),
        head_x=float(header.get("head_x", 0.0)),
        head_y=float(header.get("head_y", 0.0)),
        head_confidence=float(header.get("head_confidence", 0.0)),
        keypoint_valid=bool(header.get("keypoint_valid", False)),
        prediction_valid=bool(header.get("prediction_valid", False)),
        predicted_x=float(header.get("predicted_x", 0.0)),
        predicted_y=float(header.get("predicted_y", 0.0)),
        predicted_vx=float(header.get("predicted_vx", 0.0)),
        predicted_vy=float(header.get("predicted_vy", 0.0)),
        pred_horizon_ms=float(header.get("pred_horizon_ms", 0.0)),
        aim_weight=float(header.get("aim_weight", 1.0)),
    )
