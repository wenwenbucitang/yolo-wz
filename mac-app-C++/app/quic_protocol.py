"""QUIC wire format for the yolo vision-control transport.

Goal: low-latency, non-HOL-blocking exchange of (large) video frames and
(small) control packets over a single QUIC connection. We use unreliable
DATAGRAMs only — streams are explicitly NOT used because their head-of-line
retransmissions cost latency we cannot afford at 60 fps.

Frame topology
==============

A JPEG video frame (typ. 30–100 KB per landing_plan.md §1.1) is too big for a
single QUIC DATAGRAM (max ~1200 B over the open internet). We fragment the
already-encoded `protocol.encode_video()` bytes into chunks and reassemble
server-side. Chunks share a common header so the reassembler can detect a
complete frame without state shared with the QUIC layer.

Control packets are small (~700 B JSON header, no payload), so they fit in
a single DATAGRAM with no chunking.

Tags
====

The first byte of every DATAGRAM is a tag (so a single recv path can route
between handshake / video / control / bye). Adding a new tag bumps the
protocol version inside HELLO/HELLO_OK.

Byte layouts (network byte order)
=================================

HELLO        (client → server, one DATAGRAM)
  u8   TAG = 0x01
  u32  json_len
  utf8 json{"type":"hello","v":3,"client_id":str,"capabilities":{...}}

HELLO_OK     (server → client, one DATAGRAM)
  u8   TAG = 0x02
  u32  json_len
  utf8 json{"type":"hello_ok","v":3,"session_id":str,"mtu":int,"alpn":str}

VIDEO_CHUNK  (client → server, N DATAGRAMs per frame)
  u8   TAG = 0x10
  u32  frame_id
  u16  chunk_idx       (0-based)
  u16  chunk_count     (total chunks for this frame, > 0)
  rest payload_slice   (slice of `protocol.encode_video(packet, max=None)` output)

CONTROL      (server → client, one DATAGRAM)
  u8   TAG = 0x20
  rest encoded_control (= `protocol.encode_control(...)` output)

BYE          (either side, one DATAGRAM, best-effort)
  u8   TAG = 0xFF

The reason VIDEO_CHUNK header is 9 bytes (not larger): with default MTU 1200
that leaves 1191 B/chunk → 86 chunks for a 100 KB frame, which fits well
under aioquic's per-connection datagram budget without raising the QUIC
flow-control surface. Reducing the header further (e.g. dropping reserved
fields) would not change chunk count.

Why this is non-HOL-blocking
============================

QUIC DATAGRAMs are not retransmitted. If any single chunk drops, the
reassembler simply fails to complete that frame and discards the partial
state when a newer frame_id finishes. This matches the doc invariant
"视频帧可丢不可等" (drop video frames; never wait).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Optional

ALPN: str = "yolo-quic/1"
PROTOCOL_VERSION: int = 3

# Outgoing video chunk payload limit. Picked so that a chunk + 9-byte chunk
# header + QUIC packet overhead (header + AEAD ~30-40 B) still fits in the
# QUIC default initial MTU of 1280 bytes. Going above ~1200 here means
# aioquic's QuicConnection silently defers DATAGRAM frames that don't fit in
# the current QUIC packet, and they never get out the door.
DEFAULT_MAX_DATAGRAM_SIZE: int = 1100

# Value we advertise as `max_datagram_frame_size` to the peer. This is the
# *maximum-accepted* QUIC DATAGRAM frame body size, NOT what we send. We
# advertise generously so the peer can reply with a control packet of any
# realistic size; we still chunk our own outbound frames at
# DEFAULT_MAX_DATAGRAM_SIZE.
ADVERTISED_MAX_DATAGRAM_FRAME_SIZE: int = 65535

TAG_HELLO = 0x01
TAG_HELLO_OK = 0x02
TAG_VIDEO_CHUNK = 0x10
TAG_CONTROL = 0x20
TAG_BYE = 0xFF

# (u8 tag) + (u32 frame_id) + (u16 chunk_idx) + (u16 chunk_count)
VIDEO_CHUNK_HEADER = struct.Struct("!BIHH")
assert VIDEO_CHUNK_HEADER.size == 9


def chunk_video_payload(frame_id: int, encoded_video: bytes, max_datagram_size: int) -> list[bytes]:
    """Slice encoded_video bytes into self-describing DATAGRAM-ready chunks.

    `encoded_video` is the output of `protocol.encode_video(packet, max_packet_bytes=None)`
    — a length-prefixed JSON header + the JPEG bytes — so the receiver only
    needs to reassemble in chunk_idx order and call `decode_video` on the
    concatenation. No JSON re-parsing per-chunk.
    """
    if frame_id < 0 or frame_id > 0xFFFFFFFF:
        raise ValueError(f"frame_id out of u32 range: {frame_id}")
    if max_datagram_size <= VIDEO_CHUNK_HEADER.size:
        raise ValueError(
            f"max_datagram_size={max_datagram_size} leaves no room for chunk payload "
            f"(need > {VIDEO_CHUNK_HEADER.size})"
        )
    body = VIDEO_CHUNK_HEADER.size
    chunk_size = max_datagram_size - body
    chunks: list[bytes] = []
    if not encoded_video:
        # 0-byte payload still needs a single chunk so the receiver sees the frame.
        chunks.append(VIDEO_CHUNK_HEADER.pack(TAG_VIDEO_CHUNK, frame_id, 0, 1))
        return chunks
    n_chunks = (len(encoded_video) + chunk_size - 1) // chunk_size
    if n_chunks > 0xFFFF:
        raise ValueError(
            f"frame too large to fragment under MTU={max_datagram_size}: "
            f"{len(encoded_video)} bytes → {n_chunks} chunks > u16 limit"
        )
    for idx in range(n_chunks):
        start = idx * chunk_size
        end = min(start + chunk_size, len(encoded_video))
        header = VIDEO_CHUNK_HEADER.pack(TAG_VIDEO_CHUNK, frame_id, idx, n_chunks)
        chunks.append(header + encoded_video[start:end])
    return chunks


def parse_chunk_header(datagram: bytes) -> tuple[int, int, int, int, bytes]:
    """Return (tag, frame_id, chunk_idx, chunk_count, payload_slice).

    Raises ValueError on a too-short datagram or a mismatched tag.
    """
    if len(datagram) < VIDEO_CHUNK_HEADER.size:
        raise ValueError(f"video chunk too short: {len(datagram)} bytes")
    tag, frame_id, idx, count = VIDEO_CHUNK_HEADER.unpack_from(datagram, 0)
    if tag != TAG_VIDEO_CHUNK:
        raise ValueError(f"expected video-chunk tag 0x{TAG_VIDEO_CHUNK:02X}, got 0x{tag:02X}")
    if count == 0:
        raise ValueError("chunk_count must be > 0")
    if idx >= count:
        raise ValueError(f"chunk_idx {idx} >= chunk_count {count}")
    return tag, frame_id, idx, count, datagram[VIDEO_CHUNK_HEADER.size:]


@dataclass(slots=True)
class _PendingFrame:
    chunk_count: int
    received: int = 0
    chunks: list[Optional[bytes]] = field(default_factory=list)

    def absorb(self, idx: int, payload: bytes) -> None:
        if self.chunks[idx] is None:
            self.chunks[idx] = payload
            self.received += 1

    @property
    def complete(self) -> bool:
        return self.received == self.chunk_count

    def assemble(self) -> bytes:
        return b"".join(c or b"" for c in self.chunks)


class VideoFrameReassembler:
    """In-order, drop-on-stale frame reassembler.

    Holds at most `max_pending` in-flight frames per client. Whenever a newer
    `frame_id` completes, any older still-incomplete frames are dropped — they
    are by definition late. This implements the "drop stale frames" contract
    without holding a long tail of zombie state.
    """

    __slots__ = ("_pending", "_max_pending", "_highest_emitted")

    def __init__(self, max_pending: int = 4) -> None:
        self._pending: dict[int, _PendingFrame] = {}
        self._max_pending = max(1, int(max_pending))
        self._highest_emitted: int = -1

    def absorb(self, datagram: bytes) -> Optional[tuple[int, bytes]]:
        """Feed one VIDEO_CHUNK datagram. Returns (frame_id, encoded_video) when
        the frame is now complete, else None. May internally drop older frames.
        """
        _tag, frame_id, idx, count, payload = parse_chunk_header(datagram)
        if frame_id <= self._highest_emitted:
            # Late chunk for an already-superseded frame — drop.
            return None
        pending = self._pending.get(frame_id)
        if pending is None:
            pending = _PendingFrame(chunk_count=count, chunks=[None] * count)
            self._pending[frame_id] = pending
        elif pending.chunk_count != count:
            # Inconsistent chunk_count — protocol violation; reset that frame.
            pending = _PendingFrame(chunk_count=count, chunks=[None] * count)
            self._pending[frame_id] = pending
        pending.absorb(idx, payload)
        if not pending.complete:
            self._evict_excess()
            return None
        encoded = pending.assemble()
        self._highest_emitted = frame_id
        self._pending.pop(frame_id, None)
        # Once we emit frame N, anything older is dead weight.
        for older in [fid for fid in self._pending if fid < frame_id]:
            self._pending.pop(older, None)
        return frame_id, encoded

    def _evict_excess(self) -> None:
        if len(self._pending) <= self._max_pending:
            return
        # Drop the oldest pending (smallest frame_id).
        oldest = min(self._pending)
        self._pending.pop(oldest, None)
