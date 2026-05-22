"""Unit tests for the QUIC chunk framing / reassembly logic.

Pure Python — does not require aioquic or a network. Run with:

    python3 tools/quic_protocol_test.py

Covers:
  - round-trip of one frame through chunk_video_payload + VideoFrameReassembler
  - empty payload edge case
  - out-of-order chunk arrival
  - older-frame staleness eviction once a newer frame completes
  - rejection of malformed datagrams
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load(server_pkg_path: Path):
    sys.path.insert(0, str(server_pkg_path))
    try:
        return importlib.import_module("server.quic_protocol")
    finally:
        sys.path.remove(str(server_pkg_path))


def main() -> int:
    qp = _load(ROOT / "yolo-server")

    # Round-trip a moderately-large payload to exercise multi-chunk path.
    body = b"".join(bytes([(i * 7) & 0xFF]) for i in range(5000))
    chunks = qp.chunk_video_payload(frame_id=42, encoded_video=body, max_datagram_size=1200)
    _assert(len(chunks) >= 5, f"expected several chunks for 5KB payload, got {len(chunks)}")
    # Header is 9 bytes, MTU 1200 → 1191 B/chunk → ceil(5000/1191) = 5 chunks.
    _assert(len(chunks) == 5, f"expected exactly 5 chunks for 5KB payload, got {len(chunks)}")

    reassembler = qp.VideoFrameReassembler(max_pending=4)
    completed = None
    for ch in chunks:
        completed = reassembler.absorb(ch)
        if completed is not None:
            break
    _assert(completed is not None, "reassembler must produce a completed frame")
    fid, encoded = completed
    _assert(fid == 42, f"frame_id mismatch: {fid}")
    _assert(encoded == body, "reassembled body must equal original")

    # Empty payload still produces one synthetic chunk and a 0-byte assembled frame.
    empty_chunks = qp.chunk_video_payload(frame_id=1, encoded_video=b"", max_datagram_size=1200)
    _assert(len(empty_chunks) == 1, "empty payload should emit exactly one chunk")
    r2 = qp.VideoFrameReassembler()
    out = r2.absorb(empty_chunks[0])
    _assert(out is not None and out[0] == 1 and out[1] == b"", "empty-payload reassemble must return empty bytes")

    # Out-of-order delivery — reverse and feed last-to-first.
    r3 = qp.VideoFrameReassembler()
    out_ooo = None
    for ch in reversed(chunks):
        out_ooo = r3.absorb(ch)
        if out_ooo is not None:
            break
    _assert(out_ooo is not None, "out-of-order delivery must still complete")
    _assert(out_ooo[1] == body, "out-of-order assembly must equal original")

    # Staleness: complete frame 100, then feed a stale chunk for frame 50 — it
    # must be dropped, not held forever.
    r4 = qp.VideoFrameReassembler()
    new_chunks = qp.chunk_video_payload(frame_id=100, encoded_video=b"new", max_datagram_size=1200)
    for ch in new_chunks:
        if r4.absorb(ch) is not None:
            break
    stale_chunks = qp.chunk_video_payload(frame_id=50, encoded_video=b"old", max_datagram_size=1200)
    stale_out = r4.absorb(stale_chunks[0])
    _assert(stale_out is None, "stale frame chunks must be dropped after a newer frame completes")
    _assert(50 not in r4._pending, "stale frame state must not be retained")

    # Mid-flight eviction: queue more than max_pending partial frames; oldest
    # incomplete frame must be evicted, not hang forever.
    r5 = qp.VideoFrameReassembler(max_pending=2)
    partial_a = qp.chunk_video_payload(frame_id=200, encoded_video=body, max_datagram_size=1200)
    partial_b = qp.chunk_video_payload(frame_id=201, encoded_video=body, max_datagram_size=1200)
    partial_c = qp.chunk_video_payload(frame_id=202, encoded_video=body, max_datagram_size=1200)
    # Send only the first chunk of each — none complete.
    r5.absorb(partial_a[0])
    r5.absorb(partial_b[0])
    r5.absorb(partial_c[0])
    _assert(200 not in r5._pending, "oldest partial frame must be evicted under max_pending pressure")

    # Bad inputs.
    try:
        qp.chunk_video_payload(frame_id=-1, encoded_video=b"x", max_datagram_size=1200)
    except ValueError:
        pass
    else:
        raise AssertionError("negative frame_id must raise")
    try:
        qp.parse_chunk_header(b"\x10")  # too short
    except ValueError:
        pass
    else:
        raise AssertionError("too-short datagram must raise")
    try:
        qp.parse_chunk_header(b"\x99" + b"\x00" * 8)  # wrong tag
    except ValueError:
        pass
    else:
        raise AssertionError("wrong tag must raise")

    print("quic protocol unit ok")
    return 0


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
