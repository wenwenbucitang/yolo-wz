import json
import struct
import threading
import unittest
from unittest.mock import Mock

from server import protocol as wire
from server.quic_protocol import VideoFrameReassembler, chunk_video_payload, parse_chunk_header


class ProtocolTests(unittest.TestCase):
    def test_control_roundtrip(self):
        packet = wire.ControlPacket(
            7,
            1,
            2,
            3,
            4,
            5,
            6,
            True,
            11,
            1.5,
            -2.25,
            0.9,
            "track",
            12.5,
            track_id=11,
            head_x=123,
            head_y=456,
            head_confidence=0.8,
            keypoint_valid=True,
            prediction_valid=True,
            predicted_x=125.5,
            predicted_y=-1,
            predicted_vx=600,
            predicted_vy=-300,
        )
        self.assertEqual(wire.decode_control(wire.encode_control(packet)), packet)

    def test_v1_defaults(self):
        data = json.dumps(
            dict(
                type="control",
                v=1,
                frame_id=1,
                timestamp_server_send_ns=0,
                valid=True,
                target_id=1,
                dx=0,
                dy=0,
                confidence=0,
                mode="track",
                latency_estimate_ms=0,
            )
        ).encode()
        decoded = wire.decode_control(struct.pack("!I", len(data)) + data)
        self.assertEqual(
            decoded, wire.ControlPacket(1, 0, 0, 0, 0, 0, 0, True, 1, 0, 0, 0, "track", 0, track_id=1)
        )

    def test_tcp_partial_reads(self):
        sock = Mock()
        wire.send_tcp(sock, b"payload")
        frame = iter(sock.sendall.call_args.args[0])

        def fragmented(view):
            view[0] = next(frame)
            return 1

        sock.recv_into.side_effect = fragmented
        self.assertEqual(wire.receive_tcp(sock, threading.Event()), b"payload")

    def test_tcp_limits_and_shutdown(self):
        sock, stop = Mock(), threading.Event()
        for size in (0, wire.MAX_TCP_FRAME_BYTES + 1):

            def header(view):
                view[:] = struct.pack("!I", size)
                return 4

            sock.recv_into.side_effect = header
            with self.assertRaises(OSError):
                wire.receive_tcp(sock, stop)
        sock.recv_into.side_effect = lambda _: 0
        with self.assertRaises(OSError):
            wire.receive_tcp(sock, stop)
        stop.set()
        self.assertIsNone(wire.receive_tcp(sock, stop))


class QuicTests(unittest.TestCase):
    body = bytes((i * 7) & 255 for i in range(5000))

    def test_roundtrip(self):
        for body in (self.body, b""):
            chunks = chunk_video_payload(42, body, 1200)
            self.assertEqual(len(chunks), 5 if body else 1)
            for ordered in (chunks, reversed(chunks)):
                receiver = VideoFrameReassembler()
                complete = [
                    result for chunk in ordered if (result := receiver.absorb(chunk)) is not None
                ]
                self.assertEqual(complete, [(42, body)])

    def test_stale_and_capacity(self):
        receiver = VideoFrameReassembler(max_pending=2)
        receiver.absorb(chunk_video_payload(100, b"new", 1200)[0])
        self.assertIsNone(receiver.absorb(chunk_video_payload(50, b"old", 1200)[0]))
        self.assertNotIn(50, receiver._pending)
        for fid in (200, 201, 202):
            self.assertIsNone(receiver.absorb(chunk_video_payload(fid, self.body, 1200)[0]))
        self.assertEqual(set(receiver._pending), {201, 202})

    def test_malformed(self):
        with self.assertRaises(ValueError):
            chunk_video_payload(-1, b"x", 1200)
        for data in (b"\x10", b"\x99" + bytes(8)):
            with self.assertRaises(ValueError):
                parse_chunk_header(data)
