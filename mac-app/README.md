# mac-app

Mac client for the low-latency vision control MVP.

Responsibilities:
- Capture screen frames with Pillow ImageGrab as the first runnable MVP path.
- Encode frames as low-latency JPEG packets.
- Send video packets to `yolo-server` over UDP.
- Receive control packets and print them by default.
- Optionally execute mouse movement through Quartz with `--execute`.
- Optionally execute through the STM32H743IIT6 board over CH340 serial.

Run:

```bash
python3 -m pip install -r requirements.txt
python3 -m app.main --server 127.0.0.1 --fps 30
```

Execution is dry-run by default. Add `--execute` for the legacy Quartz path,
or select `--executor hid_serial` for the development-board path, only after
confirming the server output is safe.

Board HID execution:

```bash
python3 -m pip install -r requirements.txt
python3 -m app.main --config ../configs/client_mac.yaml --executor hid_serial \
  --serial-port /dev/cu.usbserial-210 --serial-baud 38400
```

This uses the two-USB-line board path: the CH340 cable receives ASCII `M/S/P`
commands from this Mac, and the board's native USB cable enumerates as a HID
mouse on the target host. The mac client still reads the current cursor
position for closed-loop step sizing, but the `hid_serial` executor does not
post Quartz mouse-move events.
