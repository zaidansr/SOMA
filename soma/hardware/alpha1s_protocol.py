"""Pure wire-protocol codec for the UBTECH Alpha 1S humanoid robot.

Implements the reverse-engineered binary frame format used identically over
Bluetooth Classic RFCOMM (channel 6), BLE GATT UART, and USB CDC serial
(STM32F103 @ 115200 baud):

    FB BF LEN CMD PARAMS... CHK ED

    FB BF   2-byte fixed header
    LEN     1 byte = len(PARAMS) + 5  (Header + LEN + CMD + PARAMS + CHK)
    CMD     1-byte command opcode
    PARAMS  N >= 1 parameter bytes (0x00 placeholder when empty)
    CHK     1-byte checksum = (LEN + CMD + sum(PARAMS)) & 0xFF
    ED      1-byte fixed tail

References:
- UBTECH "Alpha1 Series Bluetooth Communication Protocol" (V20151215)
- Community open-source SDKs: alvaroferran/Alpha1S, andresjjn/alpha1s-sdk,
  and adampaigge/UBTECH-Alpha-1S-SDK.
"""

from __future__ import annotations

import struct
from enum import IntEnum
from typing import Optional, Sequence

HEADER = b"\xFB\xBF"
TAIL = b"\xED"
NUM_SERVOS = 16
ANGLE_MIN = 0
ANGLE_MAX = 180

# Empirically calibrated Alpha 1S factory neutral standing pose (IDs 1..16)
HOME_POSE: list[int] = [
    90, 10, 90,   # Right arm: IDs 1-3 (shoulder pitch, upper arm roll, elbow roll)
    90, 170, 90,  # Left arm:  IDs 4-6 (shoulder pitch, upper arm roll, elbow roll)
    90, 60, 76, 110, 90,   # Right leg: IDs 7-11
    90, 120, 104, 70, 90,  # Left leg:  IDs 12-16
]

# Known STM32 CDC USB identifiers for Alpha 1S / 1 Pro
STM32_VID = 0x0483
STM32_PIDS = (0x5740, 0x5750)


class Cmd(IntEnum):
    HANDSHAKE = 0x01
    ACTION_LIST_GET = 0x02
    ACTION_LIST_EXEC = 0x03
    PLAY_STOP = 0x05
    SOUND_SWITCH = 0x06
    PLAY_CONTROL = 0x07
    HEARTBEAT = 0x08
    READ_STATE = 0x0A
    VOLUME = 0x0B
    SERVO_POWER_OFF = 0x0C
    SERVO_LED = 0x0D
    READ_SW_VERSION = 0x11
    READ_BATTERY = 0x18
    READ_HW_VERSION = 0x20
    SINGLE_SERVO = 0x22
    MULTI_SERVO = 0x23
    READ_SINGLE_ANGLE = 0x24
    READ_MULTI_ANGLE = 0x25


CMD_NAMES: dict[int, str] = {c.value: c.name for c in Cmd}


def _checksum(length: int, cmd: int, params: bytes) -> int:
    return (length + cmd + sum(params)) & 0xFF


def build_frame(cmd: int, params: bytes = b"\x00") -> bytes:
    """Wrap command opcode + params into a valid FB BF ... ED wire frame."""
    if not params:
        params = b"\x00"
    length = len(params) + 5
    chk = _checksum(length, cmd, params)
    return HEADER + bytes([length, cmd]) + params + bytes([chk]) + TAIL


def parse_frame(data: bytes) -> Optional[tuple[int, bytes]]:
    """Verify header, tail, length, and checksum; return (cmd, params) or None."""
    if len(data) < 7:
        return None
    if data[:2] != HEADER or data[-1:] != TAIL:
        return None
    length = data[2]
    cmd = data[3]
    params = data[4:-2]
    chk = data[-2]
    if length != len(params) + 5:
        return None
    if _checksum(length, cmd, params) != chk:
        return None
    return cmd, params


def find_frames(buf: bytes) -> list[tuple[int, bytes]]:
    """Extract all valid frames from a possibly noisy byte stream."""
    frames: list[tuple[int, bytes]] = []
    pos = 0
    while True:
        start = buf.find(HEADER, pos)
        if start < 0 or start + 3 >= len(buf):
            break
        length = buf[start + 2]
        frame_end = start + length  # index of ED tail byte
        if frame_end >= len(buf):
            break
        candidate = buf[start : frame_end + 1]
        parsed = parse_frame(candidate)
        if parsed is not None:
            frames.append(parsed)
            pos = frame_end + 1
        else:
            pos = start + 2
    return frames


def format_hex(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


def ms_to_travel_units(duration_ms: int) -> int:
    """Convert milliseconds to Alpha 1S travel-time units (~20ms per unit)."""
    return max(5, min(250, round(duration_ms / 20.0)))


# --- Command builders ---

def cmd_handshake() -> bytes:
    return build_frame(Cmd.HANDSHAKE)


def cmd_heartbeat() -> bytes:
    return build_frame(Cmd.HEARTBEAT)


def cmd_action_list() -> bytes:
    return build_frame(Cmd.ACTION_LIST_GET)


def cmd_exec_action(name: str) -> bytes:
    return build_frame(Cmd.ACTION_LIST_EXEC, name.encode("utf-8"))


def cmd_play_stop() -> bytes:
    return build_frame(Cmd.PLAY_STOP)


def cmd_mute(muted: bool) -> bytes:
    return build_frame(Cmd.SOUND_SWITCH, bytes([0x00 if muted else 0x01]))


def cmd_volume(level: int) -> bytes:
    return build_frame(Cmd.VOLUME, bytes([max(0, min(255, int(level)))]))


def cmd_servo_power_off() -> bytes:
    return build_frame(Cmd.SERVO_POWER_OFF)


def cmd_servo_led(on: bool) -> bytes:
    return build_frame(Cmd.SERVO_LED, bytes([0x01 if on else 0x00]))


def cmd_read_sw_version() -> bytes:
    return build_frame(Cmd.READ_SW_VERSION)


def cmd_read_hw_version() -> bytes:
    return build_frame(Cmd.READ_HW_VERSION)


def cmd_read_battery() -> bytes:
    return build_frame(Cmd.READ_BATTERY)


def cmd_single_servo(
    servo_id: int,
    angle: int | float,
    run_time: int = 25,
    frame_interval: int = 16,
) -> bytes:
    """0x22: move one servo (1-indexed hardware ID 1..16, angle 0..180)."""
    if not 1 <= servo_id <= NUM_SERVOS:
        raise ValueError(f"servo_id must be 1..{NUM_SERVOS}, got {servo_id}")
    a = max(ANGLE_MIN, min(ANGLE_MAX, round(float(angle))))
    rt = max(1, min(255, int(run_time)))
    fi = max(1, min(65535, int(frame_interval)))
    params = struct.pack(">BBBH", servo_id, a, rt, fi)
    return build_frame(Cmd.SINGLE_SERVO, params)


def cmd_multi_servo(
    angles: Sequence[int | float],
    run_time: int = 25,
    frame_interval: int = 16,
    interval_bytes: int = 2,
) -> bytes:
    """0x23: move all 16 servos simultaneously.

    Defaults to 2-byte big-endian frame_interval (matching real-hardware
    verified alvaroferran/Alpha1S & andresjjn/alpha1s-sdk), while supporting
    interval_bytes=1 for strict PDF V20151215 variants.
    """
    if len(angles) != NUM_SERVOS:
        raise ValueError(f"Expected {NUM_SERVOS} angles, got {len(angles)}")
    clamped = bytes(max(ANGLE_MIN, min(ANGLE_MAX, round(float(a)))) for a in angles)
    rt = max(1, min(255, int(run_time)))
    if interval_bytes == 1:
        fi = max(1, min(255, int(frame_interval)))
        params = clamped + struct.pack("BB", rt, fi)
    else:
        fi = max(1, min(65535, int(frame_interval)))
        params = clamped + struct.pack(">BH", rt, fi)
    return build_frame(Cmd.MULTI_SERVO, params)


def cmd_read_single_angle(servo_id: int) -> bytes:
    if not 1 <= servo_id <= NUM_SERVOS:
        raise ValueError(f"servo_id must be 1..{NUM_SERVOS}, got {servo_id}")
    return build_frame(Cmd.READ_SINGLE_ANGLE, bytes([servo_id]))


def cmd_read_all_angles() -> bytes:
    return build_frame(Cmd.READ_MULTI_ANGLE)


# --- Response parsers ---

def parse_battery(params: bytes) -> dict:
    """Decode 0x18 battery response (supports both PDF & community byte orders)."""
    if len(params) < 4:
        return {
            "voltage_mv": 0,
            "charging": False,
            "percent": 0,
            "raw_hex": format_hex(params),
        }
    voltage_mv = struct.unpack(">H", params[:2])[0]
    b2, b3 = int(params[2]), int(params[3])
    # PDF V20151215: [V_hi, V_lo, charging(0/1/2), pct(0..100)]
    # Alt firmware / SDK: [V_hi, V_lo, pct(0..100), charging(0/1)]
    if b2 in (0, 1, 2) and b3 > 2:
        charging = b2 == 1
        pct = max(0, min(100, b3))
    elif b3 in (0, 1, 2) and b2 > 2:
        pct = max(0, min(100, b2))
        charging = b3 == 1
    else:
        charging = b2 == 1
        pct = max(0, min(100, b3))
    return {
        "voltage_mv": voltage_mv,
        "charging": charging,
        "percent": pct,
        "raw_hex": format_hex(params),
    }


def parse_all_angles(params: bytes) -> list[int]:
    """Decode 0x25 response into 16 integer values (0xFE=bad ID, 0xFF=no reply)."""
    return [int(b) for b in params[:NUM_SERVOS]]
