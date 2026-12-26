"""Pure Feetech STS3215 half-duplex serial bus frame codec (SO-101 arm).

Implements the standard Dynamixel-like STS/SCS packet format used by the
LeRobot SO-ARM101's six STS3215 smart servos at 1,000,000 baud:

    FF FF ID LEN INST PARAM... CHK

    FF FF  2-byte preamble
    ID     Servo ID (1..6, or 0xFE for broadcast Sync Write)
    LEN    len(PARAM) + 2 (includes INST + CHK)
    INST   0x03 WRITE, 0x02 READ, 0x83 SYNC_WRITE
    CHK    (~(ID + LEN + INST + sum(PARAM))) & 0xFF

Angle mapping: 12-bit magnetic encoder ticks (0..4095, midpoint 2048 = 0°).
"""

from __future__ import annotations

import struct
from typing import Sequence

HEADER = b"\xFF\xFF"
BROADCAST_ID = 0xFE

INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_WRITE = 0x83

REG_TORQUE_ENABLE = 0x28
REG_GOAL_POSITION = 0x2A
REG_PRESENT_POSITION = 0x38


def deg_to_ticks(angle_deg: float) -> int:
    """Convert degrees relative to neutral (0°) into 12-bit STS3215 ticks (0..4095)."""
    ticks = round(2048.0 + (float(angle_deg) / 180.0) * 2048.0)
    return max(0, min(4095, ticks))


def ticks_to_deg(ticks: int) -> float:
    return round(((int(ticks) - 2048) / 2048.0) * 180.0, 2)


def _checksum(servo_id: int, length: int, inst: int, params: bytes) -> int:
    return (~(servo_id + length + inst + sum(params))) & 0xFF


def build_packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    chk = _checksum(servo_id, length, inst, params)
    return HEADER + bytes([servo_id, length, inst]) + params + bytes([chk])


def verify_packet(data: bytes) -> bool:
    if len(data) < 6 or data[:2] != HEADER:
        return False
    servo_id, length, inst = data[2], data[3], data[4]
    if length + 4 != len(data):
        return False
    params = data[5:-1]
    return data[-1] == _checksum(servo_id, length, inst, params)


def cmd_sync_write_positions(
    servo_angles: Sequence[tuple[int, float]],
    speed_ticks: int = 800,
) -> bytes:
    """Build an STS3215 SYNC_WRITE (0x83) goal position+speed frame for SO-101."""
    data_len = 6  # goal_pos(2B LE) + time(2B LE) + speed(2B LE)
    payload = bytearray([REG_GOAL_POSITION, data_len])
    for sid, angle_deg in servo_angles:
        ticks = deg_to_ticks(angle_deg)
        spd = max(0, min(4095, int(speed_ticks)))
        payload.extend(struct.pack("<BHHH", int(sid), ticks, 0, spd))
    return build_packet(BROADCAST_ID, INST_SYNC_WRITE, bytes(payload))


def cmd_write_torque_enable(servo_id: int, enabled: bool) -> bytes:
    """Enable (1) or cut (0) holding torque on one servo or broadcast 0xFE."""
    params = bytes([REG_TORQUE_ENABLE, 0x01 if enabled else 0x00])
    return build_packet(servo_id, INST_WRITE, params)


def format_hex(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)
