"""Unit tests for Feetech STS3215 and UBTECH Alpha 1S wire protocols & driver safety."""

import asyncio

from pathlib import Path

from soma.hardware import Alpha1SDriver
from soma.hardware.alpha1s_driver import RawByteTransport
from soma.hardware.alpha1s_protocol import (
    Cmd,
    build_frame,
    cmd_multi_servo,
    cmd_read_battery,
    cmd_servo_power_off,
    cmd_single_servo,
    find_frames,
    parse_battery,
    parse_frame,
)
from soma.hardware.feetech_protocol import (
    cmd_sync_write_positions,
    cmd_write_torque_enable,
    deg_to_ticks,
    ticks_to_deg,
    verify_packet,
)
from soma.schema import RobotCapabilityDescriptor

ROBOTS = Path(__file__).resolve().parent.parent / "robots"


def test_feetech_sts3215_packets():
    assert deg_to_ticks(0.0) == 2048
    assert ticks_to_deg(2048) == 0.0
    pkt = cmd_sync_write_positions([(1, 0.0), (2, 45.0), (6, 90.0)], speed_ticks=900)
    assert pkt[:2] == b"\xFF\xFF"
    assert verify_packet(pkt)
    td = cmd_write_torque_enable(0xFE, False)
    assert verify_packet(td)
    assert td[-2] == 0x00


def test_alpha1s_protocol_codec():
    frame = cmd_read_battery()
    assert frame[:2] == b"\xFB\xBF" and frame[-1:] == b"\xED"
    parsed = parse_frame(frame)
    assert parsed is not None and parsed[0] == Cmd.READ_BATTERY

    f_single = cmd_single_servo(2, 135, run_time=20)
    assert parse_frame(f_single) is not None

    f_multi = cmd_multi_servo([90] * 16, run_time=25, interval_bytes=2)
    assert parse_frame(f_multi) is not None
    f_multi_1b = cmd_multi_servo([90] * 16, run_time=25, interval_bytes=1)
    assert parse_frame(f_multi_1b) is not None

    # Stream extraction with junk prefix
    stream = b"\x00\xAA" + f_single + build_frame(Cmd.PLAY_STOP) + cmd_servo_power_off()
    found = find_frames(stream)
    assert [c for c, _ in found] == [Cmd.SINGLE_SERVO, Cmd.PLAY_STOP, Cmd.SERVO_POWER_OFF]

    # Both battery layouts
    assert parse_battery(b"\x1E\xDC\x00\x55")["percent"] == 85
    assert parse_battery(b"\x1E\xDC\x55\x01")["charging"] is True


class _MockTransport(RawByteTransport):
    def __init__(self):
        self.tx: list[bytes] = []
        self._open = False

    async def open(self):
        self._open = True

    async def close(self):
        self._open = False

    async def write(self, data: bytes):
        self.tx.append(data)

    async def read(self, timeout: float = 1.5):
        return None

    @property
    def is_open(self) -> bool:
        return self._open
