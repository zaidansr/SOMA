"""Physical UBTECH Alpha 1S driver supporting USB Serial, RFCOMM, and BLE.

Enforces Twin-First Safe Preview: actuation frames only transmit to the real
robot once `hardware_armed=True`, while `stop()` and `power_off_servos()` ALWAYS
transmit when connected so emergency stop can never be blocked.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

from ..schema import RobotCapabilityDescriptor
from .alpha1s_protocol import (
    NUM_SERVOS,
    STM32_PIDS,
    STM32_VID,
    cmd_exec_action,
    cmd_handshake,
    cmd_multi_servo,
    cmd_play_stop,
    cmd_read_all_angles,
    cmd_read_battery,
    cmd_read_hw_version,
    cmd_read_sw_version,
    cmd_servo_led,
    cmd_servo_power_off,
    cmd_single_servo,
    cmd_volume,
    find_frames,
    ms_to_travel_units,
    parse_all_angles,
    parse_battery,
)
from .base import DriverTelemetry, RobotDriver

logger = logging.getLogger("soma.hardware.alpha1s")


def scan_usb_ports() -> list[dict]:
    """Enumerate Windows/POSIX COM ports, highlighting Alpha 1S STM32 & BT SPP ports."""
    results: list[dict] = []
    try:
        import serial.tools.list_ports

        for p in serial.tools.list_ports.comports():
            desc = p.description or ""
            is_stm32 = (p.vid == STM32_VID and p.pid in STM32_PIDS) or (
                "stmicroelectronics" in desc.lower()
            )
            is_bt_spp = "bluetooth" in desc.lower() or "serial over bluetooth" in desc.lower()
            results.append(
                {
                    "port": p.device,
                    "description": desc,
                    "vid": f"0x{p.vid:04X}" if p.vid is not None else None,
                    "pid": f"0x{p.pid:04X}" if p.pid is not None else None,
                    "likely_alpha1s": is_stm32,
                    "bluetooth_spp": is_bt_spp,
                    "suggested_transport": "usb_serial",
                }
            )
    except Exception as exc:
        logger.warning("COM port scan error: %s", exc)
    results.sort(key=lambda r: (not r["likely_alpha1s"], not r["bluetooth_spp"], r["port"]))
    return results


async def scan_ble_devices(timeout: float = 4.0) -> list[dict]:
    """Scan for nearby BLE devices advertising Alpha 1S / UBTECH names."""
    try:
        from bleak import BleakScanner
    except ImportError:
        return []
    found: list[dict] = []
    try:
        devices = await BleakScanner.discover(timeout=timeout)
        for d in devices:
            name = getattr(d, "name", None) or ""
            if "alpha" in name.lower() or "ubt" in name.lower() or name:
                found.append(
                    {
                        "name": name or "(unnamed)",
                        "address": d.address,
                        "likely_alpha1s": "alpha" in name.lower() or "ubt" in name.lower(),
                        "suggested_transport": "ble",
                    }
                )
    except Exception as exc:
        logger.warning("BLE scan error: %s", exc)
    found.sort(key=lambda x: (not x["likely_alpha1s"], x["name"]))
    return found


class RawByteTransport(ABC):
    @abstractmethod
    async def open(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def write(self, data: bytes) -> None: ...

    @abstractmethod
    async def read(self, timeout: float = 1.5) -> Optional[bytes]: ...

    @property
    @abstractmethod
    def is_open(self) -> bool: ...


class SerialByteTransport(RawByteTransport):
    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self._ser = None

    async def open(self) -> None:
        import serial

        loop = asyncio.get_running_loop()

        def _open():
            ser = serial.Serial(self.port, self.baud, timeout=0.6)
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            return ser

        self._ser = await loop.run_in_executor(None, _open)

    async def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    async def write(self, data: bytes) -> None:
        if not self.is_open:
            raise ConnectionError("Serial port is closed")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._ser.write, data)

    async def read(self, timeout: float = 1.5) -> Optional[bytes]:
        if not self.is_open:
            return None
        loop = asyncio.get_running_loop()
        self._ser.timeout = timeout
        try:
            data = await loop.run_in_executor(None, self._ser.read, 512)
            return data if data else None
        except Exception:
            return None

    @property
    def is_open(self) -> bool:
        return self._ser is not None and bool(self._ser.is_open)


class RfcommByteTransport(RawByteTransport):
    """Bluetooth Classic RFCOMM transport via Python 3.12 native AF_BLUETOOTH."""

    def __init__(self, mac_address: str, channel: int = 6):
        self.mac_address = mac_address
        self.channel = channel
        self._sock: Optional[socket.socket] = None

    async def open(self) -> None:
        if not hasattr(socket, "AF_BLUETOOTH"):
            raise RuntimeError("Python AF_BLUETOOTH is unavailable on this platform")
        loop = asyncio.get_running_loop()

        def _connect():
            s = socket.socket(
                socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM
            )
            s.settimeout(6.0)
            s.connect((self.mac_address, self.channel))
            s.settimeout(1.5)
            return s

        self._sock = await loop.run_in_executor(None, _connect)

    async def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    async def write(self, data: bytes) -> None:
        if self._sock is None:
            raise ConnectionError("RFCOMM socket is closed")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._sock.sendall, data)

    async def read(self, timeout: float = 1.5) -> Optional[bytes]:
        if self._sock is None:
            return None
        loop = asyncio.get_running_loop()
        self._sock.settimeout(timeout)
        try:
            data = await loop.run_in_executor(None, self._sock.recv, 512)
            return data if data else None
        except socket.timeout:
            return None
        except Exception:
            return None

    @property
    def is_open(self) -> bool:
        return self._sock is not None


class BleByteTransport(RawByteTransport):
    """BLE GATT UART transport via bleak with characteristic auto-detection."""

    def __init__(self, address_or_name: str):
        self.target = address_or_name
        self._client = None
        self._write_uuid: Optional[str] = None
        self._notify_uuid: Optional[str] = None
        self._rx_buf = bytearray()
        self._rx_event = threading.Event()
        self._rx_lock = threading.Lock()

    async def open(self) -> None:
        from bleak import BleakClient, BleakScanner

        address = self.target
        if ":" not in self.target and len(self.target.replace("-", "")) != 32:
            devices = await BleakScanner.discover(timeout=5.0)
            match = None
            for d in devices:
                nm = getattr(d, "name", None) or ""
                if self.target.lower() in nm.lower():
                    match = d.address
                    break
            if not match:
                raise ConnectionError(f"BLE device matching {self.target!r} not found")
            address = match

        client = BleakClient(address)
        await client.connect()
        for svc in client.services:
            for ch in svc.characteristics:
                props = ch.properties
                if self._write_uuid is None and (
                    "write" in props or "write-without-response" in props
                ):
                    self._write_uuid = ch.uuid
                if self._notify_uuid is None and (
                    "notify" in props or "indicate" in props
                ):
                    self._notify_uuid = ch.uuid
        if self._write_uuid is None:
            await client.disconnect()
            raise ConnectionError("No writable BLE GATT characteristic found")
        if self._notify_uuid:
            await client.start_notify(self._notify_uuid, self._on_notify)
        self._client = client

    def _on_notify(self, _sender, data: bytearray) -> None:
        with self._rx_lock:
            self._rx_buf.extend(data)
        self._rx_event.set()

    async def close(self) -> None:
        if self._client is not None:
            try:
                if self._notify_uuid:
                    await self._client.stop_notify(self._notify_uuid)
            except Exception:
                pass
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._client = None

    async def write(self, data: bytes) -> None:
        if not self._client or not self._write_uuid:
            raise ConnectionError("BLE client not connected")
        with self._rx_lock:
            self._rx_buf.clear()
        self._rx_event.clear()
        await self._client.write_gatt_char(self._write_uuid, data, response=True)

    async def read(self, timeout: float = 1.5) -> Optional[bytes]:
        if not self._client:
            return None
        loop = asyncio.get_running_loop()
        got = await loop.run_in_executor(None, self._rx_event.wait, timeout)
        if not got:
            return None
        with self._rx_lock:
            out = bytes(self._rx_buf)
            self._rx_buf.clear()
        return out or None

    @property
    def is_open(self) -> bool:
        return self._client is not None and bool(self._client.is_connected)


class Alpha1SDriver(RobotDriver):
    """Real UBTECH Alpha 1S driver with Twin-First safety interlock."""

    def __init__(
        self,
        rcd: RobotCapabilityDescriptor,
        transport_name: str = "usb_serial",
        address: str = "COM3",
        baud: int = 115200,
        interval_bytes: int = 2,
        mock_transport: Optional[RawByteTransport] = None,
    ):
        super().__init__(rcd)
        self._transport_name = transport_name
        self._address = address
        self._baud = baud
        self._interval_bytes = interval_bytes
        self._io_lock = asyncio.Lock()

        if mock_transport is not None:
            self._transport: RawByteTransport = mock_transport
        elif transport_name == "rfcomm":
            self._transport = RfcommByteTransport(address, rcd.hardware.rfcomm_channel)
        elif transport_name == "ble":
            self._transport = BleByteTransport(address)
        else:
            self._transport = SerialByteTransport(address, baud)

        self._telemetry = DriverTelemetry(
            connected=False,
            mode="hardware",
            transport=transport_name,
            address=address,
            battery_mv=7800,
            battery_pct=85.0,
            charging=False,
            servos_powered=True,
            leds_on=True,
            fw_version="unknown",
            hw_version="alpha1s",
            hardware_armed=False,
        )

    def _ordered_joints(self):
        return sorted(self.rcd.actuated_joints, key=lambda j: j.hardware_id)

    def _ordered_angle_list(self) -> list[int]:
        return [round(self._angles.get(j.name, j.home_deg)) for j in self._ordered_joints()]

    async def _tx_rx(
        self, frame: bytes, cmd_code: int, summary: str, expect_reply: bool = True, timeout: float = 1.2
    ) -> Optional[tuple[int, bytes]]:
        async with self._io_lock:
            self._record_packet("tx", self._transport_name, cmd_code, frame, summary)
            await self._transport.write(frame)
            if not expect_reply:
                return None
            raw = await self._transport.read(timeout=timeout)
            if not raw:
                return None
            frames = find_frames(raw)
            if not frames:
                return None
            rx_cmd, rx_params = frames[0]
            self._record_packet("rx", self._transport_name, rx_cmd, raw, f"ACK {len(rx_params)}B")
            return rx_cmd, rx_params

    async def connect(self, arm_immediately: bool = False, **kwargs) -> None:
        await self._transport.open()
        self._telemetry.connected = True
        self._telemetry.hardware_armed = bool(arm_immediately)
        # Non-actuating handshake & telemetry reads
        try:
            hs = await self._tx_rx(cmd_handshake(), 0x01, "HANDSHAKE", timeout=1.2)
            if hs:
                self._telemetry.extra["device_name"] = hs[1].decode("utf-8", errors="replace").strip("\x00")
        except Exception as exc:
            logger.debug("Handshake skipped: %s", exc)
        try:
            sw = await self._tx_rx(cmd_read_sw_version(), 0x11, "READ_SW_VERSION", timeout=1.0)
            if sw:
                self._telemetry.fw_version = sw[1].decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            pass
        try:
            hw = await self._tx_rx(cmd_read_hw_version(), 0x20, "READ_HW_VERSION", timeout=1.0)
            if hw:
                self._telemetry.hw_version = hw[1].decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            pass
        try:
            await self.read_battery()
        except Exception:
            pass

    async def disconnect(self) -> None:
        self._telemetry.hardware_armed = False
        self._telemetry.connected = False
        await self._transport.close()

    async def set_armed(self, armed: bool) -> None:
        self._telemetry.hardware_armed = bool(armed)
        logger.info("Alpha 1S hardware armed = %s", self._telemetry.hardware_armed)

    async def set_joints(self, angles: dict[str, float], duration_ms: int = 500) -> dict:
        for k, v in angles.items():
            if k in self._angles:
                self._angles[k] = round(float(v), 2)
        if not self._telemetry.hardware_armed:
            return {
                "status": "preview_only",
                "mode": "twin_preview",
                "note": "Hardware connected in Safe Preview mode (not armed). Twin updated only.",
                "angles": self.current_angles,
            }
        if not self._telemetry.charging and self._telemetry.battery_pct <= self.rcd.safety.min_battery_pct:
            await self.stop()
            await self.power_off_servos()
            return {"status": "blocked_low_battery", "battery_pct": self._telemetry.battery_pct}

        angle_list = self._ordered_angle_list()
        if len(angle_list) != NUM_SERVOS:
            return {"status": "error", "message": f"Expected {NUM_SERVOS} joints"}
        frame = cmd_multi_servo(
            angle_list,
            run_time=ms_to_travel_units(duration_ms),
            interval_bytes=self._interval_bytes,
        )
        self._telemetry.servos_powered = True
        await self._tx_rx(
            frame, 0x23, f"MULTI_SERVO 16ch t={duration_ms}ms", expect_reply=False
        )
        return {"status": "dispatched", "mode": "hardware", "angles": self.current_angles}

    async def set_single_joint(
        self, joint_name: str, angle: float, duration_ms: int = 400
    ) -> dict:
        if joint_name in self._angles:
            self._angles[joint_name] = round(float(angle), 2)
        if not self._telemetry.hardware_armed:
            return {
                "status": "preview_only",
                "mode": "twin_preview",
                "joint": joint_name,
                "angle": angle,
            }
        spec = self.rcd.joint_by_name(joint_name)
        if spec is None or not 1 <= spec.hardware_id <= NUM_SERVOS:
            return {"status": "error", "message": f"Invalid Alpha 1S joint {joint_name}"}
        frame = cmd_single_servo(
            spec.hardware_id, angle, run_time=ms_to_travel_units(duration_ms)
        )
        self._telemetry.servos_powered = True
        await self._tx_rx(
            frame, 0x22, f"SINGLE_SERVO id={spec.hardware_id} -> {angle:.0f}°", expect_reply=False
        )
        return {"status": "dispatched", "mode": "hardware", "joint": joint_name, "angle": angle}

    async def read_joints(self) -> dict[str, float]:
        """Passive kinesthetic readback: powers servos off briefly, then reads 0x25."""
        await self.power_off_servos()
        await asyncio.sleep(0.2)
        resp = await self._tx_rx(cmd_read_all_angles(), 0x25, "READ_MULTI_ANGLE", timeout=2.0)
        if resp:
            vals = parse_all_angles(resp[1])
            ordered = self._ordered_joints()
            for idx, joint in enumerate(ordered):
                if idx < len(vals) and vals[idx] < 0xFE:
                    self._angles[joint.name] = float(vals[idx])
        return self.current_angles

    async def stop(self) -> None:
        """Emergency/playback stop — ALWAYS transmits when connected."""
        self._telemetry.last_action = "stop"
        if self._transport.is_open:
            await self._tx_rx(cmd_play_stop(), 0x05, "PLAY_STOP (ESTOP)", expect_reply=False)

    async def power_off_servos(self) -> None:
        """Cut torque on all 16 servos — ALWAYS transmits when connected."""
        self._telemetry.servos_powered = False
        if self._transport.is_open:
            await self._tx_rx(
                cmd_servo_power_off(), 0x0C, "SERVO_POWER_OFF (limp)", expect_reply=False
            )

    async def play_action(self, name: str) -> dict:
        self._telemetry.last_action = name
        if not self._telemetry.hardware_armed:
            return {"status": "preview_only", "mode": "twin_preview", "action": name}
        self._telemetry.servos_powered = True
        await self._tx_rx(
            cmd_exec_action(name), 0x03, f"ACTION_LIST_EXEC '{name}'", expect_reply=False
        )
        return {"status": "dispatched", "mode": "hardware", "action": name}

    async def set_leds(self, on: bool) -> None:
        self._telemetry.leds_on = bool(on)
        if self._transport.is_open:
            await self._tx_rx(
                cmd_servo_led(on), 0x0D, f"SERVO_LED {'ON' if on else 'OFF'}", expect_reply=False
            )

    async def set_volume(self, level: int) -> None:
        lvl = max(0, min(255, int(level)))
        self._telemetry.volume = lvl
        if self._transport.is_open:
            await self._tx_rx(cmd_volume(lvl), 0x0B, f"VOLUME {lvl}", expect_reply=False)

    async def read_battery(self) -> dict:
        if not self._transport.is_open:
            return {
                "voltage_mv": self._telemetry.battery_mv,
                "percent": self._telemetry.battery_pct,
                "charging": self._telemetry.charging,
            }
        resp = await self._tx_rx(cmd_read_battery(), 0x18, "READ_BATTERY", timeout=1.5)
        if resp:
            info = parse_battery(resp[1])
            self._telemetry.battery_mv = info["voltage_mv"]
            self._telemetry.battery_pct = float(info["percent"])
            self._telemetry.charging = bool(info["charging"])
            if not self._telemetry.charging and self._telemetry.battery_pct <= self.rcd.safety.min_battery_pct:
                await self.stop()
                await self.power_off_servos()
            return info
        return {
            "voltage_mv": self._telemetry.battery_mv,
            "percent": self._telemetry.battery_pct,
            "charging": self._telemetry.charging,
        }

    def get_telemetry(self) -> DriverTelemetry:
        return self._telemetry.model_copy(deep=True)
