from __future__ import annotations

import json
from dataclasses import asdict, dataclass


def xor_checksum(payload: str) -> int:
    value = 0
    for byte in payload.encode("utf-8"):
        value ^= byte
    return value


def build_packet(payload: dict) -> str:
    compact = json.dumps(payload, separators=(",", ":"))
    checksum = xor_checksum(compact)
    return f"{compact}*{checksum:02X}\\n"


@dataclass
class MotionCommand:
    mode: str = "stop"
    v: float = 0.0
    w: float = 0.0
    target_x: float = 0.0
    target_z: float = 0.0
    gripper: str = "hold"
    obstacle: int = 0
    seq: int = 0


class Esp32SerialClient:
    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        try:
            import serial
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "Missing dependency 'pyserial'. Install with: pip install pyserial"
            ) from exc

        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        self._seq = 0

    def send(self, command: MotionCommand) -> str:
        command.seq = self._seq
        self._seq += 1

        packet = build_packet(asdict(command))
        self._serial.write(packet.encode("ascii"))
        return packet.strip()

    def send_stop(self) -> str:
        return self.send(MotionCommand(mode="stop", v=0.0, w=0.0, gripper="hold"))

    def close(self) -> None:
        self._serial.close()
