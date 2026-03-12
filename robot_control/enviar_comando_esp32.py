import argparse
import time

from esp32_serial import Esp32SerialClient, MotionCommand


PRESETS = {
    "stop": MotionCommand(mode="stop", v=0.0, w=0.0, gripper="hold", obstacle=0),
    "search": MotionCommand(mode="search", v=0.0, w=0.25, gripper="open", obstacle=0),
    "approach": MotionCommand(mode="approach", v=0.15, w=0.0, gripper="open", obstacle=0),
    "grip_open": MotionCommand(mode="grab", v=0.0, w=0.0, gripper="open", obstacle=0),
    "grip_close": MotionCommand(mode="grab", v=0.0, w=0.0, gripper="close", obstacle=0),
}


def build_command_from_args(args: argparse.Namespace) -> MotionCommand:
    if args.preset != "custom":
        preset = PRESETS[args.preset]
        return MotionCommand(**vars(preset))

    return MotionCommand(
        mode=args.mode,
        v=args.v,
        w=args.w,
        target_x=args.target_x,
        target_z=args.target_z,
        gripper=args.gripper,
        obstacle=1 if args.obstacle else 0,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send basic motion commands to ESP32 over serial.")
    parser.add_argument("--port", required=True, help="Serial port. Example: COM6")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument(
        "--preset",
        default="stop",
        choices=["stop", "search", "approach", "grip_open", "grip_close", "custom"],
        help="Ready command presets",
    )

    parser.add_argument("--mode", default="approach", help="Used only with --preset custom")
    parser.add_argument("--v", type=float, default=0.0, help="Linear velocity m/s")
    parser.add_argument("--w", type=float, default=0.0, help="Angular velocity rad/s")
    parser.add_argument("--target-x", type=float, default=0.0, help="Target X in robot frame (m)")
    parser.add_argument("--target-z", type=float, default=0.0, help="Target Z distance (m)")
    parser.add_argument("--gripper", default="hold", choices=["hold", "open", "close"]) 
    parser.add_argument("--obstacle", action="store_true", help="Set obstacle flag to 1")

    parser.add_argument("--count", type=int, default=1, help="How many packets to send")
    parser.add_argument("--hz", type=float, default=5.0, help="Rate for repeated send")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = build_command_from_args(args)
    period = 1.0 / args.hz if args.hz > 0 else 0.2

    client = Esp32SerialClient(port=args.port, baudrate=args.baud)
    try:
        for _ in range(max(1, args.count)):
            packet = client.send(command)
            print(f"Sent: {packet}")
            time.sleep(period)
    finally:
        client.close()


if __name__ == "__main__":
    main()
