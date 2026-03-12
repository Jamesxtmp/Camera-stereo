import argparse
import re
import time
from pathlib import Path

import cv2


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'calibracion' / 'muestras_calibracion'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Captura fotos desde la camara para calibracion o dataset. "
            "Compatible con flujo estereo lado a lado."
        )
    )
    parser.add_argument("--camera", type=int, default=0, help="Indice de camara (default: 0)")
    parser.add_argument("--width", type=int, default=2560, help="Ancho del frame (default: 2560)")
    parser.add_argument("--height", type=int, default=720, help="Alto del frame (default: 720)")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Carpeta de salida (default: data/calibracion/muestras_calibracion)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="foto",
        help="Prefijo del nombre de archivo (default: foto)",
    )
    parser.add_argument(
        "--auto-seconds",
        type=float,
        default=1.5,
        help="Intervalo para captura automatica en segundos (default: 1.5)",
    )
    parser.add_argument(
        "--check-board",
        action="store_true",
        help="Solo guardar si detecta tablero en ambas mitades (calibracion estereo)",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=8,
        help="Columnas internas del tablero (default: 8)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=5,
        help="Filas internas del tablero (default: 5)",
    )
    parser.add_argument(
        "--save-split",
        action="store_true",
        help="Ademas de la foto completa, guarda vista izquierda y derecha",
    )
    return parser.parse_args()


def next_index(output_dir: Path, prefix: str) -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.jpg$")
    indices = []

    for p in output_dir.glob(f"{prefix}_*.jpg"):
        match = pattern.match(p.name)
        if match:
            indices.append(int(match.group(1)))

    if not indices:
        return 0
    return max(indices) + 1


def detect_stereo_board(frame, cols: int, rows: int):
    h, w = frame.shape[:2]
    mid = w // 2
    left = frame[:, :mid]
    right = frame[:, mid:]

    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    board_size = (cols, rows)
    ret_left, _ = cv2.findChessboardCorners(gray_left, board_size, None)
    ret_right, _ = cv2.findChessboardCorners(gray_right, board_size, None)

    return ret_left and ret_right


def draw_hud(frame, lines):
    y = 30
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 28


def save_frame(frame, output_dir: Path, prefix: str, idx: int, save_split: bool):
    filename = output_dir / f"{prefix}_{idx:04d}.jpg"
    cv2.imwrite(str(filename), frame)

    if save_split:
        h, w = frame.shape[:2]
        mid = w // 2
        left_name = output_dir / f"{prefix}_{idx:04d}_L.jpg"
        right_name = output_dir / f"{prefix}_{idx:04d}_R.jpg"
        cv2.imwrite(str(left_name), frame[:, :mid])
        cv2.imwrite(str(right_name), frame[:, mid:])

    return filename


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise SystemExit(
            "No se pudo abrir la camara. Prueba con --camera 1 o revisa permisos/dispositivo."
        )

    auto_mode = False
    last_auto_save = 0.0
    counter = next_index(args.output, args.prefix)

    print("Controles:")
    print("  S = guardar foto")
    print("  A = activar/desactivar guardado automatico")
    print("  Q = salir")
    if args.check_board:
        print(f"  Modo tablero activo: {args.cols}x{args.rows} (esquinas internas)")
    print(f"  Guardando en: {args.output.resolve()}")

    window_name = "Captura de Fotos"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer un frame de la camara.")
            break

        board_ok = True
        if args.check_board:
            board_ok = detect_stereo_board(frame, args.cols, args.rows)

        hud = [
            (f"Fotos guardadas: {counter}", (40, 220, 40)),
            (
                "AUTO: ON" if auto_mode else "AUTO: OFF",
                (0, 200, 255) if auto_mode else (180, 180, 180),
            ),
            (
                "Tablero: OK" if board_ok else "Tablero: NO",
                (40, 220, 40) if board_ok else (0, 0, 255),
            )
            if args.check_board
            else ("Tablero: desactivado", (140, 140, 140)),
            ("S guardar | A auto | Q salir", (255, 255, 255)),
        ]

        # Guia vertical para camara estereo lado a lado.
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 0, 255), 2)
        draw_hud(frame, hud)
        cv2.imshow(window_name, frame)

        now = time.time()
        if auto_mode and now - last_auto_save >= args.auto_seconds:
            if board_ok:
                saved_path = save_frame(frame, args.output, args.prefix, counter, args.save_split)
                print(f"[AUTO] Guardada: {saved_path.name}")
                counter += 1
                last_auto_save = now
            else:
                last_auto_save = now

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("a"):
            auto_mode = not auto_mode
            last_auto_save = 0.0
        if key == ord("s"):
            if args.check_board and not board_ok:
                print("No se guardo: no se detecto tablero en ambas camaras.")
                continue

            saved_path = save_frame(frame, args.output, args.prefix, counter, args.save_split)
            print(f"Guardada: {saved_path.name}")
            counter += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Captura finalizada.")


if __name__ == "__main__":
    main()
