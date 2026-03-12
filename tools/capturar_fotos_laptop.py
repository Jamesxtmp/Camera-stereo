import os
import re
import threading
from pathlib import Path

import cv2


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
OUTPUT_DIR = PROJECT_ROOT / 'dataset' / 'images' / 'train'
PREFIX = 'train'


def next_index(output_dir: Path) -> int:
    pattern = re.compile(rf"^{re.escape(PREFIX)}_(\d+)\.jpg$")
    indices = [
        int(m.group(1))
        for p in output_dir.glob(f"{PREFIX}_*.jpg")
        if (m := pattern.match(p.name))
    ]
    return max(indices) + 1 if indices else 0


def draw_hud(frame, counter: int):
    lines = [
        (f"Fotos: {counter}", (40, 220, 40)),
        ("S = guardar  |  Q = salir", (255, 255, 255)),
    ]
    y = 30
    for text, color in lines:
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 28


class CameraThread:
    """Captura frames en segundo plano para que el hilo principal nunca espere a la camara."""

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame

    def get_frame(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    backend = getattr(cv2, 'CAP_DSHOW', cv2.CAP_ANY) if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la camara. Conectala y vuelve a intentarlo.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    camera = CameraThread(cap)
    counter = next_index(OUTPUT_DIR)
    print(f"Guardando en: {OUTPUT_DIR.resolve()}")
    print("S = guardar foto  |  Q = salir")

    cv2.namedWindow("Captura", cv2.WINDOW_NORMAL)

    while True:
        frame = camera.get_frame()
        if frame is None:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Muestra a mitad de resolucion para no sobrecargar la pantalla.
        # La foto guardada siempre es el frame original a maxima resolucion.
        display = cv2.resize(frame, (1280, 360))
        draw_hud(display, counter)
        cv2.imshow("Captura", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            filename = OUTPUT_DIR / f"{PREFIX}_{counter:04d}.jpg"
            cv2.imwrite(str(filename), frame)
            print(f"Guardada: {filename.name}")
            counter += 1

    camera.stop()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Sesion terminada. Total fotos: {counter}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido.")
