import cv2
from pathlib import Path

# Configuración del tablero (ajusta según tu tablero: esquinas internas)
COLUMNAS = 9
FILAS = 6


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
SAMPLES_DIR = PROJECT_ROOT / 'data' / 'calibracion' / 'muestras_calibracion'
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

existing = sorted(SAMPLES_DIR.glob('foto_*.jpg'))
count = len(existing)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Instrucciones: Presiona 'S' para guardar una foto, 'Q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Mostrar imagen con una guía central
    h, w, _ = frame.shape
    cv2.line(frame, (w//2, 0), (w//2, h), (0,0,255), 2)
    
    cv2.imshow('Captura de Calibracion', frame)
    
    key = cv2.waitKey(1)
    if key == ord('s'):
        nombre_archivo = SAMPLES_DIR / f'foto_{count:04d}.jpg'
        cv2.imwrite(str(nombre_archivo), frame)
        print(f"Foto {count} guardada con éxito.")
        count += 1
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()