import cv2
import numpy as np
from pathlib import Path


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
CALIBRATION_PATH = PROJECT_ROOT / 'data' / 'calibracion' / 'calibracion_estereo.npz'

# 1. Cargar los datos de calibración
try:
    calibration_path = CALIBRATION_PATH
    legacy_calibration_path = PROJECT_ROOT / 'calibracion_estereo.npz'
    if not calibration_path.exists() and legacy_calibration_path.exists():
        calibration_path = legacy_calibration_path

    data = np.load(str(calibration_path))
    mtx_l, dist_l = data['mtx_l'], data['dist_l']
    mtx_r, dist_r = data['mtx_r'], data['dist_r']
    R1, R2, P1, P2 = data['R1'], data['R2'], data['P1'], data['P2']
except:
    print(f"Error: No se encontro el archivo de calibracion en {CALIBRATION_PATH}.")
    exit()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# 2. Preparar los mapas de rectificación (esto hace que el video sea fluido)
h, w = 720, 1280 # Tamaño de un solo ojo
map_l1, map_l2 = cv2.initUndistortRectifyMap(mtx_l, dist_l, R1, P1, (w, h), cv2.CV_16SC2)
map_r1, map_r2 = cv2.initUndistortRectifyMap(mtx_r, dist_r, R2, P2, (w, h), cv2.CV_16SC2)

# 3. Configurar el algoritmo de estéreo (StereoSGBM)
# Estos valores se pueden ajustar para mejorar la calidad
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64, # Debe ser divisible por 16
    blockSize=5,
    P1=8 * 3 * 5 ** 2,
    P2=32 * 3 * 5 ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=15,
    speckleWindowSize=0,
    speckleRange=2,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

cv2.namedWindow('Mapa de Profundidad', cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret: break

    # Separar y Rectificar (quitar distorsión y alinear)
    img_l = cv2.remap(frame[:, :w], map_l1, map_l2, cv2.INTER_LINEAR)
    img_r = cv2.remap(frame[:, w:], map_r1, map_r2, cv2.INTER_LINEAR)

    # Calcular disparidad
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    disparity = stereo.compute(gray_l, gray_r)

    # Normalizar para poder visualizar (convertir a 0-255)
    disp_vis = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Aplicar un mapa de color (Jet es el clásico azul-rojo)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # Mostrar resultados
    cv2.imshow('Cámara Rectificada Izq', img_l)
    cv2.imshow('Mapa de Profundidad', disp_color)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()