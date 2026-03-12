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

# Cargar calibración
try:
    calibration_path = CALIBRATION_PATH
    legacy_calibration_path = PROJECT_ROOT / 'calibracion_estereo.npz'
    if not calibration_path.exists() and legacy_calibration_path.exists():
        calibration_path = legacy_calibration_path

    data = np.load(str(calibration_path))
    map_l1, map_l2 = cv2.initUndistortRectifyMap(data['mtx_l'], data['dist_l'], data['R1'], data['P1'], (1280, 720), cv2.CV_16SC2)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(data['mtx_r'], data['dist_r'], data['R2'], data['P2'], (1280, 720), cv2.CV_16SC2)
except:
    print("Falta el archivo de calibración.")
    exit()

def nothing(x): pass

# Crear ventana de controles
cv2.namedWindow('Controles', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Controles', 400, 300)
cv2.createTrackbar('Num Disparities', 'Controles', 4, 15, nothing) # x16
cv2.createTrackbar('Block Size', 'Controles', 2, 10, nothing)      # Debe ser impar
cv2.createTrackbar('Uniqueness', 'Controles', 10, 30, nothing)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Obtener valores de los controles
    numD = cv2.getTrackbarPos('Num Disparities', 'Controles') * 16
    if numD == 0: numD = 16
    bSize = cv2.getTrackbarPos('Block Size', 'Controles') * 2 + 5 # Asegura que sea impar >= 5
    unique = cv2.getTrackbarPos('Uniqueness', 'Controles')

    # 2. Configurar el motor estéreo con los nuevos valores
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=numD,
        blockSize=bSize,
        uniquenessRatio=unique,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        P1=8 * 3 * bSize**2,
        P2=32 * 3 * bSize**2
    )

    # 3. Procesamiento
    img_l = cv2.remap(frame[:, :1280], map_l1, map_l2, cv2.INTER_LINEAR)
    img_r = cv2.remap(frame[:, 1280:], map_r1, map_r2, cv2.INTER_LINEAR)
    
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    
    disparity = stereo.compute(gray_l, gray_r)
    disp_vis = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # Mostrar
    cv2.imshow('Mapa en Tiempo Real', disp_color)
    cv2.imshow('Vista Original Rectificada', img_l)

    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()