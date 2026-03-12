import numpy as np
import cv2
import glob
from pathlib import Path

# === CONFIGURACIÓN DEL TABLERO (ESQUINAS INTERNAS) ===
COLUMNAS = 8  # Puntos de cruce horizontales
FILAS = 5     # Puntos de cruce verticales
SQUARE_SIZE = 25 # Tamaño del cuadro en milímetros (opcional para escala real)


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
SAMPLES_DIR = PROJECT_ROOT / 'data' / 'calibracion' / 'muestras_calibracion'
CALIBRATION_FILE = PROJECT_ROOT / 'data' / 'calibracion' / 'calibracion_estereo.npz'

# Preparar puntos del objeto (0,0,0), (1,0,0), (2,0,0) ...
objp = np.zeros((FILAS * COLUMNAS, 3), np.float32)
objp[:, :2] = np.mgrid[0:COLUMNAS, 0:FILAS].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE

# Listas para guardar puntos 3D y 2D de todas las imágenes
objpoints = [] # puntos 3d en el espacio real
imgpoints_l = [] # puntos 2d en plano imagen izquierda
imgpoints_r = [] # puntos 2d en plano imagen derecha

# Leer todas las imágenes de la carpeta
images = glob.glob(str(SAMPLES_DIR / '*.jpg'))
print(f"Encontradas {len(images)} imágenes para procesar...")

if not images:
    raise SystemExit(f'No hay imagenes en: {SAMPLES_DIR}')

for fname in images:
    img = cv2.imread(fname)
    h, w, _ = img.shape
    mid = w // 2
    
    # Separar ojos
    gray_l = cv2.cvtColor(img[:, :mid], cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img[:, mid:], cv2.COLOR_BGR2GRAY)

    # Encontrar esquinas en ambos ojos
    ret_l, corners_l = cv2.findChessboardCorners(gray_l, (COLUMNAS, FILAS), None)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, (COLUMNAS, FILAS), None)

    # Si se encuentran en ambos, guardar puntos
    if ret_l and ret_r:
        objpoints.append(objp)
        
        # Refinar esquinas para mayor precisión
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_l2 = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
        imgpoints_l.append(corners_l2)
        
        corners_r2 = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
        imgpoints_r.append(corners_r2)
        
        print(f"Esquinas detectadas en: {fname}")
    else:
        print(f"Tablero no detectado en: {fname} (se ignorará)")

# === CALIBRACIÓN ESTÉREO ===
print("\nCalculando matrices de calibración... Esto puede tardar un poco.")

if not objpoints:
    raise SystemExit('No se detecto el tablero en suficientes imagenes validas.')

# 1. Calibrar cada cámara por separado primero (Intrínsecos)
ret_l, mtx_l, dist_l, rvecs_l, tvecs_l = cv2.calibrateCamera(objpoints, imgpoints_l, gray_l.shape[::-1], None, None)
ret_r, mtx_r, dist_r, rvecs_r, tvecs_r = cv2.calibrateCamera(objpoints, imgpoints_r, gray_r.shape[::-1], None, None)

# 2. Calibración Estéreo (Relación entre ambas cámaras)
flags = cv2.CALIB_FIX_INTRINSIC
criteria_stereo = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)

ret_stereo, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_l, imgpoints_r, mtx_l, dist_l, mtx_r, dist_r, 
    gray_l.shape[::-1], criteria=criteria_stereo, flags=flags)

# 3. Rectificación (Para que las filas de ambas imágenes coincidan)
R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(mtx_l, dist_l, mtx_r, dist_r, gray_l.shape[::-1], R, T)

# Guardar los resultados en un archivo para no tener que repetir esto
CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    str(CALIBRATION_FILE),
    mtx_l=mtx_l,
    dist_l=dist_l,
    mtx_r=mtx_r,
    dist_r=dist_r,
    R=R,
    T=T,
    R1=R1,
    R2=R2,
    P1=P1,
    P2=P2,
    Q=Q,
)

print("\n¡CALIBRACIÓN FINALIZADA!")
print(f"Se ha guardado el archivo '{CALIBRATION_FILE}'.")