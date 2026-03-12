import importlib
from pathlib import Path

import cv2
import numpy as np


FRAME_WIDTH = 2560
FRAME_HEIGHT = 720
SINGLE_VIEW_WIDTH = 1280
SINGLE_VIEW_HEIGHT = 720
CONFIDENCE_THRESHOLD = 0.45
WINDOW_NAME = 'Deteccion IA en Tiempo Real'


def resolve_project_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    if (script_dir / 'README.md').exists():
        return script_dir
    return script_dir.parent


PROJECT_ROOT = resolve_project_root()
MODEL_PATH = PROJECT_ROOT / 'models' / 'yolov8n.pt'
CALIBRATION_PATH = PROJECT_ROOT / 'data' / 'calibracion' / 'calibracion_estereo.npz'


def load_model():
    try:
        ultralytics = importlib.import_module('ultralytics')
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "No se encontro la libreria 'ultralytics'. Instalala con:\n"
            'pip install ultralytics'
        ) from exc

    model_path = MODEL_PATH
    legacy_model_path = PROJECT_ROOT / 'yolov8n.pt'
    if not model_path.exists() and legacy_model_path.exists():
        model_path = legacy_model_path

    if not model_path.exists():
        raise SystemExit(f'No se encontro el modelo en: {MODEL_PATH}')

    return ultralytics.YOLO(str(model_path))


def load_rectification_maps():
    try:
        calibration_path = CALIBRATION_PATH
        legacy_calibration_path = PROJECT_ROOT / 'calibracion_estereo.npz'
        if not calibration_path.exists() and legacy_calibration_path.exists():
            calibration_path = legacy_calibration_path

        data = np.load(str(calibration_path))
        map_l1, map_l2 = cv2.initUndistortRectifyMap(
            data['mtx_l'],
            data['dist_l'],
            data['R1'],
            data['P1'],
            (SINGLE_VIEW_WIDTH, SINGLE_VIEW_HEIGHT),
            cv2.CV_16SC2,
        )
        return map_l1, map_l2
    except Exception:
        print('No se pudo cargar la calibracion. Se usara la imagen sin rectificar.')
        return None


def get_left_view(frame, rectification_maps):
    height, width = frame.shape[:2]

    if width >= SINGLE_VIEW_WIDTH * 2:
        left_view = frame[:, : width // 2]
    else:
        left_view = frame

    if rectification_maps is None:
        return left_view

    if left_view.shape[1] != SINGLE_VIEW_WIDTH or left_view.shape[0] != SINGLE_VIEW_HEIGHT:
        return left_view

    map_l1, map_l2 = rectification_maps
    return cv2.remap(left_view, map_l1, map_l2, cv2.INTER_LINEAR)


def draw_detections(image, result):
    boxes = result.boxes
    if boxes is None:
        return image

    names = result.names

    for box in boxes:
        confidence = float(box.conf[0])
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        class_id = int(box.cls[0])
        label = names.get(class_id, str(class_id))
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)

        text = f'{label} {confidence:.2f}'
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2,
        )

        text_y = max(y1 - 10, text_height + 10)
        cv2.rectangle(
            image,
            (x1, text_y - text_height - baseline),
            (x1 + text_width + 10, text_y + baseline),
            (0, 220, 0),
            -1,
        )
        cv2.putText(
            image,
            text,
            (x1 + 5, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return image


def main():
    model = load_model()
    rectification_maps = load_rectification_maps()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise SystemExit('No se pudo abrir la camara.')

    print("Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print('No se pudo leer un frame de la camara.')
            break

        view = get_left_view(frame, rectification_maps)
        result = model.predict(view, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
        annotated = draw_detections(view.copy(), result)

        cv2.imshow(WINDOW_NAME, annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()