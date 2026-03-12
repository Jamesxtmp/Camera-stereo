"""
Script aislado para tomar fotos con la camara.
No depende de ninguna otra parte del proyecto.

Uso:
    python tomar_fotos.py

Las fotos se guardan en la carpeta 'fotos/' junto a este script.
Teclas: S = guardar  |  Q = salir
"""
import os

import cv2


CARPETA_SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fotos")
os.makedirs(CARPETA_SALIDA, exist_ok=True)


def siguiente_indice() -> int:
    archivos = [
        nombre for nombre in os.listdir(CARPETA_SALIDA)
        if nombre.startswith("foto_") and nombre.endswith(".jpg")
    ]
    if not archivos:
        return 0

    indices = []
    for nombre in archivos:
        try:
            indices.append(int(nombre[5:-4]))
        except ValueError:
            continue
    return max(indices) + 1 if indices else 0


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise SystemExit("No se pudo abrir la camara.")

contador = siguiente_indice()
print(f"Guardando fotos en: {CARPETA_SALIDA}")
print("S = guardar foto  |  Q = salir")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer la camara.")
        break

    alto, ancho, _ = frame.shape
    vista = frame.copy()
    cv2.putText(vista, f"Fotos: {contador}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(vista, "S guardar | Q salir", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Imagen Completa Real", vista)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('q'):
        break
    if tecla == ord('s'):
        nombre = os.path.join(CARPETA_SALIDA, f"foto_{contador:04d}.jpg")
        cv2.imwrite(nombre, frame)
        print(f"Guardada: {nombre}")
        contador += 1

cap.release()
cv2.destroyAllWindows()
print(f"Resolucion detectada: {ancho}x{alto}")
print(f"Listo. {contador} fotos guardadas en: {CARPETA_SALIDA}")
