# Proyecto Robot Playa - Lata Negra

Proyecto para vision estereo + deteccion IA + control serial de robot (ESP32).

## Objetivo

1. Calibrar camara estereo y generar mapa de profundidad.
2. Detectar objetos con YOLO en tiempo real.
3. Entrenar un modelo propio para clase `lata_negra`.
4. Enviar comandos de movimiento/garra a ESP32 por serial.

## Estructura actual

```text
apps/                       # Programas principales (uso frecuente)
  deteccion_ia_tiempo_real.py
  mapa_profundidad.py

tools/                      # Utilidades y herramientas de soporte
  camara_test.py
  capturar_fotos_laptop.py
  latas.py
  proceso.py

data/
  calibracion/
    calibracion_estereo.npz
    muestras_calibracion/

models/
  yolov8n.pt

dataset/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/

training/
  data.yaml
  data.yaml.template
  train_lata_negra.py

robot_control/
  esp32_serial.py
  enviar_comando_esp32.py

requirements_robot_ia.txt
README.md
tomar_fotos.py               # Script aislado recomendado para capturar dataset
```

## Instalacion rapida (Windows PowerShell)

1. Crear/activar entorno virtual (si no existe):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Instalar dependencias:

```powershell
pip install -r requirements_robot_ia.txt
```

## Flujo estereo recomendado

1. Capturar fotos para calibracion:

```powershell
python tools/capturar_fotos_laptop.py --check-board --cols 8 --rows 5
```

2. Calcular calibracion y guardar `calibracion_estereo.npz`:

```powershell
python tools/proceso.py
```

3. Ver mapa de profundidad:

```powershell
python apps/mapa_profundidad.py
```

4. Ajustar parametros SGBM de forma interactiva (tool opcional):

```powershell
python tools/latas.py
```

5. Ejecutar deteccion IA en tiempo real:

```powershell
python apps/deteccion_ia_tiempo_real.py
```

## Captura de dataset para IA

Para tomar fotos que luego se usaran en el entrenamiento, el script recomendado es el aislado `tomar_fotos.py`.

Motivo:
- Evita dependencias con el resto del proyecto.
- Usa el enfoque mas simple que resulto estable con tu camara.
- Solo hace tres cosas: abrir camara, mostrar vista combinada y guardar foto al presionar `S`.

Uso:

```powershell
python tomar_fotos.py
```

Comportamiento:
- Muestra solo una ventana con la imagen combinada completa.
- Guarda las fotos en `fotos/` junto al script.
- Teclas: `S` guardar, `Q` salir.

## Funciones por script

`apps/deteccion_ia_tiempo_real.py`
- Carga el modelo YOLO desde `models/yolov8n.pt`.
- Usa calibracion estereo si existe `data/calibracion/calibracion_estereo.npz`.
- Muestra deteccion en vivo sobre la vista izquierda.

`apps/mapa_profundidad.py`
- Carga calibracion estereo.
- Rectifica vistas izquierda/derecha.
- Calcula y muestra mapa de disparidad/profundidad.

`tools/capturar_fotos_laptop.py`
- Captura fotos manuales o automaticas.
- Puede validar tablero en ambas camaras (`--check-board`).
- Guarda en `data/calibracion/muestras_calibracion/` por defecto.
- Atajos: `S` guardar, `A` auto, `Q` salir.

`tomar_fotos.py`
- Script aislado para capturar dataset de entrenamiento.
- Muestra solo la imagen combinada completa.
- Guarda fotos limpias en `fotos/` sin depender del resto del proyecto.

`tools/proceso.py`
- Lee fotos de `data/calibracion/muestras_calibracion/`.
- Detecta esquinas de tablero y ejecuta calibracion estereo.
- Guarda parametros en `data/calibracion/calibracion_estereo.npz`.

`tools/camara_test.py`
- Captura basica de fotos estereo con guia central.

`tools/latas.py`
- Prueba de profundidad con trackbars para ajustar `numDisparities`, `blockSize` y `uniquenessRatio`.

`training/train_lata_negra.py`
- Entrenamiento YOLO con argumentos CLI (`--model`, `--epochs`, `--imgsz`, `--batch`, `--device`).

`robot_control/enviar_comando_esp32.py`
- Envia comandos seriales con presets (`stop`, `search`, `approach`, `grip_open`, `grip_close`, `custom`).

## Entrenamiento YOLO

1. Colocar imagenes en:
`dataset/images/train`, `dataset/images/val`, `dataset/images/test`

2. Colocar etiquetas YOLO en:
`dataset/labels/train`, `dataset/labels/val`, `dataset/labels/test`

3. Clase actual:
`0 = lata_negra`

4. Entrenar:

```powershell
python training/train_lata_negra.py --model yolov8s.pt --epochs 80 --imgsz 640 --batch 8 --device cpu
```

Si tienes GPU NVIDIA:

```powershell
python training/train_lata_negra.py --model yolov8s.pt --epochs 80 --imgsz 640 --batch 8 --device 0
```

Salida esperada:
`runs/detect/lata_negra_v1/weights/best.pt`

## Comandos ESP32

Parar robot:

```powershell
python robot_control/enviar_comando_esp32.py --port COM6 --preset stop
```

Busqueda (giro suave):

```powershell
python robot_control/enviar_comando_esp32.py --port COM6 --preset search --count 20 --hz 5
```

Aproximacion:

```powershell
python robot_control/enviar_comando_esp32.py --port COM6 --preset approach --count 10 --hz 10
```

Comando personalizado:

```powershell
python robot_control/enviar_comando_esp32.py --port COM6 --preset custom --mode approach --v 0.12 --w -0.10 --target-x 0.08 --target-z 1.40 --gripper open
```

Formato de paquete serial:
`{"mode":"approach","v":0.15,...,"seq":12}*AB\n`

## Notas practicas

- Ejecuta los comandos desde la raiz del proyecto.
- Si la camara no abre, prueba `--camera 1` en scripts de captura.
- Si el tablero no detecta, revisa `--cols` y `--rows` segun esquinas internas reales.
- El proyecto usa rutas robustas, por eso los scripts siguen funcionando aunque esten en `apps/` o `tools/`.
