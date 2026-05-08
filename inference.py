import os

import cv2
import numpy as np
from ultralytics import YOLO

# Cargar el modelo YOLOv8 entrenado
model = YOLO('yolov12n.pt')


dir_path = "dataset"
output_dir_path = "runs/output/"

if not os.path.exists(output_dir_path):
    os.makedirs(output_dir_path)
    print(f"Folder {output_dir_path} creado")

# image_name = 'huevo-moneda.png'

image_name = "egg-coin.jpg"
# image_name = 'detecciones.jpg'
image_path = os.path.join(dir_path, image_name)
image = cv2.imread(image_path)
height, width, channels = image.shape

# Inferencia
results = model(image)
colors = np.random.randint(0, 255, size=(80, 3), dtype='uint8')

# Procesar las detecciones
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        confidence = box.conf[0]
        class_name = model.names[class_id]
        label = f"{class_name}: {confidence:.2f}"

        # Dibujar caja
        color = colors[class_id].tolist()
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=10)

        # Centro del bounding box
        center_x = x1 + (x2 - x1) // 2
        center_y = y1 + (y2 - y1) // 2

        # Tamaño dinámico del texto
        box_width = x2 - x1
        font_scale = max(0.5, min(2, box_width / 300))
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 4

        # Medir tamaño del texto
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # Posición del texto centrado
        text_x = center_x - text_width // 2
        text_y = center_y + text_height // 2

        # Color de fondo oscuro (para mejor contraste)
        background_color = tuple(int(c * 0.5) for c in color)  # 50% más oscuro

        # Dibujar fondo del texto
        cv2.rectangle(image, 
                      (text_x - 10, text_y - text_height - 10), 
                      (text_x + text_width + 10, text_y + 10), 
                      background_color, 
                      cv2.FILLED)

        # Dibujar texto en blanco
        cv2.putText(image, label, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)

# Guardar imagen
out_image_path = os.path.join(output_dir_path, 'OUT_' + os.path.basename(image_path))
cv2.imwrite(out_image_path, image)

# Mostrar imagen redimensionada
output_size = (800, 600)
resized_image = cv2.resize(image, output_size)
cv2.imshow('Detecciones', resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
