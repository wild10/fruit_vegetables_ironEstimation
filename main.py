import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry
from ultralytics import YOLO

COIN_DIAMETER_MM = 25.5  # 1 sol peruano

# Loading the SAM after yolo
sam = sam_model_registry["vit_b"](
    checkpoint="models/sam_vit_b.pth"
)

sam.to("cuda")

predictor  = SamPredictor(sam)

# segmentation function
def segment_object(image_bgr, bbox, predictor):
    # use the prediction of segmentation.
    predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

    x1, y1, x2, y2 = bbox 
    # Compute the center of bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2 

    input_point = np.array([[cx, cy]])
    input_label = np.array([1]) # 1 = foreground.

    mask, scores, logits =predictor.predict(
        point_coords = input_point,
        point_labels = input_label,
        multimask_output = False
    )

    mask = mask[0]
    return mask 

#  feature extraction
def extract_features(mask, scale_mm_per_px=None):
    mask_uint8 = (mask * 255).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)

    area_px = cv2.contourArea(cnt)
    perimeter_px = cv2.arcLength(cnt, True)

    features = {
        "area_px": area_px,
        "perimeter_px": perimeter_px,
    }

    if scale_mm_per_px:
        area_mm2 = area_px * (scale_mm_per_px ** 2)
        perimeter_mm = perimeter_px * scale_mm_per_px

        features["area_mm2"] = area_mm2
        features["perimeter_mm"] = perimeter_mm

    return features

def detect_coin(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=100,
        param1=50,
        param2=30,
        minRadius=30,
        maxRadius=120
    )
    
    if circles is None:
        return None, None
    
    circles = np.round(circles[0]).astype(int)
    x, y, r = circles[0]  # el más prominente
    scale = COIN_DIAMETER_MM / (2 * r)  # mm por píxel
    return (x, y, r), scale


def detect_food(image_bgr, model):
    results = model(image_bgr)[0]
    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label_id = int(box.cls[0])
        conf = float(box.conf[0])
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "label_id": label_id,
            "conf": conf,
            "label_name": model.names[label_id]
        })
    return detections


# ── Main ──────────────────────────────────────────────────────────────────────

# Loading the Model
model = YOLO("models/yolov12n.pt")
image = cv2.imread("huevo-moneda.png")
image = cv2.imread("dataset/egg-coin.jpg")

# detect the 1 sol Coin.
coin, scale = detect_coin(image)
foods = detect_food(image, model)

if coin:
    x, y, r = coin
    print(f"Moneda: centro=({x},{y}) radio={r}px  scale={scale:.4f} mm/px")
    cv2.circle(image, (x, y), r, (0, 255, 0), 2)
else:
    print("Moneda no detectada")

for f in foods:
    print(f"Alimento: {f['label_name']} conf={f['conf']:.2f} bbox={f['bbox']}")
    x1,y1,x2,y2 = f['bbox']
    cv2.rectangle(image, (x1,y1), (x2,y2), (255,0,0), 2)

    # segmentation
    bbox = f['bbox']
    # It gets the mask 
    mask = segment_object(image, bbox, predictor)

    features = extract_features(mask, scale)
    print(features)

    # visualize mask
    image[mask] = (
        image[mask] *0.5 + np.array([0,255,0])*0.5
    ).astype(np.uint8)


cv2.imwrite("resultado.jpg", image)

