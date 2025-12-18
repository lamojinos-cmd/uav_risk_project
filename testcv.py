import os
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================
# НАСТРОЙКИ
# ==========================

# Источник видео:
#   0 - веб-камера
#    videos/city.mp4  файл
SOURCE = "videos/minsk.mp4"

# Пути к моделям
MODEL_SENTINEL = "models/sentinel2.pt"   # Sentinel2_LULC_YoloV8
MODEL_VISDRONE = "models/visDrone.pt"    # YoloV8-VisDrone
MODEL_AERIAL   = "models/aerial.pt"      # yolo_aerial_detection_

# Можно настройка моделей
USE_SENTINEL = True
USE_VISDRONE = True
USE_AERIAL   = True

# Обрабатывать не каждый кадр, а каждый N-й (ускоряет realtime)
DETECT_EVERY_N_FRAMES = 2  # 1 = каждый кадр


# ==========================
# КЛАССЫ МОДЕЛЕЙ
# ==========================

# Sentinel2_LULC: типы поверхности (примерный список)
LULC_CLASSES = [
    "building",        # 0
    "Built Area",   # 1
    "Trees",        # 2
    "Crops",        # 3
    "Bare Ground",  # 4
    "Snow",         # 5
    "Rangeland"     # 6
]

# VisDrone: люди, машины и т.п.
VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
    "others"
]

# Aerial detection: самолёты, машины, инфраструктура
AERIAL_CLASSES = [
    "airplane","ship","storage-tank","baseball-diamond","tennis-court",
    "basketball-court","ground-track-field","harbor","bridge",
    "large-vehicle","small-vehicle","helicopter","roundabout"
]

# ==========================
# БЕЗОПАСНОСТЬ
# ==========================

# Поверхность → категория безопасности
LULC_SAFETY = {
    "building": "DANGER",
    "Built Area": "DANGER",
    "Trees": "DANGER",
    "Crops": "SAFE",
    "Bare Ground": "SAFE",
    "Snow": "CAUTION",
    "Rangeland": "SAFE"
}

COLORS = {
    "SAFE":    (0, 255, 0),
    "CAUTION": (0, 255, 255),
    "DANGER":  (0, 0, 255)
}


# ==========================
# УТИЛИТЫ
# ==========================

def iou(boxA, boxB):
    """IoU двух боксов: box = (x1,y1,x2,y2)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea <= 0:
        return 0.0

    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return interArea / float(areaA + areaB - interArea + 1e-6)


def draw_filled_box(img, box, color, alpha=0.3):
    x1, y1, x2, y2 = map(int, box)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def put_label(img, text, box, color):
    x1, y1, x2, y2 = map(int, box)
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )
    y_top = max(0, y1 - th - baseline - 4)
    cv2.rectangle(img,
                  (x1, y_top),
                  (x1 + tw + 4, y1),
                  color, -1)
    cv2.putText(img, text, (x1 + 2, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def load_model(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Весы для {name} не найдены: {path}")
    print(f"[+] Загружаю {name} из {path}")
    model = YOLO(path)
    return model


# ==========================
# ЗАГРУЗКА МОДЕЛЕЙ
# ==========================

sentinel_model = load_model(MODEL_SENTINEL, "Sentinel2_LULC") if USE_SENTINEL else None
visdrone_model = load_model(MODEL_VISDRONE, "YoloV8-VisDrone") if USE_VISDRONE else None
aerial_model   = load_model(MODEL_AERIAL,   "Yolo Aerial Detection") if USE_AERIAL else None

# ==========================
# ВИДЕО
# ==========================

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Не удалось открыть источник видео: {SOURCE}")

cv2.namedWindow("Drone Landing Safety", cv2.WINDOW_NORMAL)

frame_idx = 0
last_lulc = []
last_danger_entities = []

print("[*] Старт. Нажми ESC для выхода.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    frame_disp = frame.copy()
    h, w = frame_disp.shape[:2]

    do_detect = (frame_idx % DETECT_EVERY_N_FRAMES == 0)

    lulc_detections = last_lulc
    danger_entities = last_danger_entities

    if do_detect:
        lulc_detections = []
        danger_entities = []

        # --------------------------
        # 1. Тип поверхности (Sentinel LULC)
        # --------------------------
        if sentinel_model is not None:
            try:
                results = sentinel_model(frame_disp, imgsz=640, conf=0.35, verbose=False)
                for res in results:
                    if not hasattr(res, "boxes") or res.boxes is None or len(res.boxes) == 0:
                        continue
                    for b in res.boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        conf = float(b.conf[0])
                        cls_id = int(b.cls[0])
                        if 0 <= cls_id < len(LULC_CLASSES):
                            cls_name = LULC_CLASSES[cls_id]
                        else:
                            cls_name = f"lulc_{cls_id}"
                        safety = LULC_SAFETY.get(cls_name, "CAUTION")
                        lulc_detections.append({
                            "bbox": (x1, y1, x2, y2),
                            "conf": conf,
                            "class_name": cls_name,
                            "safety": safety
                        })
            except Exception as e:
                print(f"[!] Ошибка Sentinel2_LULC: {e}")

        # --------------------------
        # 2. Опасные сущности (VisDrone)
        # --------------------------
        if visdrone_model is not None:
            try:
                results = visdrone_model(frame_disp, imgsz=640, conf=0.35, verbose=False)
                for res in results:
                    if not hasattr(res, "boxes") or res.boxes is None or len(res.boxes) == 0:
                        continue
                    for b in res.boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        conf = float(b.conf[0])
                        cls_id = int(b.cls[0])
                        if 0 <= cls_id < len(VISDRONE_CLASSES):
                            cls_name = VISDRONE_CLASSES[cls_id]
                        else:
                            cls_name = f"vis_{cls_id}"
                        danger_entities.append({
                            "bbox": (x1, y1, x2, y2),
                            "conf": conf,
                            "class_name": cls_name
                        })
            except Exception as e:
                print(f"[!] Ошибка VisDrone: {e}")

        # --------------------------
        # 3. Опасные сущности (Aerial Detection)
        # --------------------------
        if aerial_model is not None:
            try:
                results = aerial_model(frame_disp, imgsz=640, conf=0.35, verbose=False)
                for res in results:
                    if not hasattr(res, "boxes") or res.boxes is None or len(res.boxes) == 0:
                        continue
                    for b in res.boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        conf = float(b.conf[0])
                        cls_id = int(b.cls[0])
                        if 0 <= cls_id < len(AERIAL_CLASSES):
                            cls_name = AERIAL_CLASSES[cls_id]
                        else:
                            cls_name = f"aerial_{cls_id}"
                        danger_entities.append({
                            "bbox": (x1, y1, x2, y2),
                            "conf": conf,
                            "class_name": cls_name
                        })
            except Exception as e:
                print(f"[!] Ошибка Aerial: {e}")

        # --------------------------
        # 4. Обновляем безопасность зон с учётом препятствий
        # --------------------------
        for det in lulc_detections:
            base_safety = det["safety"]
            box_l = det["bbox"]
            max_i = 0.0
            for de in danger_entities:
                max_i = max(max_i, iou(box_l, de["bbox"]))

            if base_safety == "SAFE":
                if max_i > 0.3:
                    det["safety"] = "DANGER"
                elif max_i > 0.1:
                    det["safety"] = "CAUTION"
            elif base_safety == "CAUTION":
                if max_i > 0.3:
                    det["safety"] = "DANGER"

        last_lulc = lulc_detections
        last_danger_entities = danger_entities

    # --------------------------
    # 5. ЛУЧШАЯ зона посадки (самая большая SAFE)
    # --------------------------
    best_zone = None
    best_area = 0
    for det in lulc_detections:
        if det["safety"] != "SAFE":
            continue
        x1, y1, x2, y2 = det["bbox"]
        area = max(0, (x2 - x1) * (y2 - y1))
        if area > best_area:
            best_area = area
            best_zone = det

    # --------------------------
    # 6. Рисуем опасные сущности
    # --------------------------
    for de in danger_entities:
        x1, y1, x2, y2 = map(int, de["bbox"])
        cv2.rectangle(frame_disp, (x1, y1), (x2, y2), COLORS["DANGER"], 2)
        put_label(frame_disp, de["class_name"], de["bbox"], COLORS["DANGER"])

    # --------------------------
    # 7. Рисуем зоны поверхности
    # --------------------------
    for det in lulc_detections:
        box = det["bbox"]
        safety = det["safety"]
        cls_name = det["class_name"]
        conf = det["conf"]
        color = COLORS[safety]
        alpha = 0.25 if safety == "DANGER" else 0.35

        draw_filled_box(frame_disp, box, color, alpha)
        cv2.rectangle(
            frame_disp,
            (int(box[0]), int(box[1])),
            (int(box[2]), int(box[3])),
            color,
            2
        )
        put_label(frame_disp, f"{safety}: {cls_name} ({conf:.2f})", box, color)

    # --------------------------
    # 8. Выделяем лучшую зону посадки
    # --------------------------
    if best_zone is not None:
        x1, y1, x2, y2 = map(int, best_zone["bbox"])
        cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 255, 0), 3)
        put_label(frame_disp, "BEST LANDING ZONE", best_zone["bbox"], (0, 255, 0))

    cv2.putText(frame_disp, f"Frame: {frame_idx}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Drone Landing Safety", frame_disp)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
print("[*] Завершено.")
