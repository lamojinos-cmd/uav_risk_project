import cv2
import numpy as np
from ultralytics import YOLO

# ============================
# 0. Пути к моделям и видео
# ============================

COCO_MODEL_PATH = "yolov8n.pt"          # COCO-модель (люди, машины ...)
CITYSCAPES_MODEL_PATH = "cityscapes_best.pt"  # модель по городским классам (Cityscapes)

VIDEO_SOURCE = "minsk.mp4"             # либо 0 для веб-камеры
# VIDEO_SOURCE = 0

# Пороги уверенности (важно для борьбы с "галлюцинациями")
COCO_CONF_THRES = 0.5
CITYSCAPES_CONF_THRES = 0.6

# Ограничиваем список классов, которые берём из Cityscapes-модели
ALLOWED_CITY_CLASSES = {
    "road", "sidewalk", "building", "vegetation",
    "terrain", "tree", "wall", "fence"
}


# ============================
# 1. Категории риска
# ============================

CRITICAL_OBJECT_CLASSES = {
    # COCO / Cityscapes
    "person",
    "bicycle",
    "car",
    "motorbike",
    "motorcycle",
    "bus",
    "truck",
    "train",
    "boat",
    "rider",
}

STRUCTURE_CLASSES = {
    "building",
    "wall",
    "fence",
    "bridge",
}

VEGETATION_CLASSES = {
    "vegetation",
    "tree",
    "terrain",
}

ROADLIKE_CLASSES = {
    "road",
    "sidewalk",
}

RISK_WEIGHTS = {
    "CRITICAL_OBJECT": 3.0,
    "STRUCTURE": 2.0,
    "VEGETATION": 2.0,
    "ROADLIKE": 2.5,
    "OTHER": 0.5,
    "NONE": 0.0,
}


def get_risk_weight(class_name: str) -> float:
    cn = class_name.lower()
    if cn in CRITICAL_OBJECT_CLASSES:
        return RISK_WEIGHTS["CRITICAL_OBJECT"]
    if cn in STRUCTURE_CLASSES:
        return RISK_WEIGHTS["STRUCTURE"]
    if cn in VEGETATION_CLASSES:
        return RISK_WEIGHTS["VEGETATION"]
    if cn in ROADLIKE_CLASSES:
        return RISK_WEIGHTS["ROADLIKE"]
    return RISK_WEIGHTS["OTHER"]


# Для посадки

HIGH_DANGER_LANDING = {
    "road",
    "sidewalk",
    "person",
    "rider",
    "bicycle",
    "car",
    "motorbike",
    "motorcycle",
    "bus",
    "truck",
    "train",
    "boat",
}

MEDIUM_DANGER_LANDING = {
    "building",
    "bridge",
    "wall",
    "fence",
    "vegetation",
    "tree",
    "terrain",
}


# ============================
# 2. Карта риска (heatmap)
# ============================

def build_risk_map(detections, frame_shape, grid_w=32, grid_h=18):
    h, w = frame_shape[:2]
    risk_map = np.zeros((grid_h, grid_w), dtype=np.float32)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        risk_weight = det["risk_weight"]
        if risk_weight <= 0:
            continue

        x1_n = max(0.0, min(1.0, x1 / w))
        x2_n = max(0.0, min(1.0, x2 / w))
        y1_n = max(0.0, min(1.0, y1 / h))
        y2_n = max(0.0, min(1.0, y2 / h))

        gx1 = int(x1_n * grid_w)
        gx2 = int(x2_n * grid_w)
        gy1 = int(y1_n * grid_h)
        gy2 = int(y2_n * grid_h)

        gx1 = max(0, min(grid_w - 1, gx1))
        gx2 = max(0, min(grid_w - 1, gx2))
        gy1 = max(0, min(grid_h - 1, gy1))
        gy2 = max(0, min(grid_h - 1, gy2))

        for gy in range(gy1, gy2 + 1):
            for gx in range(gx1, gx2 + 1):
                risk_map[gy, gx] += risk_weight

    max_val = risk_map.max()
    if max_val > 0:
        risk_map = risk_map / max_val

    return risk_map


# ============================
# 3. Edge density (сложность сцены)
# ============================

def compute_edge_density(frame, roi=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if roi is not None:
        x1, y1, x2, y2 = roi
        gray = gray[y1:y2, x1:x2]

    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray_blur, 50, 150)

    edge_pixels = np.count_nonzero(edges)
    total_pixels = edges.size
    density = edge_pixels / max(1, total_pixels)
    density = min(1.0, density * 5.0)

    return density


# ============================
# 4. Анализ коридора пролёта
# ============================

def analyze_flight_corridor(risk_map, edge_density, corridor_width_frac=0.3):
    grid_h, grid_w = risk_map.shape

    corridor_half = int(grid_w * corridor_width_frac / 2)
    center = grid_w // 2
    gx1 = max(0, center - corridor_half)
    gx2 = min(grid_w - 1, center + corridor_half)

    corridor = risk_map[:, gx1:gx2 + 1]
    mean_risk = float(corridor.mean())

    if mean_risk < 0.15:
        base = "LOW"
    elif mean_risk < 0.4:
        base = "MEDIUM"
    else:
        base = "HIGH"

    if base == "LOW":
        if edge_density > 0.12:
            base = "MEDIUM"
        if edge_density > 0.25:
            base = "HIGH"

    return base


# ============================
# 5. Анализ зоны посадки
# ============================

def analyze_landing_zone(risk_map, detections, frame_shape,
                         zone_height_frac=0.3, danger_threshold=0.5):
    h, w = frame_shape[:2]
    grid_h, grid_w = risk_map.shape

    zone_start_idx = int(grid_h * (1.0 - zone_height_frac))
    zone_map = risk_map[zone_start_idx:, :]

    mean_risk = float(zone_map.mean())
    high_risk_cells = (zone_map > danger_threshold).sum()
    total_cells = zone_map.size
    frac_high = high_risk_cells / max(1, total_cells)

    zone_y_min = int(h * (1.0 - zone_height_frac))

    high_surface_hits = 0
    med_surface_hits = 0

    for det in detections:
        cls = det["class_name"].lower()
        x1, y1, x2, y2 = det["bbox"]
        if y2 >= zone_y_min:
            if cls in HIGH_DANGER_LANDING:
                high_surface_hits += 1
            elif cls in MEDIUM_DANGER_LANDING:
                med_surface_hits += 1

    if high_surface_hits > 0:
        surface_factor = "HIGH"
    elif med_surface_hits > 0:
        surface_factor = "MEDIUM"
    else:
        surface_factor = "LOW"

    if surface_factor == "HIGH":
        return "UNSAFE"

    if surface_factor == "MEDIUM":
        if frac_high > 0.1 or mean_risk > 0.3:
            return "UNSAFE"
        else:
            return "CAUTION"

    if frac_high < 0.05 and mean_risk < 0.2:
        return "SAFE"
    elif frac_high < 0.2 and mean_risk < 0.4:
        return "CAUTION"
    else:
        return "UNSAFE"


# ============================
# 6. Наложение heatmap
# ============================

def overlay_risk_heatmap(frame, risk_map, alpha=0.5):
    h, w = frame.shape[:2]
    grid_h, grid_w = risk_map.shape

    risk_resized = cv2.resize(risk_map, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_gray = (risk_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(heatmap_color, alpha, frame, 1 - alpha, 0)

    return blended


# ============================
# 7. Основной цикл
# ============================

def main():
    model_coco = YOLO(COCO_MODEL_PATH)
    model_city = YOLO(CITYSCAPES_MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Не удалось открыть источник видео:", VIDEO_SOURCE)
        return

    TARGET_WIDTH = 960

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Кадр не получен, выходим.")
            break

        h, w = frame.shape[:2]
        if TARGET_WIDTH is not None and w > TARGET_WIDTH:
            scale = TARGET_WIDTH / w
            frame = cv2.resize(frame, (TARGET_WIDTH, int(h * scale)))
            h, w = frame.shape[:2]

        annotated_frame = frame.copy()
        detections = []

        # ---------- COCO ----------
        results_coco = model_coco(annotated_frame, verbose=False)

        for r in results_coco:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue

            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()

            for (cls_id, conf, box) in zip(class_ids, confidences, xyxy):
                if conf < COCO_CONF_THRES:
                    continue

                x1, y1, x2, y2 = box.astype(int)
                class_name = r.names[int(cls_id)]
                cls_lower = class_name.lower()
                risk_weight = get_risk_weight(cls_lower)

                detections.append({
                    "class_name": cls_lower,
                    "bbox": (x1, y1, x2, y2),
                    "risk_weight": risk_weight,
                    "conf": float(conf),
                })

                if cls_lower in CRITICAL_OBJECT_CLASSES:
                    color = (0, 0, 255)
                elif cls_lower in ROADLIKE_CLASSES:
                    color = (0, 165, 255)
                elif cls_lower in VEGETATION_CLASSES:
                    color = (0, 255, 255)
                elif cls_lower in STRUCTURE_CLASSES:
                    color = (255, 0, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {conf:.2f}"
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        # ---------- Cityscapes ----------
        results_city = model_city(annotated_frame, verbose=False)

        for r in results_city:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue

            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()

            for (cls_id, conf, box) in zip(class_ids, confidences, xyxy):
                if conf < CITYSCAPES_CONF_THRES:
                    continue

                class_name = r.names[int(cls_id)]
                cls_lower = class_name.lower()

                # игнорируем все странные классы, кроме нужных
                if cls_lower not in ALLOWED_CITY_CLASSES:
                    continue

                x1, y1, x2, y2 = box.astype(int)
                risk_weight = get_risk_weight(cls_lower)

                detections.append({
                    "class_name": cls_lower,
                    "bbox": (x1, y1, x2, y2),
                    "risk_weight": risk_weight,
                    "conf": float(conf),
                })

                if cls_lower in ROADLIKE_CLASSES:
                    color = (0, 140, 255)
                elif cls_lower in STRUCTURE_CLASSES:
                    color = (255, 0, 255)
                elif cls_lower in VEGETATION_CLASSES:
                    color = (0, 255, 255)
                elif cls_lower in CRITICAL_OBJECT_CLASSES:
                    color = (0, 0, 255)
                else:
                    color = (200, 200, 200)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {conf:.2f}"
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        # ---------- Карта риска и анализ ----------
        risk_map = build_risk_map(detections, annotated_frame.shape, grid_w=32, grid_h=18)

        corridor_width_frac = 0.3
        corridor_half_px = int(w * corridor_width_frac / 2)
        center_x = w // 2
        cx1 = max(0, center_x - corridor_half_px)
        cx2 = min(w - 1, center_x + corridor_half_px)

        edge_density = compute_edge_density(annotated_frame, roi=(cx1, 0, cx2, h))

        flight_risk = analyze_flight_corridor(risk_map, edge_density, corridor_width_frac=corridor_width_frac)
        landing_risk = analyze_landing_zone(risk_map, detections, annotated_frame.shape)

        vis_frame = overlay_risk_heatmap(annotated_frame, risk_map, alpha=0.4)

        cv2.line(vis_frame, (cx1, 0), (cx1, h), (255, 255, 255), 1)
        cv2.line(vis_frame, (cx2, 0), (cx2, h), (255, 255, 255), 1)

        cv2.putText(
            vis_frame,
            f"Flight risk: {flight_risk}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis_frame,
            f"Landing: {landing_risk}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis_frame,
            f"Edge density: {edge_density:.3f}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("UAV Urban Multi-Model Risk Assessment v2", vis_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
