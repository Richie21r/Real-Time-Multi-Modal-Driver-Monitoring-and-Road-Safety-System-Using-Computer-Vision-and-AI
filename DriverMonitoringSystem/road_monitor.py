from ultralytics import YOLO
import cv2

class RoadMonitor:
    def __init__(self, model_path='yolov8n.pt', conf=0.4):
        self.model = YOLO(model_path)
        self.conf = conf

    def process(self, frame):
        results = self.model.predict(frame, imgsz=640, conf=self.conf, verbose=False)
        r = results[0]
        detections = []
        annotated = frame.copy()

        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            x1, y1, x2, y2 = [int(x) for x in box]
            cls_id = int(cls)
            conf_score = float(conf)
            label = self.model.names[cls_id]
            detections.append({'label': label, 'conf': conf_score, 'box': (x1, y1, x2, y2)})

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(annotated, f"{label} {conf_score:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        return {'detections': detections, 'annotated': annotated}
