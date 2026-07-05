import cv2
import mediapipe as mp
from utils import eye_aspect_ratio, mouth_aspect_ratio, Smoother

mp_face_mesh = mp.solutions.face_mesh

class DriverMonitor:
    def __init__(self, ear_thresh=0.21, ear_consec_frames=15, mar_thresh=0.6):
        self.ear_thresh = ear_thresh
        self.ear_consec_frames = ear_consec_frames
        self.mar_thresh = mar_thresh
        self.counter = 0
        self.smoother_ear = Smoother(5)
        self.smoother_mar = Smoother(5)
        self.face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                               refine_landmarks=True, min_detection_confidence=0.5,
                                               min_tracking_confidence=0.5)

    def process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        status = {'drowsy': False, 'yawn': False, 'gaze': 'center', 'annotated': frame}

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0]
            pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]

            LEFT_EYE = [33, 160, 158, 133, 153, 144]
            RIGHT_EYE = [362, 385, 387, 263, 373, 380]
            MOUTH = [78, 308, 13, 14, 17, 0, 78, 308]

            left = [pts[i] for i in LEFT_EYE]
            right = [pts[i] for i in RIGHT_EYE]
            mouth = [pts[i] for i in MOUTH]

            ear_l = eye_aspect_ratio(left)
            ear_r = eye_aspect_ratio(right)
            ear = (ear_l + ear_r) / 2.0
            mar = mouth_aspect_ratio(mouth)

            self.smoother_ear.add(ear)
            self.smoother_mar.add(mar)
            ear_s = self.smoother_ear.mean()
            mar_s = self.smoother_mar.mean()

            if ear_s < self.ear_thresh:
                self.counter += 1
                if self.counter >= self.ear_consec_frames:
                    status['drowsy'] = True
            else:
                self.counter = 0

            if mar_s > self.mar_thresh:
                status['yawn'] = True

            # Simple gaze estimation
            nose = pts[1]
            left_cheek = pts[234]
            right_cheek = pts[454]
            if nose[0] < (left_cheek[0] + right_cheek[0]) / 2 - 15:
                status['gaze'] = 'left'
            elif nose[0] > (left_cheek[0] + right_cheek[0]) / 2 + 15:
                status['gaze'] = 'right'

            status['annotated'] = frame

        return status
