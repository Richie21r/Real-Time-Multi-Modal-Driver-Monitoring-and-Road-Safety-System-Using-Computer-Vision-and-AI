import cv2
import argparse
import sys
from driver_monitor import DriverMonitor
from road_monitor import RoadMonitor
from alerts import AlertSystem

# Command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument('--driver_cam', type=int, default=0)
parser.add_argument('--road_cam', type=int, default=1)
parser.add_argument('--model', type=str, default='yolov8n.pt')
args = parser.parse_args([])  # Use [] if running inside VS 2022 (not terminal)             

# Initialize modules
driver = DriverMonitor()
road = RoadMonitor(model_path=args.model)
alert = AlertSystem(sound_file=None)  

# Capture cameras
cap_driver = cv2.VideoCapture(args.driver_cam)
cap_road = cv2.VideoCapture(args.road_cam)

if not cap_driver.isOpened():
    print("Error: Driver camera not opened.")
    sys.exit(1)
if not cap_road.isOpened():
    print("Error: Road camera not opened.")
    sys.exit(1)

try:
    while True:
        ret_d, frame_d = cap_driver.read()
        ret_r, frame_r = cap_road.read()
        
        if not ret_d or not ret_r:
            print("Error: Lost connection to one or both cameras.")
            break

        dstat = driver.process(frame_d)
        rstat = road.process(frame_r)

        alert_flag = False
        messages = []

        # Driver monitoring alerts
        if dstat.get('drowsy'):
            alert_flag = True
            messages.append('DROWSY')
        elif dstat.get('yawn'):
            alert_flag = True
            messages.append('YAWNING')
        elif dstat.get('gaze') and dstat.get('gaze') != 'center':
            alert_flag = True
            messages.append(f'Distracted: gaze {dstat.get("gaze")}')

        # Road hazards
        for det in rstat.get('detections', []):
            if det['label'] in ('person', 'bicycle', 'car', 'truck') and det['conf'] > 0.5:
                alert_flag = True
                messages.append('ROAD HAZARD: ' + det['label'])
                break

        # Combine views setup
        frame_d_annotated = dstat['annotated']
        frame_r_annotated = rstat['annotated']
        
        # Guard against dimension mismatch for hconcat
        h1, w1 = frame_d_annotated.shape[:2]
        h2, w2 = frame_r_annotated.shape[:2]
        if h1 != h2:
            # Resize road view to match driver view height
            new_w2 = int(w2 * (h1 / h2))
            frame_r_annotated = cv2.resize(frame_r_annotated, (new_w2, h1))

        combined = cv2.hconcat([frame_d_annotated, frame_r_annotated])
        
        if alert_flag:
            alert.alert_once()
            
            # Print potentially multiple alerts on new lines
            for i, msg in enumerate(messages):
                y_offset = 50 + (i * 45)
                cv2.putText(combined, msg, (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.imshow('Driver | Road', combined)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
except KeyboardInterrupt:
    print("Application stopped by user.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
finally:
    # Ensure hardware and window resources are released 
    cap_driver.release()
    cap_road.release()
    cv2.destroyAllWindows()

    cv2.putText(annotated, f"{label} {conf_score:.2f}", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
