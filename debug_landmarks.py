import mediapipe as mp
import cv2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print("Press SPACE to capture. Q to quit.")

with FaceLandmarker.create_from_options(options) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, "SPACE=capture Q=quit", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,150), 2)
        cv2.imshow("debug", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            h, w = frame.shape[:2]
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res  = detector.detect(img)
            if not res.face_landmarks:
                print("No face detected")
                continue
            lms = res.face_landmarks[0]
            print("\n── LEFT BROW (46-70) ──")
            for i in range(46, 71):
                p = lms[i]
                print(f"  {i}: x={p.x:.3f}  y={p.y:.3f}")
            print("\n── RIGHT BROW (276-300) ──")
            for i in range(276, 301):
                p = lms[i]
                print(f"  {i}: x={p.x:.3f}  y={p.y:.3f}")
            print("\n── JAW ──")
            for i in [234,227,137,177,215,172,136,150,149,176,152,400,378,379,365,397,435,454]:
                p = lms[i]
                print(f"  {i}: x={p.x:.3f}  y={p.y:.3f}")
            print("\nDone! Paste this to Claude.")

        if key in (ord('q'), 27):
            break

cap.release()
cv2.destroyAllWindows()