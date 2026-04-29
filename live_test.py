import cv2
import torch
import mediapipe as mp
import numpy as np
from model import FinalFallModel

# Load model
torch.serialization.add_safe_globals([FinalFallModel])
model = torch.load("full_model.pt", map_location="cpu", weights_only=False)
model.eval()

# MediaPipe setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)  # change to 1 if needed

sequence_length = 10
frames_buffer = []
keypoints_buffer = []

def extract_keypoints(results):
    if results.pose_landmarks:
        kp = []
        for lm in results.pose_landmarks.landmark:
            kp.extend([lm.x, lm.y, lm.z])
        return kp
    else:
        return [0]*99

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224, 224))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = pose.process(rgb)
    kps = extract_keypoints(results)

    frames_buffer.append(img.transpose(2,0,1))  # CHW
    keypoints_buffer.append(kps)

    if len(frames_buffer) == sequence_length:
        frames_np = np.array(frames_buffer)
        kps_np = np.array(keypoints_buffer)

        frames_tensor = torch.tensor(frames_np).unsqueeze(0).float()
        kps_tensor = torch.tensor(kps_np).unsqueeze(0).float()

        with torch.no_grad():
            out = model(frames_tensor, kps_tensor).item()

        label = "FALL" if out > 0.5 else "NORMAL"

        cv2.putText(frame, f"{label} ({out:.2f})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,0,255), 2)

        frames_buffer.pop(0)
        keypoints_buffer.pop(0)

    cv2.imshow("Fall Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()