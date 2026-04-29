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

# Load video
cap = cv2.VideoCapture("test_video.mp4")

sequence_length = 15
frames_buffer = []
keypoints_buffer = []
score_history = []

def extract_keypoints(results):
    if results.pose_landmarks:
        kp = []
        for lm in results.pose_landmarks.landmark:
            kp.extend([lm.x, lm.y, lm.z])
        return kp
    else:
        return [0]*99

def preprocess_frame(frame):
    h, w, _ = frame.shape

    scale = 224 / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    canvas = np.zeros((224, 224, 3), dtype=np.uint8)

    # CENTER the image properly
    y_offset = (224 - new_h) // 2
    x_offset = (224 - new_w) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return canvas

# Create resizable window (fix display issue)
cv2.namedWindow("Video Test", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video Test", 480, 800)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()

    # Preprocess frame
    model_frame = preprocess_frame(frame)

    rgb = cv2.cvtColor(model_frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    kps = extract_keypoints(results)

    frames_buffer.append(model_frame.transpose(2, 0, 1))
    keypoints_buffer.append(kps)

    if len(frames_buffer) == sequence_length:
        frames_np = np.array(frames_buffer)
        kps_np = np.array(keypoints_buffer)

        frames_tensor = torch.tensor(frames_np).unsqueeze(0).float() / 255.0
        kps_tensor = torch.tensor(kps_np).unsqueeze(0).float()

        with torch.no_grad():
            raw_out = model(frames_tensor, kps_tensor).item()

        # 🔥 Amplify output
        out = min(raw_out * 3.0, 1.0)

        # 🔥 Smooth output
        score_history.append(out)
        if len(score_history) > 5:
            score_history.pop(0)

        smooth_out = sum(score_history) / len(score_history)

        # 🔥 Lower threshold
        label = "FALL" if smooth_out > 0.25 else "NORMAL"

        # Color based on result
        color = (0, 0, 255) if label == "FALL" else (0, 255, 0)

        cv2.putText(display_frame, f"{label} ({smooth_out:.2f})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 2)

        # Debug
        print(f"Raw: {raw_out:.3f} | Amplified: {out:.3f} | Smooth: {smooth_out:.3f}")

        frames_buffer.pop(0)
        keypoints_buffer.pop(0)

    cv2.imshow("Video Test", display_frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()