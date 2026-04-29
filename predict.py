import torch
from model import FinalFallModel

torch.serialization.add_safe_globals([FinalFallModel])

model = torch.load("full_model.pt", map_location="cpu", weights_only=False)
model.eval()

def predict(frames, keypoints):
    with torch.no_grad():
        output = model(frames, keypoints)
        return output.item()

# Example test
B, S = 1, 10
frames = torch.randn(B, S, 3, 224, 224)
keypoints = torch.randn(B, S, 99)

result = predict(frames, keypoints)

if result > 0.5:
    print("Fall detected 🚨")
else:
    print("No fall ✅")