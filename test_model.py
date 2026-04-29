import torch
from model import FinalFallModel

torch.serialization.add_safe_globals([FinalFallModel])

model = torch.load("full_model.pt", map_location="cpu", weights_only=False)
model.eval()

# Dummy input (IMPORTANT)
B, S = 1, 10   # batch = 1, sequence = 10 frames
frames = torch.randn(B, S, 3, 224, 224)   # adjust if needed
keypoints = torch.randn(B, S, 99)

output = model(frames, keypoints)

print("Prediction:", output)