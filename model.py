import torch
import torch.nn as nn

class FinalFallModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.rgb_cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((16, 16))  # 🔥 MUST be here
        )

        self.keypoint_fc = nn.Sequential(
            nn.Linear(99, 128)
        )

        self.lstm = nn.LSTM(
            input_size=32896,
            hidden_size=256,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, frames, keypoints):
        B, S, C, H, W = frames.shape

        frames = frames.view(B * S, C, H, W)
        feats = self.rgb_cnn(frames)

        feats = feats.view(B, S, -1)

        kp = keypoints.view(B * S, -1)
        kp_feats = self.keypoint_fc(kp).view(B, S, -1)

        combined = torch.cat([feats, kp_feats], dim=2)

        lstm_out, _ = self.lstm(combined)

        out = self.fc(lstm_out[:, -1, :])
        return out.view(-1)