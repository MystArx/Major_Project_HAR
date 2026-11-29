"""1D-CNN baseline. Run `python -m src.models.cnn1d` to print parameter counts of both models."""
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, n_channels=6, n_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):  # x: (batch, time, channels)
        return self.head(self.features(x.transpose(1, 2)))


if __name__ == "__main__":
    from src.models import build_model, count_params
    expected = {"cnn": 144324, "lstm": 202244}
    for m in ["cnn", "lstm"]:
        n = count_params(build_model(m, 4))
        print(f"{m}: {n:,} parameters (expected {expected[m]:,}) -> {'MATCH' if n == expected[m] else 'MISMATCH'}")
