"""LSTM baseline: 2-layer LSTM, final hidden state of the top layer -> dropout -> linear."""
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(self, n_channels=6, n_classes=4, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden, num_layers=layers, batch_first=True, dropout=0.3)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):  # x: (batch, time, channels)
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))
