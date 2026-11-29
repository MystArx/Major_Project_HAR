from .cnn1d import CNN1D
from .lstm import LSTMClassifier


def build_model(name, n_classes, n_channels=6):
    if name == "cnn":
        return CNN1D(n_channels, n_classes)
    if name == "lstm":
        return LSTMClassifier(n_channels, n_classes)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
