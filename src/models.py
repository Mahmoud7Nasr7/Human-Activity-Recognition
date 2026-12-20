"""Independent model definitions for the HAR experiments."""
import torch
from torch import nn

class CNNBaseline(nn.Module):
    """Temporal Conv1D baseline; input [batch, time, channels]."""
    def __init__(self, num_classes=6, in_channels=9):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x.transpose(1, 2)))

class LSTMBaseline(nn.Module):
    """LSTM baseline over the 128-step sensor sequence."""
    def __init__(self, num_classes=6, input_size=9, hidden_size=96):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden_size, 64),
                                        nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(64, num_classes))

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.classifier(h_n[-1])

class CNNLSTM(nn.Module):
    """Proposed CNN feature extractor followed by a standard LSTM."""
    def __init__(self, num_classes=6, in_channels=9, hidden_size=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden_size, 64),
                                  nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        z = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        _, (h_n, _) = self.lstm(z)
        return self.head(h_n[-1])

class ImprovedCNNBiLSTM(nn.Module):
    """Improvement experiment: replace standard LSTM with bidirectional LSTM."""
    def __init__(self, num_classes=6, in_channels=9, hidden_size=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, hidden_size, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(hidden_size * 2, 64),
                                  nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, num_classes))

    def forward(self, x):
        z = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        _, (h_n, _) = self.lstm(z)
        representation = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.head(representation)

def build_model(name, num_classes=6):
    models = {
        "cnn": CNNBaseline,
        "lstm": LSTMBaseline,
        "cnn_lstm": CNNLSTM,
        "improved": ImprovedCNNBiLSTM,
    }
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(models)}")
    return models[name](num_classes=num_classes)
