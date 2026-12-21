"""The small LSTM and its input windows, shared by training and prediction."""
import numpy as np
import torch
from torch import nn

SEQ = 48      # the model reads the last 48 hours


class PriceLSTM(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


def windows(x, rows):
    """Stack the SEQ hours ending at each row. Rows without a full window are dropped."""
    rows = rows[rows >= SEQ - 1]
    if not len(rows):
        return np.empty((0, SEQ, x.shape[1]), dtype="float32"), rows
    w = np.lib.stride_tricks.sliding_window_view(x, SEQ, axis=0)[rows - SEQ + 1].transpose(0, 2, 1)
    ok = ~np.isnan(w).any(axis=(1, 2))
    return w[ok].astype("float32"), rows[ok]


def softmax_predict(model, w):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.softmax(model(torch.from_numpy(w[i:i + 4096])), 1).numpy()
                               for i in range(0, len(w), 4096)]) if len(w) else np.empty((0, 3))
