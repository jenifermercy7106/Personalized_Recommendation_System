"""
lstm_attention.py
------------------
Day 4 Deliverable: LSTM + simple additive attention for demand forecasting.
Requires: torch (pip install torch)
"""
import torch
import torch.nn as nn


class AttentionLSTM(nn.Module):
    def __init__(self, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.attn = nn.Linear(hidden_size, 1)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attn(out), dim=1)
        context = (out * attn_weights).sum(dim=1)
        return self.fc(context)
