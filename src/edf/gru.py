"""Unidirectional recurrent encoder for one-hour-ahead load regression."""
import torch
from torch import nn


class GRUForecast(nn.Module):
    def __init__(self, sequence_features, static_features, zones, width, layers, dropout):
        super().__init__()
        self.zone = nn.Embedding(zones, 12)
        self.gru = nn.GRU(sequence_features, width, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(
            nn.Linear(width + static_features + 12, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def forward(self, history, grid_mask, static, zone_codes):
        _, hidden = self.gru(history * grid_mask[..., None])
        return self.head(torch.cat((hidden[-1], static, self.zone(zone_codes)), dim=-1)).squeeze(-1)
