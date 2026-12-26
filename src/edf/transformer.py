"""Encoder-only Transformer for direct one-hour-ahead load regression."""
import torch
from torch import nn


class TransformerForecast(nn.Module):
    def __init__(self, sequence_features, static_features, zones, context, width, heads,
                 layers, feedforward_size, dropout):
        super().__init__()
        self.zone = nn.Embedding(zones, 12)
        self.input_projection = nn.Linear(sequence_features, width)
        self.summary_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, context + 1, width))
        nn.init.normal_(self.position, std=.02)
        block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=feedforward_size, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, num_layers=layers, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        for layer in self.encoder.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            for projection in (layer.self_attn.out_proj, layer.linear1, layer.linear2):
                projection.reset_parameters()
        self.head = nn.Sequential(
            nn.Linear(width + static_features + 12, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def forward(self, history, grid_mask, static, zone_codes):
        batch = history.shape[0]
        tokens = torch.cat((self.summary_token.expand(batch, -1, -1), self.input_projection(history)), dim=1)
        summary_valid = torch.ones((batch, 1), dtype=torch.bool, device=history.device)
        valid = torch.cat((summary_valid, grid_mask), dim=1)
        encoded = self.encoder(
            tokens + self.position[:, :tokens.shape[1]], src_key_padding_mask=~valid,
        )
        return self.head(torch.cat((encoded[:, 0], static, self.zone(zone_codes)), dim=-1)).squeeze(-1)
