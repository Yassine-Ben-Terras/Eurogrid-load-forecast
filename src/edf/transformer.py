"""Encoder-only Transformer for direct one-hour-ahead load regression."""
import torch
from torch import nn


class TransformerForecast(nn.Module):
    def __init__(self, sequence_features, static_features, zones, context, width, heads,
                 layers, feedforward_size, dropout, token_hours=1, attention_dropout=None):
        super().__init__()
        if token_hours < 1 or context % token_hours:
            raise ValueError("Attention token length must divide the historical context")
        self.token_hours = token_hours
        self.zone = nn.Embedding(zones, 12)
        self.input_projection = nn.Linear(token_hours * (sequence_features + 1), width)
        self.summary_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, context // token_hours + 1, width))
        nn.init.normal_(self.position, std=.02)
        block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=feedforward_size, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, num_layers=layers, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        for layer in self.encoder.layers:
            if attention_dropout is not None:
                layer.self_attn.dropout = attention_dropout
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
        batch, hours, features = history.shape
        groups = hours // self.token_hours
        flags = grid_mask[..., None]
        hourly_inputs = torch.cat((torch.where(flags, history, 0), flags.to(history.dtype)), dim=-1)
        packed = hourly_inputs.reshape(batch, groups, self.token_hours * (features + 1))
        tokens = torch.cat((self.summary_token.expand(batch, -1, -1), self.input_projection(packed)), dim=1)
        summary_valid = torch.ones((batch, 1), dtype=torch.bool, device=history.device)
        group_valid = grid_mask.reshape(batch, groups, self.token_hours).any(dim=-1)
        valid = torch.cat((summary_valid, group_valid), dim=1)
        encoded = self.encoder(
            tokens + self.position[:, :tokens.shape[1]], src_key_padding_mask=~valid,
        )
        return self.head(torch.cat((encoded[:, 0], static, self.zone(zone_codes)), dim=-1)).squeeze(-1)
