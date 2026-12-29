import torch
import torch.nn as nn


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, num_layers=4,
                 dim_feedforward=1024, dropout=0.1, max_seq_len=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, target_ids, memory, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        batch, length = target_ids.shape
        positions = torch.arange(length, device=target_ids.device).unsqueeze(0).expand(batch, -1)
        x = self.token_embedding(target_ids) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(length, length, device=target_ids.device, dtype=torch.bool),
            diagonal=1
        )
        out = self.decoder(
            tgt=x, memory=memory, tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        return self.norm(out)
