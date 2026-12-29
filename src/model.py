import torch.nn as nn
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder


class EncoderDecoderTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, num_encoder_layers=4,
                 num_decoder_layers=4, dim_feedforward=1024, dropout=0.1,
                 max_seq_len=256):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size, d_model, n_heads, num_encoder_layers,
            dim_feedforward, dropout, max_seq_len
        )
        self.decoder = TransformerDecoder(
            vocab_size, d_model, n_heads, num_decoder_layers,
            dim_feedforward, dropout, max_seq_len
        )
        self.output_projection = nn.Linear(d_model, vocab_size)

    def forward(self, source_ids, target_ids, src_key_padding_mask=None,
                tgt_key_padding_mask=None):
        memory = self.encoder(source_ids, src_key_padding_mask)
        hidden = self.decoder(
            target_ids, memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )
        return self.output_projection(hidden)
