import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import config

class FeedForward(nn.Module):
    def __init__(self, embed_size: int, ff_hidden_mult: int = config.FF_HIDDEN_MULT, dropout: float = config.DROPOUT):
        super().__init__()
        hidden = ff_hidden_mult * embed_size
        self.layer1 = nn.Linear(embed_size, hidden)
        self.layer2 = nn.Linear(hidden, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x

class SelfAttentionLayer(nn.Module):
    def __init__(self, embed_size: int, num_heads: int, dropout: float = config.DROPOUT):
        super().__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(embed_size)
        self.ff = FeedForward(embed_size, dropout=dropout)
        self.ff_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(embed_size)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        attn_out, attn_weights = self.mha(
            query=x,
            key=x,
            value=x,
            key_padding_mask=attn_mask,   
            need_weights=True,
        )
        x = self.attn_norm(x + self.attn_dropout(attn_out))
        ff_out = self.ff(x)
        x = self.ff_norm(x + self.ff_dropout(ff_out))
        return x, attn_weights

class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, embed_size: int, max_seq_length: int = config.MAX_SEQ_LENGTH):
        super().__init__()
        position = torch.arange(max_seq_length).unsqueeze(1)        
        div_term = torch.exp(
            torch.arange(0, embed_size, 2) * (-math.log(10000.0) / embed_size)
        )                                                            
        pe = torch.zeros(max_seq_length, embed_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("positional_embedding", pe)            

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.positional_embedding.size(0):
             pass
        return x + self.positional_embedding[:seq_len, :]

class TransformerEncoder(nn.Module):
    def __init__(
        self, 
        embed_size: int = config.EMBEDDING_DIM, 
        num_layers: int = config.NUM_LAYERS, 
        num_heads: int = config.NUM_HEADS, 
        max_seq_length: int = config.MAX_SEQ_LENGTH
    ):
        super().__init__()
        self.positional_encoding = SinusoidalPositionEncoding(embed_size, max_seq_length)
        self.transformer_blocks = nn.ModuleList(
            [SelfAttentionLayer(embed_size, num_heads) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for block in self.transformer_blocks:
            x, _ = block(x, attn_mask=attn_mask)
        return x


