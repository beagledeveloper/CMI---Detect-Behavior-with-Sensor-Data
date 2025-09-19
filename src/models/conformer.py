import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- Utility ----------

def lengths_to_padding_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """
    lengths: (B,) 実長（パディングを含まない長さ）
    return: key_padding_mask -> shape (B, L) with True at PAD positions
    """
    B = lengths.size(0)
    L = int(max_len) if max_len is not None else int(lengths.max().item())
    seq_range = torch.arange(L, device=lengths.device).unsqueeze(0).expand(B, L)
    mask = seq_range >= lengths.unsqueeze(1)
    return mask  # True が無効化（PAD）位置


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (L, D)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # (L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        """
        L = x.size(1)
        return x + self.pe[:L].unsqueeze(0)


# ---------- Conformer modules ----------

class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.SiLU()  # = Swish
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ln(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.dropout(y)
        y = self.fc2(y)
        y = self.dropout2(y)
        return y


class MultiHeadSelfAttentionModule(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
                                         dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, L, D)
        key_padding_mask: (B, L) with True at PAD positions
        """
        y = self.ln(x)
        y, _ = self.mha(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        y = self.dropout(y)
        return y


class ConvolutionModule(nn.Module):
    """
    Conformerの畳み込みモジュール:
      LayerNorm -> pointwise conv (2*D) -> GLU -> depthwise conv -> BN -> SiLU -> pointwise conv -> Dropout
    """
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size は奇数にしてください（same padding 用）"
        self.ln = nn.LayerNorm(d_model)

        self.pw_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)

        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                                 padding=(kernel_size - 1) // 2, groups=d_model, bias=True)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()

        self.pw_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        """
        y = self.ln(x)
        y = y.transpose(1, 2)  # (B, D, L)
        y = self.pw_conv1(y)   # (B, 2D, L)
        y = self.glu(y)        # (B, D, L)
        y = self.dw_conv(y)    # (B, D, L)
        y = self.bn(y)
        y = self.act(y)
        y = self.pw_conv2(y)   # (B, D, L)
        y = y.transpose(1, 2)  # (B, L, D)
        y = self.dropout(y)
        return y


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, conv_kernel: int, dropout: float):
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, d_ff, dropout)
        self.mhsa = MultiHeadSelfAttentionModule(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, kernel_size=conv_kernel, dropout=dropout)
        self.ff2 = FeedForwardModule(d_model, d_ff, dropout)
        self.final_ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Macaron-style: FF 0.5 residual
        x = x + 0.5 * self.ff1(x)
        x = x + self.mhsa(x, key_padding_mask=key_padding_mask)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        x = self.final_ln(x)
        return x


class ConformerEncoder(nn.Module):
    def __init__(
        self,
        d_input: int,
        d_model: int = 144,
        num_layers: int = 6,
        num_heads: int = 4,
        d_ff: int = 576,         # = d_model * 4
        conv_kernel: int = 31,
        dropout: float = 0.1,
        max_len: int = 2048,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_input, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len) if use_positional_encoding else nn.Identity()
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, num_heads, d_ff, conv_kernel, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, L, D_in)
        key_padding_mask: (B, L) with True at PAD positions
        return: (B, L, d_model)
        """
        y = self.in_proj(x)
        y = self.pos_enc(y)
        y = self.dropout(y)
        for layer in self.layers:
            y = layer(y, key_padding_mask=key_padding_mask)
        return y


# ---------- Classifier ----------

class TimeSeriesConformerClassifier(nn.Module):
    def __init__(
        self,
        config,
        n_classes: int,         # 18
    ):
        super().__init__()
        d_input = len(config['features'])
        d_model = config['model']['d_model']
        num_layers = config['model']['num_layers']
        num_heads = config['model']['num_heads']
        d_ff_mult = config['model']['d_ff_mult']
        conv_kernel = config['model']['conv_kernel']
        dropout = config['model']['dropout']
        pooling = config['model']['pooling']
        max_len = config['model']['max_len']

        d_ff = d_model * d_ff_mult
        self.encoder = ConformerEncoder(
            d_input=d_input, d_model=d_model, num_layers=num_layers, num_heads=num_heads,
            d_ff=d_ff, conv_kernel=conv_kernel, dropout=dropout, max_len=max_len, use_positional_encoding=True
        )
        self.pooling = pooling
        if pooling == "attn":
            self.attn_ln = nn.LayerNorm(d_model)
            self.attn_vec = nn.Linear(d_model, 1)
        elif pooling == "mean":
            self.register_parameter("attn_ln", None)
            self.register_parameter("attn_vec", None)
        else:
            raise ValueError("pooling must be 'mean' or 'attn'")

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes)
        )

    def forward(
        self,
        x: torch.Tensor,                 # (B, L, D_in)
        lengths: Optional[torch.Tensor] = None  # (B,) 実長（任意）
    ) -> torch.Tensor:
        key_padding_mask = None
        if lengths is not None:
            key_padding_mask = lengths_to_padding_mask(lengths, max_len=x.size(1))  # (B, L)

        h = self.encoder(x, key_padding_mask=key_padding_mask)  # (B, L, d_model)

        if self.pooling == "mean":
            if key_padding_mask is None:
                pooled = h.mean(dim=1)  # (B, d_model)
            else:
                mask = ~key_padding_mask  # True = valid
                masked_h = h * mask.unsqueeze(-1)  # (B, L, d_model)
                lengths_f = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)  # (B,1)
                pooled = masked_h.sum(dim=1) / lengths_f
        else:  # attention pooling
            q = self.attn_ln(h)                  # (B, L, d_model)
            e = self.attn_vec(q).squeeze(-1)     # (B, L)
            if key_padding_mask is not None:
                e = e.masked_fill(key_padding_mask, float("-inf"))
            alpha = e.softmax(dim=1).unsqueeze(-1)  # (B, L, 1)
            pooled = (h * alpha).sum(dim=1)         # (B, d_model)

        logits = self.head(pooled)  # (B, n_classes)
        return logits


# ---------- Example / sanity check ----------

if __name__ == "__main__":
    from torchinfo import summary
    # B, L, D = 4, 128, 24
    # x = torch.randn(B, L, D)
    # lengths = torch.full((B,), L, dtype=torch.long)  # すべてフル長（可変長の場合は各系列の長さを入れる）

    # model = TimeSeriesConformerClassifier(
    #     d_input=D,
    #     n_classes=18,
    #     d_model=144,
    #     num_layers=6,
    #     num_heads=4,
    #     d_ff_mult=4,
    #     conv_kernel=31,
    #     dropout=0.1,
    #     pooling="mean",  # or "attn"
    #     max_len=2048,
    # )
    # out = model(x, lengths)  # (B, 18)
    # print(out.shape)
    config = {
        'features': [0]*24,
        'model':{
            'd_model': 144,
            'num_layers': 6,
            'num_heads': 4,
            'd_ff_mult': 4,
            'conv_kernel':31,
            'dropout': 0.1,
            'pooling': 'mean',
            'max_len': 2048
        }
    }
    batch_size, length = 32, 128
    lengths = torch.full((batch_size,), length, dtype=torch.long)

    model = TimeSeriesConformerClassifier(config, n_classes=18)

    summary(model, input_size=(batch_size, length, len(config['features'])))  # (batch, C, H, W)
