import torch
import torch.nn as nn
import torch.nn.functional as F

class ViT1D(nn.Module):
    """
    1D Vision Transformer 風の時系列モデル（パッチ化→埋め込み→Transformer）
    x: (B, C, L)  B=バッチ, C=チャネル数（センサ数等）, L=系列長
    """
    def __init__(
        self,
        in_channels: int = 1,
        seq_len: int = 1024,
        patch_size: int = 16,
        dim: int = 128,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 256,
        num_classes: int | None = None,  # Noneなら特徴量ベクトルを返す
        dropout: float = 0.1,
        use_cls_token: bool = True,
    ):
        super().__init__()
        assert patch_size > 0
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.num_patches = (seq_len + patch_size - 1) // patch_size  # 端数はpadで吸収

        # Conv1dで「パッチ化＋線形埋め込み」を一度に行う（kernel=stride=patch）
        self.proj = nn.Conv1d(
            in_channels, dim, kernel_size=patch_size, stride=patch_size
        )

        self.use_cls_token = use_cls_token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            pos_len = self.num_patches + 1
        else:
            self.cls_token = None
            pos_len = self.num_patches

        self.pos_emb = nn.Parameter(torch.randn(1, pos_len, dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        B, C, L = x.shape

        # Lがpatch_sizeで割り切れないときは右側にゼロパディング
        pad = (-L) % self.patch_size
        if pad:
            x = F.pad(x, (0, pad))  # (left, right)

        # (B, C, L_pad) -> (B, dim, N) -> (B, N, dim)
        x = self.proj(x)
        x = x.transpose(1, 2)

        # [CLS]トークンを先頭に付与（分類/全体回帰向け）
        if self.use_cls_token:
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)

        # 位置埋め込みを加算
        x = x + self.pos_emb[:, : x.size(1), :]

        # Transformer Encoder
        x = self.encoder(x)
        x = self.norm(x)

        # # プーリング
        # if self.use_cls_token:
        #     feat = x[:, 0]        # (B, dim)
        # else:
        #     feat = x.mean(dim=1)  # (B, dim) 平均プール

        return x

if __name__ == '__main__':
    from torchinfo import summary
    model = ViT1D(
    in_channels=24,   # 例: 3チャンネルのマルチセンサ
    seq_len=128,
    patch_size=16,
    dim=128,
    depth=6,
    heads=8,
    mlp_dim=256,
    # num_classes=10,  # 10クラス分類
    )
    # x = torch.randn(32, 3, 1024)  # (B, C, L)
    # logits = model(x)             # (32, 10)
    summary(model, input_size=(32, 24, 128))  # (batch, C, H, W)
