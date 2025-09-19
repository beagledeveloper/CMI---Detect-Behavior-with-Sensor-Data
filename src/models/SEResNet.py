import torch
import torch.nn as nn

# --------
# SE (Squeeze-and-Excitation)
# --------
class SE1D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(ch, ch // r, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv1d(ch // r, ch, 1, bias=True),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(x)
        return x * w

# --------
# BasicBlock (ResNet) + 1x1 downsample + SE
# --------
class BasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.se    = SE1D(out_ch) if use_se else nn.Identity()

        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out = self.relu(out + identity)
        return out

def make_layer(in_ch, out_ch, blocks, stride, use_se=True):
    layers = [BasicBlock1D(in_ch, out_ch, stride=stride, use_se=use_se)]
    for _ in range(1, blocks):
        layers.append(BasicBlock1D(out_ch, out_ch, stride=1, use_se=use_se))
    return nn.Sequential(*layers)

# --------
# ResNet1D (18相当) バックボーン
# --------
class ResNet1DBackbone(nn.Module):
    def __init__(self, in_ch, use_se=True):
        super().__init__()
        # Stem: 大きめカーネル + stride でやや圧縮
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        # 2,2,2,2 ブロック（ResNet18相当）
        self.layer1 = make_layer(64,  64, blocks=2, stride=1, use_se=use_se)  # ← ここはin=64で固定
        self.layer2 = make_layer(64, 128, blocks=2, stride=2, use_se=use_se)
        self.layer3 = make_layer(128,256, blocks=2, stride=2, use_se=use_se)
        self.layer4 = make_layer(256,512, blocks=2, stride=2, use_se=use_se)

    def forward(self, x):        # (B, D, S)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)       # (B, 512, S')
        return x

# --------
# 分類器：Global Pooling + MLP
# 可変長Sに強く、情報落としが少ない
# --------
class ResNet1DClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_ch = len(config['features'])
        p_drop = config['model']['dropout']
        num_classes = 18

        self.backbone = ResNet1DBackbone(in_ch, use_se=True)

        # 推奨: Global Average Pool or Attentive Pool
        self.pool = nn.AdaptiveAvgPool1d(1)   # GeMや統計プーリングに差し替え可

        self.head = nn.Sequential(
            nn.Flatten(),                     # (B, 512, 1) -> (B, 512)
            nn.Dropout(p_drop),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.Dropout(p_drop),
            nn.Linear(256, num_classes)       # ここは素のLinearでOK（損失側でCE/BCELossを選ぶ）
        )

    def forward(self, x):                     # (B, S, D)
        x = x.transpose(1, 2)                 # (B, D, S)
        feat = self.backbone(x)               # (B, 512, S')
        g = self.pool(feat)                   # (B, 512, 1)
        logits = self.head(g)                 # (B, 18)
        return logits

if __name__ == '__main__':
    from torchinfo import summary

    config = {
        'model':{
            'dropout': 0.1,
            'sequence_size': 128,
            'n_layers': 6
        },
        'features': [0]*24,
    }

    model = ResNet1DClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)
