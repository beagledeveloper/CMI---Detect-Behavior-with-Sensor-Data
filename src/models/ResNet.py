import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple

# ==========
# 基本ブロック
# ==========
class Conv1dBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, is_downsample=False):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=k//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, stride=1, padding=k//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.act = nn.ReLU(inplace=True)

        self.downsample = None
        if is_downsample:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=k//2, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        # 残差接続
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            x = self.downsample(x)
        
        out = out + x
        out = self.act(out)

        return out

class SEBlock(nn.Module):
    def __init__(self, channels, reduction = 8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction, bias=True)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        se = F.adaptive_avg_pool1d(x, 1).squeeze(-1)      # -> (B, C)
        se = F.relu(self.fc1(se), inplace=True)          # -> (B, C//r)
        se = self.sigmoid(self.fc2(se)).unsqueeze(-1)    # -> (B, C, 1)
        return x * se

# ==========
# ResNet 1D 本体（バックボーン）
# ==========
class ResNet18BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=7, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            Conv1dBlock(64, 64)
        )

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128, s=2, is_downsample=True),
            Conv1dBlock(128, 128)
        )

        self.layer3 = nn.Sequential(
            Conv1dBlock(128, 256, s=2, is_downsample=True),
            Conv1dBlock(256, 256)
        )

        self.layer4 = nn.Sequential(
            Conv1dBlock(256, 512, s=2, is_downsample=True),
            Conv1dBlock(512, 512)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x

class SeResNet18BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.feature_dim = len(config['features'])

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=7, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)

        self.se0 = SEBlock(64)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            Conv1dBlock(64, 64)
        )

        self.se1 = SEBlock(64)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128, s=2, is_downsample=True),
            Conv1dBlock(128, 128)
        )

        self.se2 = SEBlock(128)

        self.layer3 = nn.Sequential(
            Conv1dBlock(128, 256, s=2, is_downsample=True),
            Conv1dBlock(256, 256)
        )

        self.se3 = SEBlock(256)

        self.layer4 = nn.Sequential(
            Conv1dBlock(256, 512, s=2, is_downsample=True),
            Conv1dBlock(512, 512)
        )

        self.se4 = SEBlock(512)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.se0(x)
        x = self.layer1(x)
        x = self.se1(x)
        x = self.layer2(x)
        x = self.se2(x)
        x = self.layer3(x)
        x = self.se3(x)
        x = self.layer4(x)
        x = self.se4(x)

        return x

# ==========
# ResNet 1D 分類器
# ==========
class ResNet1DClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = ResNet18BackBone(config)

        self.to_linear = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(32, 16),
            nn.LayerNorm(16),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(16, 1),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', 1)
        out = self.to_linear(out)
        out = out.squeeze(-1)
        # (B, S') → (B, 18)
        logits = self.head(out)
        return logits

class ResNet1DGRUClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.n_layers = config['model']['n_layers']


        self.backbone = ResNet18BackBone(config)

        hidden_size = 512
        gru_layers = []
        for _ in range(self.n_layers):
            gru_layers.append(nn.GRU(hidden_size, hidden_size//4, 1, batch_first=True, bidirectional=True))
            hidden_size = hidden_size // 2
        self.gru_layers = nn.ModuleList(gru_layers)
        
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', D'')
        for gru in self.gru_layers:
            out, _ = gru(out)
        # (B, S', D'') → (B, S', 1)
        out = self.pool(out)
        # (B, S', 1) → (B, 18)
        logits = self.head(out)

        return logits
    
class ResNet1DLSTMClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.n_layers = config['model']['n_layers']


        self.backbone = ResNet18BackBone(config)

        hidden_size = 512
        lstm_layers = []
        for _ in range(self.n_layers):
            lstm_layers.append(nn.LSTM(hidden_size, hidden_size//4, 1, batch_first=True, bidirectional=True))
            hidden_size = hidden_size // 2
        self.lstm_layers = nn.ModuleList(lstm_layers)
        
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', D'')
        for lstm in self.lstm_layers:
            out, _ = lstm(out)
        # (B, S', D'') → (B, S', 1)
        out = self.pool(out)
        # (B, S', 1) → (B, 18)
        logits = self.head(out)

        return logits


class SeResNet1DClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']

        self.backbone = SeResNet18BackBone(config)

        self.to_linear = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(32, 16),
            nn.LayerNorm(16),
            nn.ReLU(),

            nn.Dropout(self.dropout),
            nn.Linear(16, 1),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', 1)
        out = self.to_linear(out)
        out = out.squeeze(-1)
        # (B, S') → (B, 18)
        logits = self.head(out)
        return logits

class SeResNet1DGRUClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.n_layers = config['model']['n_layers']


        self.backbone = SeResNet18BackBone(config)

        hidden_size = 512
        gru_layers = []
        for _ in range(self.n_layers):
            gru_layers.append(nn.GRU(hidden_size, hidden_size//4, 1, batch_first=True, bidirectional=True))
            hidden_size = hidden_size // 2
        self.gru_layers = nn.ModuleList(gru_layers)
        
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', D'')
        for gru in self.gru_layers:
            out, _ = gru(out)
        # (B, S', D'') → (B, S', 1)
        out = self.pool(out)
        # (B, S', 1) → (B, 18)
        logits = self.head(out)

        return logits
    
class SeResNet1DLSTMClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.n_layers = config['model']['n_layers']


        self.backbone = SeResNet18BackBone(config)

        hidden_size = 512
        lstm_layers = []
        for _ in range(self.n_layers):
            lstm_layers.append(nn.LSTM(hidden_size, hidden_size//4, 1, batch_first=True, bidirectional=True))
            hidden_size = hidden_size // 2
        self.lstm_layers = nn.ModuleList(lstm_layers)
        
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.sequence_size//8, 18)
        )

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        # (B, S', D') → (B, S', D'')
        for lstm in self.lstm_layers:
            out, _ = lstm(out)
        # (B, S', D'') → (B, S', 1)
        out = self.pool(out)
        # (B, S', 1) → (B, 18)
        logits = self.head(out)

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

    model = ResNet1DGRUClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = ResNet1DLSTMClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet1DClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet1DGRUClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet1DLSTMClassifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)