import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple

# ==========
# 基本ブロック
# ==========
class Conv1dBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=k//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, stride=1, padding=k//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.act = nn.ReLU(inplace=True)

        self.shortcut= None
        if in_ch!=out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        # 残差接続
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.shortcut is not None:
            x = self.shortcut(x)
        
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

class SeConv1dBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, is_downsample=False):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=s, padding=k//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, stride=1, padding=k//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.act = nn.ReLU(inplace=True)

        self.se = SEBlock(out_ch)

        self.shortcut= None
        if in_ch!=out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        # 残差接続
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.shortcut is not None:
            x = self.shortcut(x)
            
        out = out + x
        out = self.act(out)

        return out

# ==========
# ResNet 1D 本体（バックボーン）
# ==========
class ResNet1BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            Conv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128),
            Conv1dBlock(128, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

        self.layer3 = nn.Sequential(
            Conv1dBlock(128, 256),
            Conv1dBlock(256, 256)
        )
        self.dropout3 = nn.Dropout(self.dropout)
        self.pool3 = nn.MaxPool1d(2)


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))
        x = self.dropout3(self.pool3(self.layer3(x)))

        return x

class ResNet2BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            Conv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128),
            Conv1dBlock(128, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

class ResNet3BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

        self.layer3 = nn.Sequential(
            Conv1dBlock(128, 256)
        )
        self.dropout3 = nn.Dropout(self.dropout)
        self.pool3 = nn.MaxPool1d(2)


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))
        x = self.dropout3(self.pool3(self.layer3(x)))

        return x

class ResNet4BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

class SeResNet1BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128),
            SeConv1dBlock(128, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

        self.layer3 = nn.Sequential(
            Conv1dBlock(128, 256),
            SeConv1dBlock(256, 256)
        )
        self.dropout3 = nn.Dropout(self.dropout)
        self.pool3 = nn.MaxPool1d(2)


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))
        x = self.dropout3(self.pool3(self.layer3(x)))

        return x

class SeResNet2BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(64, 128),
            SeConv1dBlock(128, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

class SeResNet3BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(64, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

        self.layer3 = nn.Sequential(
            SeConv1dBlock(128, 256)
        )
        self.dropout3 = nn.Dropout(self.dropout)
        self.pool3 = nn.MaxPool1d(2)


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))
        x = self.dropout3(self.pool3(self.layer3(x)))

        return x

class SeResNet4BackBone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feature_dim = len(config['features'])
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=7//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(64, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

# ==========
# ResNet 1D 分類器
# ==========
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (batch, seq_len, hidden_dim)
        scores = torch.tanh(self.attention(x))  # (batch, seq_len, 1)
        weights = F.softmax(scores.squeeze(-1), dim=1)  # (batch, seq_len)
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (batch, hidden_dim)
        return context
    
class ResNet1Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = ResNet1BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(256, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class ResNet2Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = ResNet2BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class ResNet3Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = ResNet3BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(256, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class ResNet4Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = ResNet4BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class SeResNet1Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = SeResNet1BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(256, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class SeResNet2Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = SeResNet2BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class SeResNet3Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = SeResNet3BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(256, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class SeResNet4Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']


        self.backbone = SeResNet4BackBone(config)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True)
        self.gru_dropout = nn.Dropout(0.4)

        # Attention
        self.attention = AttentionLayer(256)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(256, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.5)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, x):
        # (B, S, D) → (B, D, S) → (B, S', D')
        out = self.backbone(x.transpose(-1, -2)).transpose(-1, -2)
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

if __name__ == '__main__':
    from torchinfo import summary

    config = {
        'model':{
            'dropout': 0.2,
            'sequence_size': 128
        },
        'features': [0]*24,
    }

    model = ResNet1Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = ResNet2Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = ResNet3Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = ResNet4Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)


    model = SeResNet1Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet2Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet3Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    model = SeResNet4Classifier(config)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)
