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
class ResNetBranch1(nn.Module):
    def __init__(self, input_dim, config, k0, k1, k2, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, hidden_dim, kernel_size=k0, stride=1, padding=k0//2, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(hidden_dim, hidden_dim, k=k1),
            Conv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(hidden_dim, hidden_dim*2, k=k2),
            Conv1dBlock(hidden_dim*2, hidden_dim*2, k=k2)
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

class ResNetBranch2(nn.Module):
    def __init__(self, input_dim, config, k0, k1, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, hidden_dim, kernel_size=k0, stride=1, padding=k0//2, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(hidden_dim, hidden_dim, k=k1),
            Conv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))

        return x

class ResNetBranch3(nn.Module):
    def __init__(self, input_dim, config, k1, k2, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, hidden_dim, k=k1),
            Conv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            Conv1dBlock(hidden_dim, hidden_dim*2, k=k2),
            Conv1dBlock(hidden_dim*2, hidden_dim*2, k=k2)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

class ResNetBranch4(nn.Module):
    def __init__(self, input_dim, config, k1, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, hidden_dim, k=k1),
            Conv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.layer1(x)))

        return x

# ==========
# SeResNet 1D 本体（バックボーン）
# ==========
class SeResNetBranch1(nn.Module):
    def __init__(self, input_dim, config, k0, k1, k2, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, hidden_dim, kernel_size=k0, stride=1, padding=k0//2, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1),
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(hidden_dim, hidden_dim*2, k=k2),
            SeConv1dBlock(hidden_dim*2, hidden_dim*2, k=k2)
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

class SeResNetBranch2(nn.Module):
    def __init__(self, input_dim, config, k0, k1, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, hidden_dim, kernel_size=k0, stride=1, padding=k0//2, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1),
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout0(x)

        x = self.dropout1(self.pool1(self.layer1(x)))

        return x

class SeResNetBranch3(nn.Module):
    def __init__(self, input_dim, config, k1, k2, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, hidden_dim, k=k1),
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(hidden_dim, hidden_dim*2, k=k2),
            SeConv1dBlock(hidden_dim*2, hidden_dim*2, k=k2)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.layer1(x)))
        x = self.dropout2(self.pool2(self.layer2(x)))

        return x

class SeResNetBranch4(nn.Module):
    def __init__(self, input_dim, config, k1, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, hidden_dim, k=k1),
            SeConv1dBlock(hidden_dim, hidden_dim, k=k1)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.layer1(x)))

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

class ResNetIMU(nn.Module):
    def __init__(self, input_dim, config, hidden_dim, k0):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim, k=k0),
            Conv1dBlock(self.hidden_dim, self.hidden_dim, k=k0)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetIMU(nn.Module):
    def __init__(self, input_dim, config, hidden_dim, k0):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim, k=k0),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim, k=k0)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class ResNetClassifier1(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k0 = config['model']['imu']['k0']
        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch1(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch1(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

class ResNetClassifier2(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k0 = config['model']['imu']['k0']
        self.imu_k1 = config['model']['imu']['k1']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch2(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch2(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        
        return logits

class ResNetClassifier3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

class ResNetClassifier4(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch4(input_dim=4, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch4(input_dim=self.other_dim, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        
        return logits

class SeResNetClassifier1(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k0 = config['model']['imu']['k0']
        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch1(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch1(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

class SeResNetClassifier2(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k0 = config['model']['imu']['k0']
        self.imu_k1 = config['model']['imu']['k1']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch2(input_dim=2, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch2(input_dim=2, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch2(input_dim=2, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch2(input_dim=2, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*4, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :2].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 2:4].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 4:6].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 6:].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        
        return logits

class SeResNetClassifier3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)

        self.dense3 = nn.Linear(128, 64, bias=False)
        self.bn_dense3 = nn.BatchNorm1d(64)
        self.drop3 = nn.Dropout(self.dropout)

        self.dense4 = nn.Linear(64, 32, bias=False)
        self.bn_dense4 = nn.BatchNorm1d(32)
        self.drop4 = nn.Dropout(self.dropout)

        self.dense5 = nn.Linear(32, 16, bias=False)
        self.bn_dense5 = nn.BatchNorm1d(16)
        self.drop5 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(16, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        x = F.relu(self.bn_dense3(self.dense3(x)))
        x = self.drop3(x)
        x = F.relu(self.bn_dense4(self.dense4(x)))
        x = self.drop4(x)
        x = F.relu(self.bn_dense5(self.dense5(x)))
        x = self.drop5(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

class SeResNetClassifier4(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.dense3 = nn.Linear(128, 64, bias=False)
        self.bn_dense3 = nn.BatchNorm1d(64)
        self.drop3 = nn.Dropout(self.dropout)

        self.classifier = nn.Linear(64, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)

        x = F.relu(self.bn_dense3(self.dense3(x)))
        x = self.drop3(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

class SeResNetClassifier5(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_k2 = config['model']['imu']['k2']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu']['hidden_dim']
        self.cat_imu_k0 = config['model']['cat_imu']['k0']
        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim, k0=self.cat_imu_k0)

        # BiLSTM
        self.bigru = nn.GRU(self.cat_imu_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.rnn_hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.rnn_hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.dense3 = nn.Linear(128, 64, bias=False)
        self.bn_dense3 = nn.BatchNorm1d(64)
        self.drop3 = nn.Dropout(self.dropout)

        self.dense4 = nn.Linear(64, 32, bias=False)
        self.bn_dense4 = nn.BatchNorm1d(32)
        self.drop4 = nn.Dropout(self.dropout)

        self.classifier = nn.Linear(32, 1)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1)).transpose(-1, -2)

        # GRU
        out, _ = self.bigru(out)
        out = self.gru_dropout(out)

        # Attention
        out = self.attention(out)

        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(out)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        x = F.relu(self.bn_dense3(self.dense3(x)))
        x = self.drop3(x)
        x = F.relu(self.bn_dense4(self.dense4(x)))
        x = self.drop4(x)
        
        # Classification
        logits = self.classifier(x)

        return logits

if __name__ == '__main__':
    from torchinfo import summary

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k0': 3,
                'k1': 3,
                'k2': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = ResNetClassifier1(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k0': 3,
                'k1': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = ResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k1': 3,
                'k2': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = ResNetClassifier3(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k1': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = ResNetClassifier4(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)


    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k0': 3,
                'k1': 3,
                'k2': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = SeResNetClassifier1(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k0': 3,
                'k1': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = SeResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k1': 3,
                'k2': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = SeResNetClassifier3(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'imu':{
                'k1': 3,
                'hidden_dim': 64
            },
            'cat_imu':{
                'k0': 3,
                'hidden_dim': 128
            },
            'rnn_hidden_dim': 128,
        },
        'imu_features': [0]*24,
    }

    model = SeResNetClassifier4(config)
    summary(model, input_size=[(32, 128, 24)])  # (batch, C, H, W)