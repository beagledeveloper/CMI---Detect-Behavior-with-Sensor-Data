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
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class ResNetTHM(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class ResNetTOF(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x
    
class ResNetHelios(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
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

        self.thm_k0 = config['model']['thm']['k0']
        self.thm_k1 = config['model']['thm']['k1']
        self.thm_k2 = config['model']['thm']['k2']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k0 = config['model']['tof']['k0']
        self.tof_k1 = config['model']['tof']['k1']
        self.tof_k2 = config['model']['tof']['k2']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)

        # Branchの層を追加
        self.acc = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch1(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch1(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = ResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm2 = ResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm3 = ResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm4 = ResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm5 = ResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = ResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2 = ResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3 = ResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4 = ResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5 = ResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        self.tof1_agg = ResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2_agg = ResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3_agg = ResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4_agg = ResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5_agg = ResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = ResNetTHM(self.thm_hidden_dim*5*2, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = ResNetTOF(self.tof_hidden_dim*10*2, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = ResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        offset = offset+self.tof_feature_dim*5

        

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

        self.thm_k0 = config['model']['thm']['k0']
        self.thm_k1 = config['model']['thm']['k1']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k0 = config['model']['tof']['k0']
        self.tof_k1 = config['model']['tof']['k1']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)

        # Branchの層を追加
        self.acc = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch2(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch2(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = ResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm2 = ResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm3 = ResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm4 = ResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm5 = ResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = ResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2 = ResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3 = ResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4 = ResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5 = ResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = ResNetTHM(self.thm_hidden_dim*5, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = ResNetTOF(self.tof_hidden_dim*10, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = ResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

        self.thm_k1 = config['model']['thm']['k1']
        self.thm_k2 = config['model']['thm']['k2']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k1 = config['model']['tof']['k1']
        self.tof_k2 = config['model']['tof']['k2']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)
        # Branchの層を追加
        self.acc = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = ResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm2 = ResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm3 = ResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm4 = ResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm5 = ResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = ResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2 = ResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3 = ResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4 = ResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5 = ResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = ResNetTHM(self.thm_hidden_dim*5*2, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = ResNetTOF(self.tof_hidden_dim*10*2, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = ResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

        self.thm_k1 = config['model']['thm']['k1']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k1 = config['model']['tof']['k1']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)
        # Branchの層を追加
        self.acc = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = ResNetBranch4(input_dim=4, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = ResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = ResNetBranch4(input_dim=self.other_dim, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = ResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm2 = ResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm3 = ResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm4 = ResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm5 = ResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = ResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2 = ResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3 = ResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4 = ResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5 = ResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = ResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = ResNetTHM(self.thm_hidden_dim*5, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = ResNetTOF(self.tof_hidden_dim*10, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = ResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

# ==========
# SeResNet 1D 分類器
# ==========
class SeResNetIMU(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetTHM(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetTOF(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x
    
class SeResNetHelios(nn.Module):
    def __init__(self, input_dim, config, hidden_dim):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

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

        self.thm_k0 = config['model']['thm']['k0']
        self.thm_k1 = config['model']['thm']['k1']
        self.thm_k2 = config['model']['thm']['k2']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k0 = config['model']['tof']['k0']
        self.tof_k1 = config['model']['tof']['k1']
        self.tof_k2 = config['model']['tof']['k2']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)

        # Branchの層を追加
        self.acc = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch1(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch1(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch1(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = SeResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm2 = SeResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm3 = SeResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm4 = SeResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm5 = SeResNetBranch1(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = SeResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2 = SeResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3 = SeResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4 = SeResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5 = SeResNetBranch1(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        self.tof1_agg = SeResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2_agg = SeResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3_agg = SeResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4_agg = SeResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5_agg = SeResNetBranch1(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = SeResNetTHM(self.thm_hidden_dim*5*2, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = SeResNetTOF(self.tof_hidden_dim*10*2, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = SeResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

        self.thm_k0 = config['model']['thm']['k0']
        self.thm_k1 = config['model']['thm']['k1']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k0 = config['model']['tof']['k0']
        self.tof_k1 = config['model']['tof']['k1']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)

        # Branchの層を追加
        self.acc = SeResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch2(input_dim=4, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch2(input_dim=3, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch2(input_dim=self.other_dim, config=config, k0=self.imu_k0, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = SeResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm2 = SeResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm3 = SeResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm4 = SeResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm5 = SeResNetBranch2(input_dim=1, config=config, k0=self.thm_k0, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = SeResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2 = SeResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3 = SeResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4 = SeResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5 = SeResNetBranch2(input_dim=64, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        self.tof1_agg = SeResNetBranch2(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2_agg = SeResNetBranch2(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3_agg = SeResNetBranch2(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4_agg = SeResNetBranch2(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5_agg = SeResNetBranch2(input_dim=self.tof_agg_dim, config=config, k0=self.tof_k0, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = SeResNetTHM(self.thm_hidden_dim*5, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = SeResNetTOF(self.tof_hidden_dim*10, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = SeResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

        self.thm_k1 = config['model']['thm']['k1']
        self.thm_k2 = config['model']['thm']['k2']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k1 = config['model']['tof']['k1']
        self.tof_k2 = config['model']['tof']['k2']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)

        # Branchの層を追加
        self.acc = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch3(input_dim=4, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch3(input_dim=3, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch3(input_dim=self.other_dim, config=config, k1=self.imu_k1, k2=self.imu_k2, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = SeResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm2 = SeResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm3 = SeResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm4 = SeResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)
        self.thm5 = SeResNetBranch3(input_dim=1, config=config, k1=self.thm_k1, k2=self.thm_k2, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = SeResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2 = SeResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3 = SeResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4 = SeResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5 = SeResNetBranch3(input_dim=64, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        self.tof1_agg = SeResNetBranch3(input_dim=self.tof_agg_dim, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof2_agg = SeResNetBranch3(input_dim=self.tof_agg_dim, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof3_agg = SeResNetBranch3(input_dim=self.tof_agg_dim, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof4_agg = SeResNetBranch3(input_dim=self.tof_agg_dim, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)
        self.tof5_agg = SeResNetBranch3(input_dim=self.tof_agg_dim, config=config, k1=self.tof_k1, k2=self.tof_k2, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5*2, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = SeResNetTHM(self.thm_hidden_dim*5*2, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = SeResNetTOF(self.tof_hidden_dim*10*2, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = SeResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

class SeResNetClassifier4(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.sequence_size = config['model']['sequence_size']
        self.dropout = config['model']['dropout']
        self.rnn_n_layers = config['model']['rnn_n_layers']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim - 13

        self.imu_k1 = config['model']['imu']['k1']
        self.imu_hidden_dim = config['model']['imu']['hidden_dim']

        self.thm_k1 = config['model']['thm']['k1']
        self.thm_hidden_dim = config['model']['thm']['hidden_dim']

        self.tof_k1 = config['model']['tof']['k1']
        self.tof_hidden_dim = config['model']['tof']['hidden_dim']

        self.cat_imu_hidden_dim = config['model']['cat_imu_hidden_dim']
        self.cat_thm_hidden_dim = config['model']['cat_thm_hidden_dim']
        self.cat_tof_hidden_dim = config['model']['cat_tof_hidden_dim']
        self.helios_hidden_dim = config['model']['helios_hidden_dim']

        self.rnn_hidden_dim = config['model']['rnn_hidden_dim']

        self.tof_feature_dim = 64

        self.tof_agg_feature_nums = 0
        for agg_feature in ['min', 'max', 'mean', 'median', 'std', 'q25', 'q75']:
            if config['tof'][agg_feature]['use']:
                self.tof_agg_feature_nums += 1

        self.tof_agg_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_agg_dim += (block_nums*self.tof_agg_feature_nums)
        # Branchの層を追加
        self.acc = SeResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.acc2 = SeResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.rot = SeResNetBranch4(input_dim=4, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.vel = SeResNetBranch4(input_dim=3, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)
        self.other = SeResNetBranch4(input_dim=self.other_dim, config=config, k1=self.imu_k1, hidden_dim=self.imu_hidden_dim)

        # thmセンサーブランチを追加
        self.thm1 = SeResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm2 = SeResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm3 = SeResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm4 = SeResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)
        self.thm5 = SeResNetBranch4(input_dim=1, config=config, k1=self.thm_k1, hidden_dim=self.thm_hidden_dim)

        # tofセンサーブランチを追加
        self.tof1 = SeResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2 = SeResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3 = SeResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4 = SeResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5 = SeResNetBranch4(input_dim=64, config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        self.tof1_agg = SeResNetBranch4(input_dim=self.tof_agg_dim , config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof2_agg = SeResNetBranch4(input_dim=self.tof_agg_dim , config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof3_agg = SeResNetBranch4(input_dim=self.tof_agg_dim , config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof4_agg = SeResNetBranch4(input_dim=self.tof_agg_dim , config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)
        self.tof5_agg = SeResNetBranch4(input_dim=self.tof_agg_dim , config=config, k1=self.tof_k1, hidden_dim=self.tof_hidden_dim)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(self.imu_hidden_dim*5, config, hidden_dim=self.cat_imu_hidden_dim)

        # thmの畳み込み層
        self.thm = SeResNetTHM(self.thm_hidden_dim*5, config, hidden_dim=self.cat_thm_hidden_dim)

        # Tofの畳み込み層
        self.tof = SeResNetTOF(self.tof_hidden_dim*10, config, hidden_dim=self.cat_tof_hidden_dim)

        # Heliosの畳み込み層
        self.helios = SeResNetHelios(self.cat_imu_hidden_dim+self.cat_thm_hidden_dim+self.cat_tof_hidden_dim, config, hidden_dim=self.helios_hidden_dim)

        # BiLSTM
        self.bigru = nn.GRU(self.helios_hidden_dim, self.rnn_hidden_dim, bidirectional=True, batch_first=True, num_layers=self.rnn_n_layers, dropout=self.dropout)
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
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        offset = 0
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        vel = self.vel(inputs[:, :, 10:13].transpose(-1, -2))
        other = self.other(inputs[:, :, 13:13+self.other_dim].transpose(-1, -2))

        offset = 13 + self.other_dim

        thm1 = self.thm1(inputs[:, :, offset:offset+1].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, offset+1:offset+2].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, offset+2:offset+3].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, offset+3:offset+4].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, offset+4:offset+5].transpose(-1, -2))

        offset = offset + 5

        tof1 = self.tof1(inputs[:, :, offset:offset+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, offset+self.tof_feature_dim:offset+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, offset+self.tof_feature_dim*2:offset+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, offset+self.tof_feature_dim*3:offset+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, offset+self.tof_feature_dim*4:offset+self.tof_feature_dim*5].transpose(-1, -2))

        offset = offset+self.tof_feature_dim*5

        tof1_agg = self.tof1_agg(inputs[:, :, offset:offset+self.tof_agg_dim].transpose(-1, -2))
        tof2_agg = self.tof2_agg(inputs[:, :, offset+self.tof_agg_dim:offset+self.tof_agg_dim*2].transpose(-1, -2))
        tof3_agg = self.tof3_agg(inputs[:, :, offset+self.tof_agg_dim*2:offset+self.tof_agg_dim*3].transpose(-1, -2))
        tof4_agg = self.tof4_agg(inputs[:, :, offset+self.tof_agg_dim*3:offset+self.tof_agg_dim*4].transpose(-1, -2))
        tof5_agg = self.tof5_agg(inputs[:, :, offset+self.tof_agg_dim*4:offset+self.tof_agg_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, vel, other], dim=1))
        thm = self.thm(torch.cat([thm1, thm2, thm3, thm4, thm5], dim=1))
        tof = self.tof(torch.cat([tof1, tof2, tof3, tof4, tof5, tof1_agg, tof2_agg, tof3_agg, tof4_agg, tof5_agg], dim=1))

        out = self.helios(torch.cat([imu, thm, tof], dim=1)).transpose(-1, -2)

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

if __name__ == '__main__':
    from torchinfo import summary
    # config = {
    #     'model':{
    #         'sequence_size': 128,
    #         'dropout': 0.2,
    #         'rnn_n_layers': 1,
    #         'rnn_hidden_dim': 128,
    #         'cat_imu_hidden_dim': 128,
    #         'cat_thm_hidden_dim': 128,
    #         'cat_tof_hidden_dim': 128,
    #         'helios_hidden_dim': 128,
    #         'imu':{
    #             'k0':3,
    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #         'thm':{
    #             'k0':3,
    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #         'tof':{
    #             'k0':3,
    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #     },
    #     'imu_features': [0]*20
    # }

    # model = ResNetClassifier1(config)
    # summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    # config = {
    #     'model':{
    #         'sequence_size': 128,
    #         'dropout': 0.2,
    #         'rnn_n_layers': 1,
    #         'rnn_hidden_dim': 128,
    #         'cat_imu_hidden_dim': 128,
    #         'cat_thm_hidden_dim': 128,
    #         'cat_tof_hidden_dim': 128,
    #         'helios_hidden_dim': 128,
    #         'imu':{
    #             'k0':3,
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #         'thm':{
    #             'k0':3,
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #         'tof':{
    #             'k0':3,
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #     },
    #     'imu_features': [0]*20
    # }

    # model = ResNetClassifier2(config)
    # summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    # config = {
    #     'model':{
    #         'sequence_size': 128,
    #         'dropout': 0.2,
    #         'rnn_n_layers': 1,
    #         'rnn_hidden_dim': 128,
    #         'cat_imu_hidden_dim': 128,
    #         'cat_thm_hidden_dim': 128,
    #         'cat_tof_hidden_dim': 128,
    #         'helios_hidden_dim': 128,
    #         'imu':{

    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #         'thm':{

    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #         'tof':{

    #             'k1':3,
    #             'k2':3,
    #             'hidden_dim': 64
    #         },
    #     },
    #     'imu_features': [0]*20
    # }

    # model = ResNetClassifier3(config)
    # summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    # config = {
    #     'model':{
    #         'sequence_size': 128,
    #         'dropout': 0.2,
    #         'rnn_n_layers': 1,
    #         'rnn_hidden_dim': 128,
    #         'cat_imu_hidden_dim': 128,
    #         'cat_thm_hidden_dim': 128,
    #         'cat_tof_hidden_dim': 128,
    #         'helios_hidden_dim': 128,
    #         'imu':{
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #         'thm':{
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #         'tof':{
    #             'k1':3,
    #             'hidden_dim': 64
    #         },
    #     },
    #     'imu_features': [0]*20
    # }

    # model = ResNetClassifier4(config)
    # summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k0':3,
                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
            'thm':{
                'k0':3,
                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
            'tof':{
                'k0':3,
                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [2, 4, 8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }

    }

    model = SeResNetClassifier1(config)
    summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'thm':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'tof':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [2, 4, 8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }
    }

    model = SeResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{

                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
            'thm':{

                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
            'tof':{

                'k1':3,
                'k2':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [2, 4, 8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }
    }

    model = SeResNetClassifier3(config)
    summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k1':3,
                'hidden_dim': 64
            },
            'thm':{
                'k1':3,
                'hidden_dim': 64
            },
            'tof':{
                'k1':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [2, 4, 8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }
    }

    model = SeResNetClassifier4(config)
    summary(model, input_size=[(32, 128, 345+735)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'thm':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'tof':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [2, 4],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }
    }

    model = SeResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 345+700)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'thm':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'tof':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': True
            },
            'q75': {
                'use': True
            },
        }
    }

    model = SeResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 345+35)])  # (batch, C, L, H)

    config = {
        'model':{
            'sequence_size': 128,
            'dropout': 0.2,
            'rnn_n_layers': 1,
            'rnn_hidden_dim': 128,
            'cat_imu_hidden_dim': 128,
            'cat_thm_hidden_dim': 128,
            'cat_tof_hidden_dim': 128,
            'helios_hidden_dim': 128,
            'imu':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'thm':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
            'tof':{
                'k0':3,
                'k1':3,
                'hidden_dim': 64
            },
        },
        'imu_features': [0]*20,
        'tof_blocks': [8],
        'tof':{
            'min':{
                'use': True
            },
            'max': {
                'use': True
            },
            'mean': {
                'use': True
            },
            'median': {
                'use': True
            },
            'std': {
                'use': True
            },
            'q25': {
                'use': False
            },
            'q75': {
                'use': False
            },
        }
    }

    model = SeResNetClassifier2(config)
    summary(model, input_size=[(32, 128, 345+25)])  # (batch, C, L, H)


