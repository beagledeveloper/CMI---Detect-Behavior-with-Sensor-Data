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
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=3//2, bias=True)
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

class ResNetBranch2(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=3//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            Conv1dBlock(64, 64),
            Conv1dBlock(64, 64)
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

class SeResNetBranch1(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, stride=1, padding=3//2, bias=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(64, 64),
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(64, 128),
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

class SeResNetBranch2(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']

        self.layer0 = SeConv1dBlock(input_dim, 64)
        self.dropout0 = nn.Dropout(self.dropout)

        self.layer1 = nn.Sequential(
            SeConv1dBlock(64, 64),
            SeConv1dBlock(64, 64)
        )
        self.dropout1 = nn.Dropout(self.dropout)
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = nn.Sequential(
            SeConv1dBlock(64, 128),
            SeConv1dBlock(128, 128)
        )
        self.dropout2 = nn.Dropout(self.dropout)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        x = self.dropout0(self.layer0(x))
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

class ResNetIMU(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class ResNetTHM(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class ResNetTOF(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x
    
class ResNetHelios(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            Conv1dBlock(self.feature_dim, self.hidden_dim),
            Conv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetIMU(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetTHM(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetTOF(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
        )
        self.dropout1 = nn.Dropout(self.dropout)

    def forward(self, x):
        x = self.dropout1(self.layer1(x))

        return x

class SeResNetHelios(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.feature_dim = input_dim
        self.dropout = config['model']['dropout']
        self.hidden_dim = config['model']['hidden_dim']

        self.layer1 = nn.Sequential(
            SeConv1dBlock(self.feature_dim, self.hidden_dim),
            SeConv1dBlock(self.hidden_dim, self.hidden_dim)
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
        self.n_layers = config['model']['n_layers']
        self.hidden_dim = config['model']['hidden_dim']
        self.imu_feature_dim = len(config['imu_features'])
        self.other_dim = self.imu_feature_dim-10

        self.tof_statistic_feature_nums = 0
        for st_feature, use in config['tof'].items():
            if use:
                self.tof_statistic_feature_nums += 1

        self.tof_feature_dim = 0
        for tof_block in config['tof_blocks']:
            block_nums = 64//(tof_block**2)
            self.tof_feature_dim += (block_nums*self.tof_statistic_feature_nums)


        # Branchの層を追加
        self.acc = ResNetBranch1(input_dim=3, config=config)
        self.acc2 = ResNetBranch1(input_dim=3, config=config)
        self.rot = ResNetBranch1(input_dim=4, config=config)
        self.other = ResNetBranch1(input_dim=self.other_dim, config=config)

        # thmセンサーブランチを追加
        self.thm1 = ResNetBranch1(input_dim=1, config=config)
        self.thm2 = ResNetBranch1(input_dim=1, config=config)
        self.thm3 = ResNetBranch1(input_dim=1, config=config)
        self.thm4 = ResNetBranch1(input_dim=1, config=config)
        self.thm5 = ResNetBranch1(input_dim=1, config=config)

        # tofセンサーブランチを追加
        self.tof1 = ResNetBranch1(input_dim=self.tof_feature_dim, config=config)
        self.tof2 = ResNetBranch1(input_dim=self.tof_feature_dim, config=config)
        self.tof3 = ResNetBranch1(input_dim=self.tof_feature_dim, config=config)
        self.tof4 = ResNetBranch1(input_dim=self.tof_feature_dim, config=config)
        self.tof5 = ResNetBranch1(input_dim=self.tof_feature_dim, config=config)

        # IMUの畳み込み層
        self.imu = ResNetIMU(128*4, config)

        # thmの畳み込み層
        self.thm = ResNetTHM(128*5, config)

        # Tofの畳み込み層
        self.tof = ResNetTOF(128*5, config)

        # Heliosの畳み込み層
        self.helios = ResNetHelios(config['model']['hidden_dim']*3, config)

        # BiLSTM
        self.bigru = nn.GRU(self.hidden_dim, self.hidden_dim, bidirectional=True, batch_first=True, num_layers=self.n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, inputs):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(inputs[:, :, :3].transpose(-1, -2))
        acc2 = self.acc2(inputs[:, :, 3:6].transpose(-1, -2))
        rot = self.rot(inputs[:, :, 6:10].transpose(-1, -2))
        other = self.other(inputs[:, :, 10:10+self.other_dim].transpose(-1, -2))

        thm1 = self.thm1(inputs[:, :, 10+self.other_dim:11+self.other_dim].transpose(-1, -2))
        thm2 = self.thm2(inputs[:, :, 11+self.other_dim:12+self.other_dim].transpose(-1, -2))
        thm3 = self.thm3(inputs[:, :, 12+self.other_dim:13+self.other_dim].transpose(-1, -2))
        thm4 = self.thm4(inputs[:, :, 13+self.other_dim:14+self.other_dim].transpose(-1, -2))
        thm5 = self.thm5(inputs[:, :, 14+self.other_dim:15+self.other_dim].transpose(-1, -2))

        tof1 = self.tof1(inputs[:, :, 15+self.other_dim:15+self.other_dim+self.tof_feature_dim].transpose(-1, -2))
        tof2 = self.tof2(inputs[:, :, 15+self.other_dim+self.tof_feature_dim:15+self.other_dim+self.tof_feature_dim*2].transpose(-1, -2))
        tof3 = self.tof3(inputs[:, :, 15+self.other_dim+self.tof_feature_dim*2:15+self.other_dim+self.tof_feature_dim*3].transpose(-1, -2))
        tof4 = self.tof4(inputs[:, :, 15+self.other_dim+self.tof_feature_dim*3:15+self.other_dim+self.tof_feature_dim*4].transpose(-1, -2))
        tof5 = self.tof5(inputs[:, :, 15+self.other_dim+self.tof_feature_dim*4:15+self.other_dim+self.tof_feature_dim*5].transpose(-1, -2))

        imu = self.imu(torch.cat([acc, acc2, rot, other], dim=1))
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
        self.n_layers = config['model']['n_layers']
        self.hidden_dim = config['model']['hidden_dim']

        # Branchの層を追加
        self.acc = ResNetBranch2(input_dim=3, config=config)
        self.acc2 = ResNetBranch2(input_dim=3, config=config)
        self.rot = ResNetBranch2(input_dim=4, config=config)
        self.other = ResNetBranch2(input_dim=len(config['features'])-10, config=config)

        # IMUの畳み込み層
        self.imu = ResNetIMU(64*4, config)

        # BiLSTM
        self.bigru = nn.GRU(self.hidden_dim, self.hidden_dim, bidirectional=True, batch_first=True, num_layers=self.n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, acc_input, acc_input2, rot_input, other_input):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(acc_input.transpose(-1, -2))
        acc2 = self.acc2(acc_input2.transpose(-1, -2))
        rot = self.rot(rot_input.transpose(-1, -2))
        other = self.other(other_input.transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, other], dim=1)).transpose(-1, -2)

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
        self.n_layers = config['model']['n_layers']
        self.hidden_dim = config['model']['hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch1(input_dim=3, config=config)
        self.acc2 = SeResNetBranch1(input_dim=3, config=config)
        self.rot = SeResNetBranch1(input_dim=4, config=config)
        self.other = SeResNetBranch1(input_dim=len(config['features'])-10, config=config)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(128*4, config)

        # BiLSTM
        self.bigru = nn.GRU(self.hidden_dim, self.hidden_dim, bidirectional=True, batch_first=True, num_layers=self.n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, acc_input, acc_input2, rot_input, other_input):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(acc_input.transpose(-1, -2))
        acc2 = self.acc2(acc_input2.transpose(-1, -2))
        rot = self.rot(rot_input.transpose(-1, -2))
        other = self.other(other_input.transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, other], dim=1)).transpose(-1, -2)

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
        self.n_layers = config['model']['n_layers']
        self.hidden_dim = config['model']['hidden_dim']

        # Branchの層を追加
        self.acc = SeResNetBranch2(input_dim=3, config=config)
        self.acc2 = SeResNetBranch2(input_dim=3, config=config)
        self.rot = SeResNetBranch2(input_dim=4, config=config)
        self.other = SeResNetBranch2(input_dim=len(config['features'])-10, config=config)

        # IMUの畳み込み層
        self.imu = SeResNetIMU(128*4, config)

        # BiLSTM
        self.bigru = nn.GRU(self.hidden_dim, self.hidden_dim, bidirectional=True, batch_first=True, num_layers=self.n_layers, dropout=self.dropout)
        self.gru_dropout = nn.Dropout(self.dropout)

        # Attention
        self.attention = AttentionLayer(self.hidden_dim*2)  # 128*2 for bidirectional

        # Dense layers
        self.dense1 = nn.Linear(self.hidden_dim*2, 256, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(self.dropout)
        
        self.dense2 = nn.Linear(256, 128, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(self.dropout)
        
        self.classifier = nn.Linear(128, 18)

    def forward(self, acc_input, acc_input2, rot_input, other_input):
        # (B, S, D) → (B, D, S) → (B, S', D')
        acc = self.acc(acc_input.transpose(-1, -2))
        acc2 = self.acc2(acc_input2.transpose(-1, -2))
        rot = self.rot(rot_input.transpose(-1, -2))
        other = self.other(other_input.transpose(-1, -2))

        out = self.imu(torch.cat([acc, acc2, rot, other], dim=1)).transpose(-1, -2)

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

    config = {
        'model':{
            'dropout': 0.2,
            'n_layers': 1,
            'sequence_size': 128,
            'hidden_dim': 128
        },
        'imu_features': [0]*24,
        'tof_blocks': [2, 4, 8],
        'tof':{
            'min': True,
            'max': True,
            'mean': True,
            'median': True,
            'std': True,
            'q25': True,
            'q75': True,
        }
    }

    model = ResNetClassifier1(config)
    summary(model, input_size=[(32, 128, 764)])  # (batch, C, L, H)
