import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y.expand_as(x)

class ResidualSECNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_size=2, dropout=0.3, weight_decay=1e-4):
        super().__init__()
        
        # First conv block
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        # Second conv block
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # SE block
        self.se = SEBlock(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        self.pool = nn.MaxPool1d(pool_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        shortcut = self.shortcut(x)
        
        # First conv
        out = F.relu(self.bn1(self.conv1(x)))
        # Second conv
        out = self.bn2(self.conv2(out))
        
        # SE block
        out = self.se(out)
        
        # Add shortcut
        out += shortcut
        out = F.relu(out)
        
        # Pool and dropout
        out = self.pool(out)
        out = self.dropout(out)
        
        return out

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

class ResGRUAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay
        self.gru_n_layers = config['model']['gru_n_layers']
        
        # IMU deep branch
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 3, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True, num_layers=self.gru_n_layers, dropout=0.2)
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
        
        self.classifier = nn.Linear(128, n_classes)
        
    def forward(self, x):
        imu = x[:, :, :self.imu_dim]  # imu only   batch, seq_len, hidden_dim
        imu = imu.transpose(1, 2)  # (batch, imu_dim, seq_len)
        
        # IMU branch
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)
        
        # Concatenate branches
        merged = x1.transpose(1, 2)  # (batch, seq_len, 128)
        
        # BiLSTM
        gru_out, _ = self.bigru(merged)
        gru_out = self.gru_dropout(gru_out)
        
        # Attention
        attended = self.attention(gru_out)
        
        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class ResLSTMAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay
        self.gru_n_layers = config['model']['gru_n_layers']
        
        # IMU deep branch
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 3, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)

        # BiLSTM
        self.bigru = nn.LSTM(128, 128, bidirectional=True, batch_first=True, num_layers=self.gru_n_layers, dropout=0.2)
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
        
        self.classifier = nn.Linear(128, n_classes)
        
    def forward(self, x):
        imu = x[:, :, :self.imu_dim]  # imu only   batch, seq_len, hidden_dim
        imu = imu.transpose(1, 2)  # (batch, imu_dim, seq_len)
        
        # IMU branch
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)
        
        # Concatenate branches
        merged = x1.transpose(1, 2)  # (batch, seq_len, 128)
        
        # BiLSTM
        gru_out, _ = self.bigru(merged)
        gru_out = self.gru_dropout(gru_out)
        
        # Attention
        attended = self.attention(gru_out)
        
        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class DeepResGRUAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay
        self.gru_n_layers = config['model']['gru_n_layers']
        
        # IMU deep branch
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 7, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)
        self.imu_block3 = ResidualSECNNBlock(128, 128, 3, dropout=0.3, weight_decay=weight_decay)

        # BiLSTM
        self.bigru = nn.GRU(128, 128, bidirectional=True, batch_first=True, num_layers=self.gru_n_layers, dropout=0.2)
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
        
        self.classifier = nn.Linear(128, n_classes)
        
    def forward(self, x):
        imu = x[:, :, :self.imu_dim]  # imu only   batch, seq_len, hidden_dim
        imu = imu.transpose(1, 2)  # (batch, imu_dim, seq_len)
        
        # IMU branch
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)
        x1 = self.imu_block3(x1)
        
        # Concatenate branches
        merged = x1.transpose(1, 2)  # (batch, seq_len, 128)
        
        # BiLSTM
        gru_out, _ = self.bigru(merged)
        gru_out = self.gru_dropout(gru_out)
        
        # Attention
        attended = self.attention(gru_out)
        
        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class DeepResLSTMAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay
        self.gru_n_layers = config['model']['gru_n_layers']
        
        # IMU deep branch
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 7, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)
        self.imu_block3 = ResidualSECNNBlock(128, 128, 3, dropout=0.3, weight_decay=weight_decay)

        # BiLSTM
        self.bigru = nn.LSTM(128, 128, bidirectional=True, batch_first=True, num_layers=self.gru_n_layers, dropout=0.2)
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
        
        self.classifier = nn.Linear(128, n_classes)
        
    def forward(self, x):
        imu = x[:, :, :self.imu_dim]  # imu only   batch, seq_len, hidden_dim
        imu = imu.transpose(1, 2)  # (batch, imu_dim, seq_len)
        
        # IMU branch
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)
        x1 = self.imu_block3(x1)
        
        # Concatenate branches
        merged = x1.transpose(1, 2)  # (batch, seq_len, 128)
        
        # BiLSTM
        gru_out, _ = self.bigru(merged)
        gru_out = self.gru_dropout(gru_out)
        
        # Attention
        attended = self.attention(gru_out)
        
        # Dense layers
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)
        
        # Classification
        logits = self.classifier(x)
        return logits

class PositionalEncoding(nn.Module):
    """(batch, seq_len, d_model) 入力用のサイン・コサイン位置埋め込み"""
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # 勾配不要
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        L = x.size(1)
        x = x + self.pe[:L].unsqueeze(0)
        return self.dropout(x)

class ResTransformerAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay

        # 旧: gru_n_layers を流用。必要なら config['model']['transformer_n_layers'] を渡してもOK
        self.enc_n_layers = config['model'].get('transformer_n_layers',
                                                config['model']['gru_n_layers'])
        self.nhead = config['model'].get('nhead', 8)                # 256 を割り切れる値に
        self.ffn_dim = config['model'].get('dim_feedforward', 1024) # FFN 次元
        self.trans_dropout = config['model'].get('transformer_dropout', 0.4)

        # IMU deep branch (元コードそのまま)
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 3, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)

        # ====== Transformer Encoder に置換するブロック ======
        self.pos_encoding = PositionalEncoding(d_model=128, max_len=config['model'].get('max_len', 5000), dropout=0.0)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=self.trans_dropout,
            activation='gelu',
            batch_first=True,   # (B, L, D) をそのまま扱う
            norm_first=True     # Pre-LN 安定化
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.enc_n_layers)
        self.transformer_dropout = nn.Dropout(self.trans_dropout)
        # ================================================

        # Attention（出力次元256は維持）
        self.attention = AttentionLayer(128)

        # Dense layers（元コードそのまま）
        self.dense1 = nn.Linear(128, 128, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.3)

        self.dense2 = nn.Linear(128, 64, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.2)

        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        imu = x[:, :, :self.imu_dim]          # (B, L, imu_dim)
        imu = imu.transpose(1, 2)             # (B, C=imu_dim, L)

        # IMU branch (1D-CNN + SE)
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)

        merged = x1.transpose(1, 2)           # (B, L, 128)

        # ====== Transformer Encoder ======
        z = self.pos_encoding(merged)              # 位置埋め込みを加算
        # パディングがある場合は src_key_padding_mask を渡す実装に拡張してください
        z = self.transformer(z)               # (B, L, 256)
        z = self.transformer_dropout(z)
        # =================================

        # Attention pooling（既存の注意層をそのまま使用）
        attended = self.attention(z)          # (B, 256)

        # Dense → Classifier（元コードと同じ）
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)

        logits = self.classifier(x)           # (B, n_classes)
        return logits

class DeepResTransformerAttentionModel(nn.Module):
    def __init__(self, config, n_classes, weight_decay=1e-4):
        super().__init__()
        self.imu_dim = len(config['features'])
        self.n_classes = n_classes
        self.weight_decay = weight_decay

        # 旧: gru_n_layers を流用。必要なら config['model']['transformer_n_layers'] を渡してもOK
        self.enc_n_layers = config['model'].get('transformer_n_layers',
                                                config['model']['gru_n_layers'])
        self.nhead = config['model'].get('nhead', 8)                # 256 を割り切れる値に
        self.ffn_dim = config['model'].get('dim_feedforward', 1024) # FFN 次元
        self.trans_dropout = config['model'].get('transformer_dropout', 0.4)

        # IMU deep branch (元コードそのまま)
        self.imu_block1 = ResidualSECNNBlock(self.imu_dim, 64, 7, dropout=0.3, weight_decay=weight_decay)
        self.imu_block2 = ResidualSECNNBlock(64, 128, 5, dropout=0.3, weight_decay=weight_decay)
        self.imu_block3 = ResidualSECNNBlock(128, 128, 3, dropout=0.3, weight_decay=weight_decay)

        # ====== Transformer Encoder に置換するブロック ======
        self.pos_encoding = PositionalEncoding(d_model=128, max_len=config['model'].get('max_len', 5000), dropout=0.0)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=self.trans_dropout,
            activation='gelu',
            batch_first=True,   # (B, L, D) をそのまま扱う
            norm_first=True     # Pre-LN 安定化
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.enc_n_layers)
        self.transformer_dropout = nn.Dropout(self.trans_dropout)
        # ================================================

        # Attention（出力次元256は維持）
        self.attention = AttentionLayer(128)

        # Dense layers（元コードそのまま）
        self.dense1 = nn.Linear(128, 128, bias=False)
        self.bn_dense1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.3)

        self.dense2 = nn.Linear(128, 64, bias=False)
        self.bn_dense2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.2)

        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        imu = x[:, :, :self.imu_dim]          # (B, L, imu_dim)
        imu = imu.transpose(1, 2)             # (B, C=imu_dim, L)

        # IMU branch (1D-CNN + SE)
        x1 = self.imu_block1(imu)
        x1 = self.imu_block2(x1)
        x1 = self.imu_block3(x1)

        merged = x1.transpose(1, 2)           # (B, L, 128)

        # ====== Transformer Encoder ======
        z = self.pos_encoding(merged)              # 位置埋め込みを加算
        # パディングがある場合は src_key_padding_mask を渡す実装に拡張してください
        z = self.transformer(z)               # (B, L, 256)
        z = self.transformer_dropout(z)
        # =================================

        # Attention pooling（既存の注意層をそのまま使用）
        attended = self.attention(z)          # (B, 256)

        # Dense → Classifier（元コードと同じ）
        x = F.relu(self.bn_dense1(self.dense1(attended)))
        x = self.drop1(x)
        x = F.relu(self.bn_dense2(self.dense2(x)))
        x = self.drop2(x)

        logits = self.classifier(x)           # (B, n_classes)
        return logits

if __name__ == '__main__':
    from torchinfo import summary

    config = {
        'model':{
            'gru_n_layers':1
        },
        'features': [0]*24
    }
    model = ResGRUAttentionModel(config=config, n_classes=18)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    config = {
            'model':{
                'gru_n_layers':4
            },
            'features': [0]*24
        }
    model = ResGRUAttentionModel(config=config, n_classes=18)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    config = {
        'model':{
            'gru_n_layers':1
        },
        'features': [0]*24
    }
    model = DeepResGRUAttentionModel(config=config, n_classes=18)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    config = {
        'model':{
            'gru_n_layers':1
        },
        'features': [0]*24
    }
    model = DeepResTransformerAttentionModel(config=config, n_classes=18)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)

    config = {
        'model':{
            'gru_n_layers':1
        },
        'features': [0]*24
    }
    model = ResTransformerAttentionModel(config=config, n_classes=18)
    summary(model, input_size=(32, 128, 24))  # (batch, C, H, W)