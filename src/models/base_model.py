# -*- coding: utf-8 -*-
"""
可視化内容:
 1) torchinfo によるレイヤーサマリ (入出力サイズ/パラメータ数)
 2) torchviz(Graphviz) による計算グラフPNG保存

出力:
  - sleep_model_graph.png (計算グラフ)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F  # ← 元コードの不足分
from copy import deepcopy

# ====== モデル定義（ご提示のコードをそのまま再掲） ======

class SEScale(nn.Module):
    def __init__(self, ch: int, r: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(ch, r)
        self.fc2 = nn.Linear(r, ch)

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        h = self.fc1(x)
        h = F.relu(h)
        h = self.fc2(h).sigmoid()
        return h * x


class ResidualGRU(nn.Module):
    def __init__(self, hidden_size: int, n_layers: int = 1, bidirectional: bool = True) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers

        self.gru = nn.GRU(
            hidden_size,
            hidden_size,
            n_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        dir_factor = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * dir_factor, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.PReLU(),
        )

    def forward(self, x, h=None):
        res, _ = self.gru(x, h)
        res = self.fc(res)
        res = res + x
        return res, _

class ResidualLSTM(nn.Module):
    def __init__(self, hidden_size: int, n_layers: int = 1, bidirectional: bool = True) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers

        self.gru = nn.LSTM(
            hidden_size,
            hidden_size,
            n_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        dir_factor = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * dir_factor, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.PReLU(),
        )

    def forward(self, x, h=None):
        res, _ = self.gru(x, h)
        res = self.fc(res)
        res = res + x
        return res, _


class SleepModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        # self.hidden_size = 64
        # self.n_layers = 8
        # self.dropout = 0.1
        # self.kernel_sizes = [11,7,5]
        # self.stride = 2
        self.feature_dim = len(config['features'])
        self.hidden_size = config['model']['hidden_size']
        self.n_layers = config['model']['n_layers']
        self.dropout = config['model']['dropout']
        self.kernel_sizes = config['model']['kernel_sizes']
        self.stride = config['model']['stride']
        
        self.sequence_size = config['model']['sequence_size']

        self.numerical_linear = nn.Sequential(
            SEScale(self.feature_dim, 8),
            nn.Linear(self.feature_dim, self.hidden_size),
            nn.Dropout(self.dropout),
            nn.PReLU(),
        )

        self.input_linear = nn.Sequential(
            SEScale(self.hidden_size, 64),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Dropout(self.dropout),
            nn.PReLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=5, stride=1, padding="same"),
            nn.Dropout(self.dropout),
            nn.PReLU(),
            *[
                nn.Sequential(
                    nn.Conv1d(
                        self.hidden_size,
                        self.hidden_size,
                        kernel_size=kernel_size,
                        stride=self.stride,
                        padding=kernel_size // 2,
                    ),
                    nn.Dropout(self.dropout),
                    nn.PReLU(),
                    nn.Conv1d(
                        self.hidden_size,
                        self.hidden_size,
                        kernel_size=kernel_size,
                        stride=1,
                        padding="same",
                    ),
                    nn.Dropout(self.dropout),
                    nn.PReLU(),
                )
                for kernel_size in self.kernel_sizes
            ],
        )

        self.gru_layers = nn.ModuleList([ResidualGRU(self.hidden_size, n_layers=1, bidirectional=True) for _ in range(self.n_layers)])

        self.gru_to_linear = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, 1),
            nn.PReLU()
        )

        self.output_linear = nn.Sequential(
            nn.Linear(self.sequence_size//(2**len(self.kernel_sizes)), 18)
        )

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        x = self.numerical_linear(x)
        x = self.input_linear(x)
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)

        for gru in self.gru_layers:
            x, _ = gru(x)

        x = self.gru_to_linear(x)
        x = x.squeeze(-1)
        x = self.output_linear(x)

        return x

class SleepLSTMModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        # self.hidden_size = 64
        # self.n_layers = 8
        # self.dropout = 0.1
        # self.kernel_sizes = [11,7,5]
        # self.stride = 2
        self.feature_dim = len(config['features'])
        self.hidden_size = config['model']['hidden_size']
        self.n_layers = config['model']['n_layers']
        self.dropout = config['model']['dropout']
        self.kernel_sizes = config['model']['kernel_sizes']
        self.stride = config['model']['stride']
        
        self.sequence_size = config['model']['sequence_size']

        self.numerical_linear = nn.Sequential(
            SEScale(self.feature_dim, 8),
            nn.Linear(self.feature_dim, self.hidden_size),
            nn.Dropout(self.dropout),
            nn.PReLU(),
        )

        self.input_linear = nn.Sequential(
            SEScale(self.hidden_size, 64),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Dropout(self.dropout),
            nn.PReLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=5, stride=1, padding="same"),
            nn.Dropout(self.dropout),
            nn.PReLU(),
            *[
                nn.Sequential(
                    nn.Conv1d(
                        self.hidden_size,
                        self.hidden_size,
                        kernel_size=kernel_size,
                        stride=self.stride,
                        padding=kernel_size // 2,
                    ),
                    nn.Dropout(self.dropout),
                    nn.PReLU(),
                    nn.Conv1d(
                        self.hidden_size,
                        self.hidden_size,
                        kernel_size=kernel_size,
                        stride=1,
                        padding="same",
                    ),
                    nn.Dropout(self.dropout),
                    nn.PReLU(),
                )
                for kernel_size in self.kernel_sizes
            ],
        )

        self.gru_layers = nn.ModuleList([ResidualLSTM(self.hidden_size, n_layers=1, bidirectional=True) for _ in range(self.n_layers)])

        self.gru_to_linear = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, 1),
            nn.PReLU()
        )

        self.output_linear = nn.Sequential(
            nn.Linear(self.sequence_size//(2**len(self.kernel_sizes)), 18)
        )

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        x = self.numerical_linear(x)
        x = self.input_linear(x)
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)

        for gru in self.gru_layers:
            x, _ = gru(x)

        x = self.gru_to_linear(x)
        x = x.squeeze(-1)
        x = self.output_linear(x)

        return x

if __name__ == '__main__':
    from torchinfo import summary

    # モデル作成（数値入力サイズは例として72を使用）
    numerical_input_size = 7  # acc(3) + rot(4) + thm(5) + tof(60) = 72
    model = SleepModel(numerical_input_size=numerical_input_size).to('cuda')
    
    # ダミー入力データ作成 (batch_size=2, sequence_length=100, features=72)
    batch_size = 32
    sequence_length = 256
    input_tensor = torch.randn(batch_size, sequence_length, numerical_input_size).to('cuda')


    summary(model, input_size=(batch_size, sequence_length, numerical_input_size))  # (batch, C, H, W)