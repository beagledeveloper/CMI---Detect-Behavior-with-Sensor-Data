import torch.nn as nn
import torch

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


class SleepModel(nn.Module):
    def __init__(self, numerical_input_size: int, categorical_input_size: int) -> None:
        super().__init__()
        self.embedding_size = 32
        self.hidden_size = 64
        self.n_layers = 8
        self.dropout = 0.1
        self.kernel_sizes = [11, 7, 5]
        self.stride = 2

        self.category_embeddings = nn.ModuleList([nn.Embedding(128, self.embedding_size, padding_idx=0) for _ in range(categorical_input_size)])
        self.numerical_linear = nn.Sequential(
            SEScale(numerical_input_size, 8),
            nn.Linear(numerical_input_size, self.hidden_size),
            nn.Dropout(self.dropout),
            nn.PReLU(),
        )
        input_size = self.embedding_size * categorical_input_size + self.hidden_size
        self.input_linear = nn.Sequential(
            SEScale(input_size, 64),
            nn.Linear(input_size, self.hidden_size),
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

        self.dconv = nn.Sequential(
            *[
                nn.Sequential(
                    nn.ConvTranspose1d(
                        self.hidden_size,
                        self.hidden_size,
                        kernel_size=kernel_size,
                        stride=self.stride,
                        padding=kernel_size // 2,
                        output_padding=1,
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
                for kernel_size in reversed(self.kernel_sizes)
            ]
        )

        self.output_linear = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.PReLU(),
            nn.Linear(self.hidden_size, 32),
            nn.Dropout(self.dropout),
            nn.PReLU(),
            nn.Linear(32, 2),
        )
        self.output_scale_factor = nn.Parameter(torch.zeros(1, dtype=torch.float))

    def forward(self, num_x: torch.FloatTensor) -> torch.FloatTensor:
        num_x = self.numerical_linear(num_x)

        x = num_x
        x = self.input_linear(x)
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)

        for gru in self.gru_layers:
            x, _ = gru(x)

        x = self.dconv(x.transpose(-1, -2)).transpose(-1, -2)
        x = self.output_linear(x)
        return x * self.output_scale_factor.exp()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device