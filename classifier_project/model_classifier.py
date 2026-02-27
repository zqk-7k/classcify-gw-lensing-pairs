# model_classifier.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import config_classifier as cfg


# ================= Snake Activation =================
class Snake(nn.Module):
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha))

    def forward(self, x):
        alpha = self.alpha
        return x + (1.0 / (alpha + 1e-9)) * torch.pow(torch.sin(alpha * x), 2)


# ================= Residual Block =================
class PeriodicResBlock(nn.Module):
    def __init__(self, dim, kernel_size=15, alpha=1.0):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.BatchNorm1d(dim)
        self.act1 = Snake(dim, alpha)

        self.conv2 = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.BatchNorm1d(dim)
        self.act2 = Snake(dim, alpha)

    def forward(self, x):
        res = x
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = x + res
        x = self.act2(x)
        return x


# ================= Classifier Model =================
class BinaryPeriodicResNet1D(nn.Module):
    def __init__(self, d_model=128, width_scale=1.0):
        super().__init__()

        # 输入通道固定为 2 (Signal 1 + Signal 2)
        in_channels = 2
        base = int(32 * width_scale)

        print(f"[Model] BinaryPeriodicResNet1D | In={in_channels} | Base={base}")

        # 1. Stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(base),
            Snake(base),
            nn.MaxPool1d(2)
        )

        # 2. Stages
        self.stage1 = nn.Sequential(
            nn.Conv1d(base, base * 2, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(base * 2),
            Snake(base * 2),
            PeriodicResBlock(base * 2, kernel_size=11)
        )

        self.stage2 = nn.Sequential(
            nn.Conv1d(base * 2, base * 4, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(base * 4),
            Snake(base * 4),
            PeriodicResBlock(base * 4, kernel_size=9)
        )

        self.stage3 = nn.Sequential(
            nn.Conv1d(base * 4, base * 8, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(base * 8),
            Snake(base * 8),
            PeriodicResBlock(base * 8, kernel_size=7)
        )

        # 3. Binary Classification Head
        # 输出 1 个值 (Logit) 而不是 Embedding
        final_ch = base * 8
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(final_ch, d_model),
            Snake(d_model),
            nn.Dropout(0.2),
            nn.Linear(d_model, 1)  # Output scalar for BCE
        )

    def forward(self, x):
        # x shape: [B, 2, L]
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        logits = self.head(x)  # [B, 1]
        return logits