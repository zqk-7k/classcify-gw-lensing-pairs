# model_classifier.py
import torch
import torch.nn as nn
import config_classifier as cfg


# ================= Snake Activation =================
class Snake(nn.Module):
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha))

    def forward(self, x):
        alpha = self.alpha
        return x + (1.0 / (alpha + 1e-9)) * torch.pow(torch.sin(alpha * x), 2)


# ================= 1D SE-Block (通道注意力) =================
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = x.mean(dim=2)  # 全局平均池化
        y = self.fc(y).view(b, c, 1)
        return x * y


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

        # 引入 SE 注意力机制
        self.se = SEBlock1D(dim)

    def forward(self, x):
        res = x
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = self.se(x)  # 激活重要通道，抑制噪声通道
        x = x + res
        x = self.act2(x)
        return x


# ================= Siamese Classifier Model =================
class BinaryPeriodicResNet1D(nn.Module):
    def __init__(self, d_model=128, width_scale=1.0):
        super().__init__()

        # 孪生分支：输入通道改为 1，两个信号独立进入网络
        base = int(32 * width_scale)
        print(f"[Model] Siamese BinaryPeriodicResNet1D | Branch In=1 | Base={base}")

        # 权重共享的骨干网络
        self.branch = nn.Sequential(
            nn.Conv1d(1, base, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(base),
            Snake(base),
            nn.MaxPool1d(2),

            nn.Conv1d(base, base * 2, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(base * 2),
            Snake(base * 2),
            PeriodicResBlock(base * 2, kernel_size=11),

            nn.Conv1d(base * 2, base * 4, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(base * 4),
            Snake(base * 4),
            PeriodicResBlock(base * 4, kernel_size=9),

            nn.Conv1d(base * 4, base * 8, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(base * 8),
            Snake(base * 8),
            PeriodicResBlock(base * 8, kernel_size=7)
        )

        # 多尺度池化：既看整体(Avg)，也抓极值(Max)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # Head 层
        final_ch = base * 8 * 2  # avg 和 max 拼接后维度翻倍
        combined_ch = final_ch * 2  # 绝对差和哈达玛积拼接

        self.head = nn.Sequential(
            nn.Linear(combined_ch, d_model),
            Snake(d_model),
            nn.Dropout(0.3),  # 调大 Dropout 防止过拟合
            nn.Linear(d_model, 1)
        )

    def forward(self, x):
        # x shape: [B, 2, L]
        x1 = x[:, 0:1, :]  # L1 信号 [B, 1, L]
        x2 = x[:, 1:2, :]  # L2 信号 [B, 1, L]

        # 提取各自的特征
        f1 = self.branch(x1)
        f2 = self.branch(x2)

        # 池化并展平
        f1_vec = torch.cat([self.avg_pool(f1).squeeze(-1), self.max_pool(f1).squeeze(-1)], dim=1)
        f2_vec = torch.cat([self.avg_pool(f2).squeeze(-1), self.max_pool(f2).squeeze(-1)], dim=1)

        # 孪生特征交互：绝对差异 + 哈达玛积
        diff = torch.abs(f1_vec - f2_vec)
        mult = f1_vec * f2_vec
        combined = torch.cat([diff, mult], dim=1)

        logits = self.head(combined)  # [B, 1]
        return logits