import os
import numpy as np
import torch
import torch.nn.functional as F
import librosa
import matplotlib.pyplot as plt
from tqdm import tqdm

# 读取你的配置文件（确保 config_classifier.py 在同目录下）
import config_classifier as cfg


def pad_or_trim(x, target_len, stride):
    """
    对一维数据进行截断或补齐，并应用下采样
    """
    x = x.astype(np.float32)
    n = x.shape[-1]
    if n >= target_len:
        y = x[..., -target_len:]
    else:
        pad_width = target_len - n
        y = np.pad(x, (pad_width, 0), mode='constant')
    if stride > 1:
        y = y[..., ::stride]
    return y


def main():
    print(f"Loading L1 from: {cfg.L1_PATH}")
    print(f"Loading L2 from: {cfg.L2_PATH}")

    # 1. 映射你的真实数据
    l1_data = np.load(cfg.L1_PATH, mmap_mode='r')
    l2_data = np.load(cfg.L2_PATH, mmap_mode='r')

    # 确定要保存的文件夹
    save_dir = "gw_visualizations_cqt"
    os.makedirs(save_dir, exist_ok=True)
    print(f"Will save true Q-transform plots to folder: {save_dir}/")

    # 画前 50 个图 (如果数据不足 50 个，就画到最大长度)
    num_plots = min(50, len(l1_data))

    # 物理参数设定
    sr = 4096 // cfg.STRIDE  # 实际进入时频变换的采样率 (默认是 2048)

    for idx in tqdm(range(num_plots), desc="Generating CQT plots"):
        # 读取单个事件数据
        c1 = np.array(l1_data[idx])
        c2 = np.array(l2_data[idx])

        # 2. 预处理 (裁剪/下采样/实例归一化)
        c1 = pad_or_trim(c1, cfg.TARGET_LEN, cfg.STRIDE)
        c2 = pad_or_trim(c2, cfg.TARGET_LEN, cfg.STRIDE)

        # 白化后的数据进行 Instance Norm，有助于统一能量量级
        c1 = (c1 - c1.mean()) / (c1.std() + 1e-8)
        c2 = (c2 - c2.mean()) / (c2.std() + 1e-8)

        # ================= 核心转换：真正的 Q-Transform =================
        # 3. 计算 Constant-Q Transform
        # fmin=20, n_bins=112, bins_per_octave=24 -> 最高频率约 507 Hz
        cqt1 = librosa.cqt(c1, sr=sr, fmin=20.0, n_bins=112, bins_per_octave=24, hop_length=16)
        cqt2 = librosa.cqt(c2, sr=sr, fmin=20.0, n_bins=112, bins_per_octave=24, hop_length=16)

        # 4. 转为对数能量刻度 (dB)
        # ref=np.max 将当前图的最大值设为 0 dB，突出局部特征
        mag1_db = librosa.amplitude_to_db(np.abs(cqt1), ref=np.max)
        mag2_db = librosa.amplitude_to_db(np.abs(cqt2), ref=np.max)

        # 5. 转换为 PyTorch Tensor 并增加 Batch 和 Channel 维度 [1, 1, 112, Time]
        mag1_unsqueezed = torch.tensor(mag1_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        mag2_unsqueezed = torch.tensor(mag2_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        # 6. 时间轴拉伸插值对齐：高度已经是 112，只需把时间轴统一缩放到 224
        mag1_resized = F.interpolate(mag1_unsqueezed, size=(112, 224), mode='bilinear', align_corners=False).squeeze()
        mag2_resized = F.interpolate(mag2_unsqueezed, size=(112, 224), mode='bilinear', align_corners=False).squeeze()

        # 7. 上下垂直拼接 -> [224, 224]
        concat_img = torch.cat([mag1_resized, mag2_resized], dim=0)

        # ================= 绘图 =================
        plt.figure(figsize=(12, 12))

        # --- 第一行：一维时域信号 ---
        plt.subplot(3, 2, 1)
        plt.plot(c1, alpha=0.7)
        plt.title(f"Event {idx}: Real Data L1 (1D)")

        plt.subplot(3, 2, 2)
        plt.plot(c2, alpha=0.7, color='orange')
        plt.title(f"Event {idx}: Real Data L2 (1D)")

        # --- 第二行：单张 Q-Transform 时频图 ---
        # 动态计算对比度范围，截断过低的背景噪声 (-40 dB 以下的噪声不显示)
        vmax1 = torch.max(mag1_resized).item()
        vmin1 = vmax1 - 40
        plt.subplot(3, 2, 3)
        plt.imshow(mag1_resized.numpy(), aspect='auto', origin='lower', cmap='viridis', vmin=vmin1, vmax=vmax1)
        plt.title("L1 CQT Spectrogram (112x224)")
        plt.ylabel("Freq Bin (Q-Transform)")

        vmax2 = torch.max(mag2_resized).item()
        vmin2 = vmax2 - 40
        plt.subplot(3, 2, 4)
        plt.imshow(mag2_resized.numpy(), aspect='auto', origin='lower', cmap='viridis', vmin=vmin2, vmax=vmax2)
        plt.title("L2 CQT Spectrogram (112x224)")

        # --- 第三行：最终拼接的 224x224 图像 ---
        vmax_c = torch.max(concat_img).item()
        vmin_c = vmax_c - 40
        plt.subplot(3, 1, 3)
        plt.imshow(concat_img.numpy(), aspect='auto', origin='lower', cmap='viridis', vmin=vmin_c, vmax=vmax_c)
        plt.title("Vertically Concatenated CQT (224x224)")
        plt.axhline(112, color='red', linestyle='--', linewidth=2, label='Boundary')
        plt.legend(loc="upper right")

        plt.tight_layout()

        # 保存图片
        save_path = os.path.join(save_dir, f"event_{idx:03d}.png")
        plt.savefig(save_path)

        # 及时关闭画布，防止内存耗尽
        plt.close()

    print(f"\nAll {num_plots} CQT plots have been saved successfully to '{save_dir}/'!")


if __name__ == "__main__":
    main()