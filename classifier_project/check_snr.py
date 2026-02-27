import numpy as np
import os

# ================= 配置路径 =================
# 根据你的描述设定的绝对路径
DATA_ROOT = "/root/autodl-tmp/qkzhang"
DIR_NAME = "SIS_data_0123"

# L1 (透镜像1)
P_L1_NOISY = os.path.join(DATA_ROOT, DIR_NAME, "SIS_data_strain_1.npy")  # Signal + Noise
P_L1_PURE = os.path.join(DATA_ROOT, DIR_NAME, "SIS_h_strain_1.npy")  # Signal Only

# L2 (透镜像2)
P_L2_NOISY = os.path.join(DATA_ROOT, DIR_NAME, "SIS_data_strain_2.npy")
P_L2_PURE = os.path.join(DATA_ROOT, DIR_NAME, "SIS_h_strain_2.npy")


def calc_rms_snr(path_noisy, path_pure, label="L1"):
    print(f"\n[{label}] Processing...")
    print(f"  -> Loading Noisy: {path_noisy}")
    print(f"  -> Loading Pure:  {path_pure}")

    if not (os.path.exists(path_noisy) and os.path.exists(path_pure)):
        print(f"  [Error] File not found for {label}")
        return None

    # 使用 mmap_mode='r' 节省内存，但在计算时会自动读取
    # 也可以直接 load，视内存大小而定
    try:
        d_noisy = np.load(path_noisy, mmap_mode='r')
        d_pure = np.load(path_pure, mmap_mode='r')
    except Exception as e:
        print(f"  [Error] Load failed: {e}")
        return None

    # 确保形状一致
    if d_noisy.shape != d_pure.shape:
        print(f"  [Error] Shape mismatch: {d_noisy.shape} vs {d_pure.shape}")
        return None

    N = d_noisy.shape[0]
    snr_list = []

    # 为了避免一次性把几十G读入内存，我们分批处理或者逐个处理
    # 这里为了速度和内存平衡，分批处理
    BATCH_SIZE = 1000
    print(f"  -> Calculating SNR for {N} events...")

    for i in range(0, N, BATCH_SIZE):
        end = min(i + BATCH_SIZE, N)

        # 读取这一批数据到内存
        batch_noisy = d_noisy[i:end].astype(np.float64)  # 用 float64 防止溢出
        batch_pure = d_pure[i:end].astype(np.float64)

        # 1. 计算噪声: Noise = (Signal+Noise) - Signal
        batch_noise = batch_noisy - batch_pure

        # 2. 计算 RMS (Root Mean Square)
        # axis=1 表示在时间轴上计算
        rms_signal = np.sqrt(np.mean(batch_pure ** 2, axis=1))
        rms_noise = np.sqrt(np.mean(batch_noise ** 2, axis=1))

        # 3. 计算比值 (SNR)
        # 加一个极小值 eps 防止除以 0
        eps = 1e-12
        batch_snr = rms_signal / (rms_noise + eps)

        snr_list.extend(batch_snr)

    snr_arr = np.array(snr_list)
    return snr_arr


def print_stats(snr_data, label):
    if snr_data is None or len(snr_data) == 0:
        return

    print(f"\n>>> {label} Signal/Noise Ratio (RMS) Statistics:")
    print(f"  - Mean (均值):   {np.mean(snr_data):.4f}")
    print(f"  - Median (中位数): {np.median(snr_data):.4f}")
    print(f"  - Max (最大值):    {np.max(snr_data):.4f}")
    print(f"  - Min (最小值):    {np.min(snr_data):.4f}")

    # 额外：分贝 (dB) 统计，物理上常用
    # SNR_dB = 20 * log10(SNR_amplitude)
    snr_db = 20 * np.log10(snr_data + 1e-12)
    print(f"  - Mean (dB):     {np.mean(snr_db):.2f} dB")


def main():
    # 计算 L1
    snr_l1 = calc_rms_snr(P_L1_NOISY, P_L1_PURE, "L1")
    print_stats(snr_l1, "L1")

    # 计算 L2
    snr_l2 = calc_rms_snr(P_L2_NOISY, P_L2_PURE, "L2")
    print_stats(snr_l2, "L2")


if __name__ == "__main__":
    main()