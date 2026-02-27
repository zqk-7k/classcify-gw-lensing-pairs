import os

# ✅ 解决 OpenMP 冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import time
from numpy.fft import rfft, irfft

# 导入您提供的模块
import data
import dataset_loader


# ==========================================
# 核心算法：Mismatch 计算 (保持不变)
# ==========================================
def normalize_waveform(w):
    norm = np.linalg.norm(w)
    if norm < 1e-12: return w
    return w / norm


def calc_mismatch_shift_invariant(w1, w2):
    """位移不变 Mismatch (FFT加速)"""
    n = min(len(w1), len(w2))
    w1_n = normalize_waveform(w1[:n])
    w2_n = normalize_waveform(w2[:n])

    n_fft = 2 * n
    # FFT 互相关
    corr = irfft(rfft(w1_n, n=n_fft) * np.conj(rfft(w2_n, n=n_fft)), n=n_fft)
    max_match = np.max(np.abs(corr))
    return 1.0 - min(1.0, max(0.0, max_match))


# ==========================================
# 新增功能：统计透镜对内部 (L1 vs L2) 的 Mismatch
# ==========================================
def analyze_lensed_pairs(title, l1_data, l2_data, limit=10):
    """
    统计像1和像2之间的 Mismatch (一对一)
    """
    print(f"\n{'=' * 20} {title} (L1 vs L2) {'=' * 20}")

    L1_waves = l1_data[0][:limit]
    L2_waves = l2_data[0][:limit]

    count = min(len(L1_waves), len(L2_waves))
    print(f"-> 统计数量: {count} 对")

    if count == 0:
        return

    mismatches = []

    print(f"\n[像1 vs 像2 详细分析]")
    print(f"{'Pair ID':<8} | {'Mismatch':<12} | {'Status'}")
    print("-" * 40)

    for i in range(count):
        # 计算对应的一对 L1 和 L2 的 Mismatch
        m = calc_mismatch_shift_invariant(L1_waves[i], L2_waves[i])
        mismatches.append(m)

        # 状态：如果 > 0.01 说明有显著波形差异（如相位偏移）
        status = "🔹 有差异" if m > 0.01 else "🔸 极相似"
        print(f"{i:<8} | {m:.6f}     | {status}")

    vals = np.array(mismatches)
    v_min, v_mean, v_max = np.min(vals), np.mean(vals), np.max(vals)

    print("\n[透镜对内部差异统计]")
    print(f"Min (最像): {v_min:.6f}")
    print(f"Mean(平均): {v_mean:.6f}")
    print(f"Max (最异): {v_max:.6f}")

    if v_mean < 0.001:
        print("💡 结论: L1和L2波形几乎完全一致 (仅振幅/时间不同)。")
    elif v_mean < 0.1:
        print("💡 结论: L1和L2存在轻微波形差异 (可能存在相位偏移)。")
    else:
        print("💡 结论: L1和L2波形差异显著 (强相位偏移或波形畸变)。")


# ==========================================
# 原有逻辑：透镜 vs 背景噪音
# ==========================================
def analyze_group(title, lensed_data, unlensed_data, limit_lensed=10):
    print(f"\n{'=' * 20} {title} (Lens vs Noise) {'=' * 20}")

    L_waves = lensed_data[0][:limit_lensed]
    U_waves = unlensed_data[0]

    N_lens = len(L_waves)
    N_noise = len(U_waves)

    print(f"-> 透镜样本 (Needles): {N_lens}")
    print(f"-> 背景样本 (Haystack): {N_noise}")

    if N_lens == 0 or N_noise == 0:
        return

    lens_stats = []

    print("\n[逐个透镜分析 (Shift-Invariant Mismatch)]")
    print(f"{'ID':<3} | {'Min (最险)':<12} | {'Mean (平均)':<12} | {'Max (最远)':<12} | {'Status'}")
    print("-" * 65)

    for i, l_wave in enumerate(L_waves):
        current_lens_mismatches = []
        for u_wave in U_waves:
            m_s = calc_mismatch_shift_invariant(l_wave, u_wave)
            current_lens_mismatches.append(m_s)

        vals = np.array(current_lens_mismatches)
        v_min, v_mean, v_max = np.min(vals), np.mean(vals), np.max(vals)
        lens_stats.append([v_min, v_mean, v_max])

        status = "🔴 撞车" if v_min < 0.01 else "🟢 良好"
        print(f"{i:<3} | {v_min:.6f}     | {v_mean:.6f}     | {v_max:.6f}     | {status}")

    lens_stats = np.array(lens_stats)
    avg_min = np.mean(lens_stats[:, 0])
    avg_mean = np.mean(lens_stats[:, 1])
    abs_min = np.min(lens_stats[:, 0])

    print("\n[透镜组汇总摘要]")
    print(f"1. 平均最险 Mismatch (Avg Min):  {avg_min:.6f}")
    print(f"2. 平均整体 Mismatch (Avg Mean): {avg_mean:.6f}")
    print(f"3. 绝对最险 Mismatch (Abs Min):  {abs_min:.6f}")


# ==========================================
# 主程序
# ==========================================
def main():
    # 设定读取数量
    LIMIT_LENS = 100  # 用更多的样本看分布
    LIMIT_UNL = 1000

    # ==========================================
    # 第一部分：统计正样本内部差异 (L1 vs L2)
    # ==========================================
    print("\n" + "#" * 60)
    print("STEP 1: 正样本内部差异统计 (Intrinsic Mismatch)")
    print("#" * 60)

    # 1. PM L1 vs L2
    print("Loading PM Pairs...")
    pm_l1 = dataset_loader.load_pm_l1(limit=LIMIT_LENS)
    pm_l2 = dataset_loader.load_pm_l2(limit=LIMIT_LENS)
    analyze_lensed_pairs("PM Model Pair Analysis", pm_l1, pm_l2, limit=LIMIT_LENS)

    # 2. SIS L1 vs L2
    print("\nLoading SIS Pairs...")
    sis_l1 = dataset_loader.load_sis_l1(limit=LIMIT_LENS)
    sis_l2 = dataset_loader.load_sis_l2(limit=LIMIT_LENS)
    analyze_lensed_pairs("SIS Model Pair Analysis", sis_l1, sis_l2, limit=LIMIT_LENS)

    # ==========================================
    # 第二部分：统计负样本差异 (Lens vs Noise)
    # ==========================================
    print("\n\n" + "#" * 60)
    print("STEP 2: 负样本混淆统计 (Lens vs Noise)")
    print("#" * 60)

    # 这里只需要取 L1 做代表即可
    # 3. PM Lensed vs Similar Unlensed
    pm_unlensed = dataset_loader.load_pm_unlensed_sim(limit=LIMIT_UNL)
    analyze_group("Dataset 1: PM Intrinsic Noise (PM vs Sim-U)", pm_l1, pm_unlensed, limit_lensed=10)

    # 4. SIS Lensed vs Similar Unlensed
    sis_unlensed = dataset_loader.load_sis_unlensed_sim(limit=LIMIT_UNL)
    analyze_group("Dataset 2: SIS Intrinsic Noise (SIS vs Sim-U)", sis_l1, sis_unlensed, limit_lensed=10)

    # 5. PM Lensed vs General Noise
    gen_unlensed_X, gen_unlensed_m = dataset_loader.load_general_unlensed_all(limit=LIMIT_UNL)
    gen_unlensed = (gen_unlensed_X, gen_unlensed_m)
    analyze_group("Dataset 3: Independent Noise (PM vs Gen-U)", pm_l1, gen_unlensed, limit_lensed=10)


if __name__ == "__main__":
    main()