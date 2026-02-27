import numpy as np
import scipy.signal.windows as windows
from tqdm import tqdm
import os
import time


# ==============================================================================
# 1. 核心计算函数 (保持不变)
# ==============================================================================
def calculate_mismatch(h1, h2, fs=4096, f_min=20.0, psd=None):
    """
    计算两个引力波信号的 Mismatch = 1 - Match
    """
    N = len(h1)
    # 1. 加窗
    win = windows.tukey(N, alpha=0.1)
    h1_win = h1 * win
    h2_win = h2 * win

    # 2. FFT
    hf1 = np.fft.rfft(h1_win)
    hf2 = np.fft.rfft(h2_win)
    freqs = np.fft.rfftfreq(N, d=1 / fs)

    # 3. PSD 处理
    mask = (freqs >= f_min) & (freqs <= fs / 2)
    inv_psd = np.zeros_like(freqs)
    if psd is None:
        inv_psd[mask] = 1.0
    else:
        inv_psd[mask] = 1.0 / psd[mask]

    # 4. 计算模长
    norm1_sq = 4 * np.sum((np.abs(hf1) ** 2) * inv_psd)
    norm2_sq = 4 * np.sum((np.abs(hf2) ** 2) * inv_psd)
    norm_factor = np.sqrt(norm1_sq * norm2_sq)

    if norm_factor == 0:
        return 1.0

    # 5. 复数互相关
    product = hf1 * np.conj(hf2) * inv_psd
    full_spec = np.zeros(N, dtype=np.complex128)
    full_spec[:len(product)] = product
    cross_corr_complex = np.fft.ifft(full_spec) * N * 4

    # 6. 最大化
    match_val = np.max(np.abs(cross_corr_complex)) / norm_factor
    if match_val > 1.0: match_val = 1.0

    return 1.0 - match_val


# ==============================================================================
# 2. 基础测试执行器 (一对一)
# ==============================================================================
def run_batch_test(test_name, path1, path2, index_mapper, count=100):
    """场景1-3使用的一对一测试"""
    print(f"\n{'=' * 20} [Test] {test_name} {'=' * 20}")
    if not os.path.exists(path1) or not os.path.exists(path2):
        print(f"[Error] File not found: {path1} or {path2}")
        return

    try:
        d1 = np.load(path1, mmap_mode='r')
        d2 = np.load(path2, mmap_mode='r')
    except Exception as e:
        print(f"[Error] Load failed: {e}")
        return

    mismatches = []
    for i in tqdm(range(count), desc="Calculating"):
        idx1, idx2 = index_mapper(i)
        if idx1 >= len(d1) or idx2 >= len(d2): continue
        w1, w2 = np.array(d1[idx1]), np.array(d2[idx2])
        mismatches.append(calculate_mismatch(w1, w2))

    print_stats(test_name, np.array(mismatches))


# ==============================================================================
# 3. [新增] 场景4执行器 (一对多平均)
# ==============================================================================
def run_averaged_one_vs_many(test_name, path_lens, path_rand, count_lens=100, count_rand=100):
    """
    场景4专用：
    取前 count_lens 个透镜信号。
    每个透镜信号与前 count_rand 个随机非透镜信号计算 mismatch，取平均值。
    最终返回 count_lens 个平均值。
    """
    print(f"\n{'=' * 20} [Test Scenario 4] {test_name} {'=' * 20}")
    print(f"Logic: 1 Lens vs {count_rand} Randoms (Average) | Repeating for {count_lens} Lenses")

    if not os.path.exists(path_lens) or not os.path.exists(path_rand):
        print(f"[Error] File not found.")
        return

    try:
        # 使用 mmap
        d_lens = np.load(path_lens, mmap_mode='r')
        d_rand = np.load(path_rand, mmap_mode='r')
    except Exception as e:
        print(f"[Error] Load failed: {e}")
        return

    # 预加载随机信号到内存以加速 (如果内存允许)
    # 100个随机信号占内存很小 (100 * 98304 * 8 bytes ≈ 75MB)，可以全读进来
    # 这样避免内层循环反复读磁盘
    print(f"Pre-loading {count_rand} random signals to RAM for speed...")
    rand_pool = []
    for j in range(count_rand):
        if j < len(d_rand):
            rand_pool.append(np.array(d_rand[j]))

    if len(rand_pool) < count_rand:
        print(f"[Warn] Not enough random signals! Using {len(rand_pool)}")

    avg_mismatches = []

    # 外层循环：遍历透镜信号
    # total calculations = count_lens * len(rand_pool)
    start_time = time.time()

    for i in tqdm(range(count_lens), desc="Proc Lenses"):
        if i >= len(d_lens): break

        w_lens = np.array(d_lens[i])  # 当前透镜信号

        # 内层循环：计算与所有随机信号的 mismatch
        current_mismatches = []
        for w_rand in rand_pool:
            mm = calculate_mismatch(w_lens, w_rand)
            current_mismatches.append(mm)

        # 计算当前透镜信号的平均 mismatch
        if current_mismatches:
            avg_val = np.mean(current_mismatches)
            avg_mismatches.append(avg_val)

    # 打印统计结果
    print_stats(test_name, np.array(avg_mismatches))
    print(f"Time Elapsed: {time.time() - start_time:.1f}s")


# ==============================================================================
# 4. 辅助：打印统计信息
# ==============================================================================
def print_stats(name, arr):
    print(f"\n>>> Results for {name} (Count: {len(arr)})")
    if len(arr) == 0:
        print("No results.")
        return
    print(f"Stats:")
    print(f"  Max:    {np.max(arr):.6f}")
    print(f"  Min:    {np.min(arr):.6f}")
    print(f"  Mean:   {np.mean(arr):.6f}")
    print(f"  Median: {np.median(arr):.6f}")

    print("\nFull Array Dump:")
    with np.printoptions(threshold=np.inf, linewidth=120, precision=6, suppress=True):
        print(arr)
    print("-" * 60)


# ==============================================================================
# 5. 主程序
# ==============================================================================
# 根目录配置
ROOT_PM = "/root/autodl-tmp/qkzhang/PM_data_0123"
ROOT_SIS = "/root/autodl-tmp/qkzhang/SIS_data_0123"
ROOT_UNL = "/root/autodl-tmp/qkzhang/Unlensed_data_0123"

# 路径字典
P = {
    # PM
    "PM_L1_h": os.path.join(ROOT_PM, "PM_h_strain_1.npy"),
    "PM_L1_d": os.path.join(ROOT_PM, "PM_data_strain_1.npy"),
    "PM_L2_h": os.path.join(ROOT_PM, "PM_h_strain_2.npy"),
    "PM_L2_d": os.path.join(ROOT_PM, "PM_data_strain_2.npy"),
    "PM_Sim1_h": os.path.join(ROOT_PM, "test_PM_h_strain_1.npy"),
    "PM_Sim1_d": os.path.join(ROOT_PM, "test_PM_data_strain_1.npy"),
    "PM_Sim2_h": os.path.join(ROOT_PM, "test_PM_h_strain_2.npy"),
    "PM_Sim2_d": os.path.join(ROOT_PM, "test_PM_data_strain_2.npy"),
    # SIS
    "SIS_L1_h": os.path.join(ROOT_SIS, "SIS_h_strain_1.npy"),
    "SIS_L1_d": os.path.join(ROOT_SIS, "SIS_data_strain_1.npy"),
    "SIS_L2_h": os.path.join(ROOT_SIS, "SIS_h_strain_2.npy"),
    "SIS_L2_d": os.path.join(ROOT_SIS, "SIS_data_strain_2.npy"),
    "SIS_Sim1_h": os.path.join(ROOT_SIS, "test_SIS_h_strain_1.npy"),
    "SIS_Sim1_d": os.path.join(ROOT_SIS, "test_SIS_data_strain_1.npy"),
    "SIS_Sim2_h": os.path.join(ROOT_SIS, "test_SIS_h_strain_2.npy"),
    "SIS_Sim2_d": os.path.join(ROOT_SIS, "test_SIS_data_strain_2.npy"),
    # Random
    "Rand_h": os.path.join(ROOT_UNL, "unlensed_h_strain.npy"),
    "Rand_d": os.path.join(ROOT_UNL, "unlensed_data_strain.npy"),
}

if __name__ == "__main__":
    # 配置
    TEST_COUNT = 100  # 场景1-3的测试数量
    SCENARIO4_LENS_COUNT = 100  # 场景4：测试多少个透镜信号
    SCENARIO4_RAND_COUNT = 100  # 场景4：每个透镜信号对比多少个随机信号


    # 警告：总计算量 = LENS_COUNT * RAND_COUNT

    # 索引映射
    def map_lensed_pair(i): return i, i


    def map_lensed_sim(i): return i, 2 * i


    def map_random(i): return 2 * i, 2 * i + 1


    # --- 场景 1: 透镜两像自相关 ---
    print("\n########## SCENARIO 1: Lensed Pairs ##########")
    run_batch_test("PM Pure (L1 vs L2)", P["PM_L1_h"], P["PM_L2_h"], map_lensed_pair, TEST_COUNT)
    # ... (您可以保留之前的含噪或其他模型测试) ...

    # --- 场景 2: 透镜 vs 相似 ---
    print("\n########## SCENARIO 2: Lensed vs Similar ##########")
    run_batch_test("PM Pure (L1 vs Sim1)", P["PM_L1_h"], P["PM_Sim1_h"], map_lensed_sim, TEST_COUNT)
    # ...

    # --- 场景 3: 完全随机 ---
    print("\n########## SCENARIO 3: Random Pairs ##########")
    run_batch_test("Random Pure", P["Rand_h"], P["Rand_h"], map_random, TEST_COUNT)

    # =================================================================
    # SCENARIO 4: 透镜像 vs 完全随机非透镜 (1 vs N Average)
    # =================================================================
    print("\n########## SCENARIO 4: Lensed vs Random (Averaged) ##########")
    print(f"Config: {SCENARIO4_LENS_COUNT} Lenses x {SCENARIO4_RAND_COUNT} Randoms")

    # --- PM ---
    # 像 1
    run_averaged_one_vs_many("PM Pure (L1 vs Random)", P["PM_L1_h"], P["Rand_h"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    run_averaged_one_vs_many("PM Noisy (L1 vs Random)", P["PM_L1_d"], P["Rand_d"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    # 像 2
    run_averaged_one_vs_many("PM Pure (L2 vs Random)", P["PM_L2_h"], P["Rand_h"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    run_averaged_one_vs_many("PM Noisy (L2 vs Random)", P["PM_L2_d"], P["Rand_d"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)

    # --- SIS ---
    # 像 1
    run_averaged_one_vs_many("SIS Pure (L1 vs Random)", P["SIS_L1_h"], P["Rand_h"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    run_averaged_one_vs_many("SIS Noisy (L1 vs Random)", P["SIS_L1_d"], P["Rand_d"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    # 像 2
    run_averaged_one_vs_many("SIS Pure (L2 vs Random)", P["SIS_L2_h"], P["Rand_h"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)
    run_averaged_one_vs_many("SIS Noisy (L2 vs Random)", P["SIS_L2_d"], P["Rand_d"], SCENARIO4_LENS_COUNT,
                             SCENARIO4_RAND_COUNT)

    print("\nAll tests finished.")