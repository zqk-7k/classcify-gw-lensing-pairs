import numpy as np
import os
import matplotlib.pyplot as plt
import config as cfg  # 自动读取当前 MODEL_TYPE


def main():
    # 1. 路径检查
    print("=" * 70)
    print(f"[Analysis] 当前模型: {cfg.MODEL_TYPE} | 数据模式: {cfg.DATA_MODE}")
    print("-" * 70)

    if not (os.path.exists(cfg.TIME_PATH_1) and os.path.exists(cfg.TIME_PATH_2) and os.path.exists(cfg.TIME_PATH_U)):
        print(f"[Error] 找不到时间文件，请检查 config.py 配置。")
        return

    # 2. 加载所有时间数据 (GPS 起始时间)
    print("[Info] 正在读取所有时间数据进行统计分析...")
    t1_full = np.load(cfg.TIME_PATH_1, mmap_mode='r')
    t2_full = np.load(cfg.TIME_PATH_2, mmap_mode='r')
    tu_full = np.load(cfg.TIME_PATH_U, mmap_mode='r')

    # 提取起始时间 (处理 2D 或 1D 数组)
    t1_all = np.array(t1_full[:, 0] if t1_full.ndim > 1 else t1_full)
    t2_all = np.array(t2_full[:, 0] if t2_full.ndim > 1 else t2_full)
    tu_all = np.array(tu_full[:, 0] if tu_full.ndim > 1 else tu_full)

    # 3. 计算透镜时间差 (Time Delay)
    dt_all = t2_all - t1_all
    dt_days = dt_all / (24 * 3600)  # 转换为天

    # 4. 统计计算函数
    def get_stats(data):
        return {
            "Mean": np.mean(data),
            "Median": np.median(data),
            "Max": np.max(data),
            "Min": np.min(data),
            "Std": np.std(data)
        }

    lensed_stats = get_stats(dt_all)
    unlensed_stats = get_stats(tu_all)

    # 5. 输出统计结果
    print("\n" + "=" * 25 + " 统计摘要 (Summary) " + "=" * 25)
    print(f"【透镜事件时间差 (L2 - L1)】 (Total: {len(dt_all)})")
    print(f"  - 最小值 (Min):    {lensed_stats['Min']:15.4f} s ({lensed_stats['Min'] / (24 * 3600):.4f} days)")
    print(f"  - 最大值 (Max):    {lensed_stats['Max']:15.4f} s ({lensed_stats['Max'] / (24 * 3600):.4f} days)")
    print(f"  - 平均值 (Mean):   {lensed_stats['Mean']:15.4f} s ({lensed_stats['Mean'] / (24 * 3600):.4f} days)")
    print(f"  - 中位数 (Median): {lensed_stats['Median']:15.4f} s ({lensed_stats['Median'] / (24 * 3600):.4f} days)")
    print(f"  - 标准差 (Std):    {lensed_stats['Std']:15.4f} s")

    print(f"\n【非透镜信号起始时间 (GPS)】 (Total: {len(tu_all)})")
    print(f"  - 最小值 (Min):    {unlensed_stats['Min']:20.4f}")
    print(f"  - 最大值 (Max):    {unlensed_stats['Max']:20.4f}")
    print(f"  - 平均值 (Mean):   {unlensed_stats['Mean']:20.4f}")
    print(f"  - 中位数 (Median): {unlensed_stats['Median']:20.4f}")
    print("=" * 70)

    # 6. 输出前 100 个明细
    NUM_SHOW = 100
    print(f"\n>>> 1. 透镜两像时间差明细 (前 {NUM_SHOW} 个)")
    print(f"{'Index':<6} | {'T1 (GPS)':<15} | {'T2 (GPS)':<15} | {'Delay (s)':<12} | {'Delay (Days)':<10}")
    print("-" * 80)
    for i in range(min(NUM_SHOW, len(dt_all))):
        print(f"{i:<6} | {t1_all[i]:<15.2f} | {t2_all[i]:<15.2f} | {dt_all[i]:<12.4f} | {dt_days[i]:<10.4f}")

    # 7. 绘制分布直方图
    plt.figure(figsize=(10, 6))
    # 使用 50 个 bin，绘制天数分布
    n, bins, patches = plt.hist(dt_days, bins=50, color='skyblue', edgecolor='black', alpha=0.7)

    # 标出中位数线
    plt.axvline(lensed_stats['Median'] / (24 * 3600), color='red', linestyle='dashed', linewidth=2,
                label=f"Median: {lensed_stats['Median'] / (24 * 3600):.2f} days")

    plt.xlabel('Time Delay (Days)')
    plt.ylabel('Frequency (Count)')
    plt.title(f'Distribution of Time Delays - Model: {cfg.MODEL_TYPE}')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # 保存图片
    save_path = f'time_delay_dist_{cfg.MODEL_TYPE.lower()}.png'
    plt.savefig(save_path)
    print(f"\n[Plot] 分布直方图已保存至: {save_path}")


if __name__ == "__main__":
    main()