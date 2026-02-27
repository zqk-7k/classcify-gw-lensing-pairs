# config.py

# === 路径配置 ===

# L1_PATH = "./pm/lensed_data_1.npz"         # pm透镜像1
# L2_PATH = "./pm/lensed_data_2.npz"         # 透镜像2
# UNL_PATHS = [
#     "./pm/unlensed_events_data_0.npz",
# ]
# OUT_DIR = "./runs/siamese_split_pm"

# L1_PATH = "./sis/lensed_data_1.npz"         # sis透镜像1
# L2_PATH = "./sis/lensed_data_2.npz"         # 透镜像2
# UNL_PATHS = [
#     "./sis/unlensed_events_data_0.npz",
# ]
#
# DATA_ROOT = "/root/autodl-tmp/qkzhang/"
#
# # L1_PATH = f"{DATA_ROOT}/PM_data_0123/PM_data_strain_1.npy"         # 像1:data+noise
# # L2_PATH = f"{DATA_ROOT}/PM_data_0123/PM_data_strain_2.npy"         # 像2:data+noise
#
# L1_PATH = f"{DATA_ROOT}/SIS_data_0123/SIS_h_strain_1.npy"         # 像1:data
# L2_PATH = f"{DATA_ROOT}/SIS_data_0123/SIS_h_strain_2.npy"         # 像2:data
#
# # L1_PATH = "/root/autodl-tmp/qkzhang/old_data/sis/lensed_data_1.npz"         # sis透镜像1
# # L2_PATH = "/root/autodl-tmp/qkzhang/old_data/sis/lensed_data_2.npz"         # 透镜像2
# # UNL_PATHS = [
# #     "/root/autodl-tmp/qkzhang/old_data/sis/unlensed_events_data_0.npz",
# # ]
# UNL_PATHS = [
#     # f"{DATA_ROOT}/Unlensed_data_0123/unlensed_data_strain.npy",
#     f"{DATA_ROOT}/Unlensed_data_0123/unlensed_h_strain.npy",
#     # f"{DATA_ROOT}/Unlensed_data_0123/test_PM_data_strain_2.npy",
#     # 或者 f"{DATA_ROOT}/unlensed_data_strain.npy"
# ]
#
# # OUT_DIR = "./runs/siamese_split_pm"     #data+noise
# OUT_DIR = "./runs/siamese_split_sis_pure"         #data

import os

# === 【新增】通道控制开关 ===
USE_HILBERT = False
USE_DDP      = True   # 开启分布式训练
N_GPUS       = 4      # 你想使用的显卡数量 (例如 4)



# === 数据增强参数 ===
AUG_ROLL    = 128
AUG_SCALE   = 0.10
AUG_NOISE   = 0.01
AUG_PHASE   = False
AUG_FLIP    = False    # <--- 【开启峰值翻转预处理

# config.py
# KEEP_RATIO = 0.05  # 保留后 5%
# RAW_LEN    = 98304
# TARGET_LEN = int(RAW_LEN * KEEP_RATIO)
TARGET_LEN = 8192
STRIDE     = 2

# ========================== 全局配置开关 ==========================
# 1. 数据根目录
DATA_ROOT = "/root/autodl-tmp/qkzhang"

# 2. 选择透镜模型: "SIS" 或 "PM"
MODEL_TYPE = "SIS"

# 3. 选择数据模式: "pure" (纯信号) 或 "noisy" (信号+噪声)
DATA_MODE  = "pure"
# =================================================================

# --- 自动路径构建逻辑 (无需手动修改) ---

# 1. 根据模型类型确定文件夹和前缀
if MODEL_TYPE == "SIS":
    # 对应文件夹: SIS_data_0123, 文件前缀: SIS
    SOURCE_DIR = os.path.join(DATA_ROOT, "SIS_data_0222")
    FILE_PREFIX = "SIS"
elif MODEL_TYPE == "PM":
    # 对应文件夹: PM_data_0123, 文件前缀: PM
    SOURCE_DIR = os.path.join(DATA_ROOT, "PM_data_0222")
    FILE_PREFIX = "PM"
else:
    raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")

# =========================================================
# 【新增】时间序列文件路径 & 阈值参数
# =========================================================
# 假设时间文件命名规则固定，例如 SIS_time_array_1.npy
TIME_PATH_1 = os.path.join(SOURCE_DIR, f"{FILE_PREFIX}_time_array_1.npy")
TIME_PATH_2 = os.path.join(SOURCE_DIR, f"{FILE_PREFIX}_time_array_2.npy")
TIME_PATH_U = os.path.join(DATA_ROOT, "Unlensed_data_0222", "unlensed_time_array.npy")

# 时间延迟阈值 (半年)
# 单位：秒。 0.5年 * 365天 * 24小时 * 3600秒
MAX_DT = 2.5 * 365 * 24 * 3600

# 2. 根据数据模式确定文件名特征 (h_strain vs data_strain)
if DATA_MODE == "pure":
    # 纯信号模式
    STRAIN_TAG = "h_strain"
    UNL_FILENAME = "unlensed_h_strain.npy"
else:
    # 含噪模式 (默认)
    STRAIN_TAG = "data_strain"
    UNL_FILENAME = "unlensed_data_strain.npy"


# 3. 构建 L1 / L2 路径
# 例如: .../SIS_data_0123/SIS_h_strain_1.npy
L1_PATH = os.path.join(SOURCE_DIR, f"{FILE_PREFIX}_{STRAIN_TAG}_1.npy")
L2_PATH = os.path.join(SOURCE_DIR, f"{FILE_PREFIX}_{STRAIN_TAG}_2.npy")

# 4. 构建 Unlensed 路径
# 假设非透镜数据都在 Unlensed_data_0123 文件夹下
UNL_DIR = os.path.join(DATA_ROOT, "Unlensed_data_0123")
UNL_PATHS = [
    os.path.join(UNL_DIR, UNL_FILENAME)
]

# 5. 自动生成输出目录
# 格式示例: ./runs/siamese_split_sis_pure
OUT_DIR = f"./runs/siamese_split_{MODEL_TYPE.lower()}_{DATA_MODE}"

# --- 打印调试信息 (确保路径正确) ---
print(f"[Config] Model: {MODEL_TYPE} | Mode: {DATA_MODE}")
print(f"[Config] L1 Path: {L1_PATH}")
print(f"[Config] Out Dir: {OUT_DIR}")


# === 数据读取限制 (None 表示全部) ===
LENSED_LIMIT = 2500
UNL_LIMIT    = 2500

# === 训练超参数 ===
SEED        = 42
EPOCHS      = 100
BATCH_SIZE  = 128   #128 32
LR          = 1e-3
WEIGHT_DECAY= 1e-4
TAU         = 0.07     # InfoNCE 温度
D_MODEL     = 256
EMB_DIM     = 128
N_LAYERS    = 4    # 新增这个参数

WIDTH_SCALE = 4.0

# === 数据增强参数 ===
AUG_ROLL    = 128
AUG_SCALE   = 0.10
AUG_NOISE   = 0.01

# === 数据集划分 ===
SPLIT = dict(train=0.8, val=0.1, test=0.1)

# === 评估/推理参数 ===
USE_GCC     = True
TOPK        = 50
THRESHOLD   = None     # None=自动, 或 float
SAVE_XLSX   = False
ROUND_XLSX  = 6