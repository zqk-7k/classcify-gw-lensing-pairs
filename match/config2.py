# config.py

# === 路径配置 ===

# 这份代码是为了区别于config，那份代码是为了测试相似的情况

# L1_PATHS = [
#     "./pm/lensed_data_1.npz",
#     "./sis/lensed_data_1.npz"
# ]
# L2_PATHS = [
#     "./pm/lensed_data_2.npz",
#     "./sis/lensed_data_2.npz"
# ]
#
# # 非透镜数据
# UNL_PATHS = [
#     "./unlensed/unlensed_data_strain1.npy",
#     "./unlensed/unlensed_data_strain2.npy"
# ]

L1_PATHS = [
    "/root/autodl-tmp/qkzhang/old_data/pm/lensed_data_1.npz",
    "/root/autodl-tmp/qkzhang/old_data/sis/lensed_data_1.npz"
]
L2_PATHS = [
    "/root/autodl-tmp/qkzhang/old_data/pm/lensed_data_2.npz",
    "/root/autodl-tmp/qkzhang/old_data/sis/lensed_data_2.npz"
]

# 非透镜数据
UNL_PATHS = [
    "/root/autodl-tmp/qkzhang/old_data/unlensed/unlensed_data_strain1.npy",
    "/root/autodl-tmp/qkzhang/old_data/unlensed/unlensed_data_strain2.npy"
]

OUT_DIR = "./runs/siamese_mix_pm_sis_ep500"

# === 关键：读取数量限制 ===
# 训练用的限制 (每个文件读多少)
TRAIN_LIMIT_PER_FILE = 1000
# 测试用的偏移量 (跳过前面用于训练的数据)
TEST_OFFSET_PER_FILE = 2000
# 测试读取数量
TEST_LIMIT_PER_FILE  = 50

# 同样对 Unlensed 做切分
UNL_TRAIN_LIMIT_TOTAL = 8000
UNL_TEST_OFFSET       = 8000
UNL_TEST_LIMIT        = 2000

# === 数据读取限制 (None 表示全部) ===
# LENSED_LIMIT = 2500
# UNL_LIMIT    = 2500

# === 训练超参数 ===
SEED        = 42
EPOCHS      = 500
BATCH_SIZE  = 128   #128 32
LR          = 1e-3
WEIGHT_DECAY= 1e-4
TAU         = 0.07     # InfoNCE 温度
D_MODEL     = 128
EMB_DIM     = 128
N_LAYERS    = 4    # 新增这个参数

# === 数据增强参数 ===
AUG_ROLL    = 128
AUG_SCALE   = 0.10
AUG_NOISE   = 0.01

# === 数据集划分 ===
SPLIT = dict(train=0.8, val=0.1, test=0.1)

# === 评估/推理参数 ===
USE_GCC     = True
TOPK        = 20
THRESHOLD   = None     # None=自动, 或 float
SAVE_XLSX   = False
ROUND_XLSX  = 6