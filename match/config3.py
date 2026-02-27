

L1_PATHS = [
    "./pm/lensed_data_1.npz",
    "./sis/lensed_data_1.npz"
]
L2_PATHS = [
    "./pm/lensed_data_2.npz",
    "./sis/lensed_data_2.npz"
]

# 非透镜数据
UNL_PATHS = [
    "./unlensed/unlensed_data_strain1.npy",
    "./unlensed/unlensed_data_strain2.npy"
]

L1_PATHS = [
    "./pm/lensed_data_1.npz",
    "./sis/lensed_data_1.npz"
]
L2_PATHS = [
    "./pm/lensed_data_2.npz",
    "./sis/lensed_data_2.npz"
]

# 非透镜数据
UNL_PATHS = [
    "./unlensed/unlensed_data_strain1.npy",
    "./unlensed/unlensed_data_strain2.npy"
]

OUT_DIR = "./runs/mamba2_hydra_4gpu"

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
BATCH_SIZE  = 32   #128 32
LR          = 1e-3
WEIGHT_DECAY= 1e-4
TAU         = 0.07     # InfoNCE 温度

EMB_DIM     = 128


# === 模型结构增强 (针对 Mamba2 调整) ===
N_LAYERS     = 6           # 建议从 4 增加到 6，增强特征提取深度
D_MODEL      = 256         # 建议从 128 增加到 256，充分利用 RTX 5000 的算力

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

# === DDP 分布式配置 (新增) ===
USE_DDP      = True        # 服务器训练设为 True，普通PC设为 False
N_GPUS       = 4           # 你服务器上的显卡数量


# 注意：Mamba2 内部 headdim 默认是 64，D_MODEL=256 时正好对应 4 个 Head