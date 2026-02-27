# config_mamba.py

L1_PATH = "./pm/lensed_data_1.npz"         # pm透镜像1
L2_PATH = "./pm/lensed_data_2.npz"         # 透镜像2
UNL_PATHS = [
    "./pm/unlensed_events_data_0.npz",
]
# OUT_DIR = "./runs/siamese_split_pm"
# 输出目录 (自动区分实验)
OUT_DIR = "./runs/mamba_pm_ddp_4gpu"

# === 数据读取限制 ===
# None 表示读取全部，根据你的描述一共是 2500+2500 / 2500
LENSED_LIMIT = None
UNL_LIMIT    = None

# === 训练超参数 (针对 4x A5000 调整) ===
SEED        = 42
EPOCHS      = 200

# 【关键】Batch Size 设置
# DDP模式下，这里的 Batch Size 是“每张卡”的大小。
# 4张卡的总 BS = 32 * 4 = 128。
# A5000 显存较大，Mamba 省显存，可以尝试设为 64 (总256) 或 32 (总128)。
BATCH_SIZE  = 32

LR          = 1e-3
WEIGHT_DECAY= 1e-4
TAU         = 0.07     # InfoNCE 温度

# === 模型参数 (Mamba2ResFlow) ===
D_MODEL     = 256      # 核心维度
EMB_DIM     = 128      # 输出嵌入维度
N_LAYERS    = 6        # Mamba 层数 (建议 6 或 8)

# === 数据增强参数 ===
AUG_ROLL    = 128
AUG_SCALE   = 0.10
AUG_NOISE   = 0.01

# === 数据集划分 (8:1:1) ===
SPLIT = dict(train=0.8, val=0.1, test=0.1)

# === 评估/推理参数 ===
USE_GCC     = True     # 启用 GCC-PHAT 精细匹配
TOPK        = 50       # 粗筛候选数量
THRESHOLD   = None     # 自动阈值
SAVE_XLSX   = True     # 保存结果到 Excel