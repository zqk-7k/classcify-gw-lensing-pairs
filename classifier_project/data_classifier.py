# data_classifier.py
import numpy as np
import torch
from torch.utils.data import Dataset
import config_classifier as cfg


# ================= 工具函数 =================
def pad_or_trim(x, target_len, stride):
    # 确保输入是 float32 (mmap 读取后可能是其它类型)
    x = x.astype(np.float32)

    n = x.shape[-1]
    if n >= target_len:
        y = x[..., -target_len:]  # 取末尾
    else:
        # 前补零
        pad_width = target_len - n
        y = np.pad(x, (pad_width, 0), mode='constant')

    if stride > 1:
        y = y[..., ::stride]
    return y


def load_npy_data(path, limit=None):
    print(f"[Data] Mapping {path} ...")
    # 【核心修改】使用 mmap_mode='r'，不再一次性读入内存
    # 这允许多个进程共享同一个文件句柄，几乎不占内存
    data = np.load(path, mmap_mode='r')

    # 简单的截断，不实际读取
    if limit:
        data = data[:limit]

    return data


# ================= 增强逻辑 =================
def apply_augmentations(c1, c2):
    # 复制一份以避免修改 mmap 源（虽然 mmap 是只读的，但良好的习惯是 copy）
    c1 = c1.copy()
    c2 = c2.copy()

    # 1. 峰值翻转 (Peak Flip)
    if cfg.AUG_FLIP:
        # 注意：这里需要先计算 argmax，对于未归一化的数据也是有效的
        if c1[np.argmax(np.abs(c1))] < 0: c1 *= -1
        if c2[np.argmax(np.abs(c2))] < 0: c2 *= -1

    # 仅以一定概率进行随机扰动
    if np.random.rand() > cfg.AUG_PROB:
        return c1, c2

    # 2. 随机平移 (Roll)
    roll_max = cfg.AUG_ROLL_MAX
    if roll_max > 0:
        shift1 = np.random.randint(-roll_max, roll_max)
        if cfg.AUG_INDEPENDENT_ROLL:
            # 【独立平移】：c2 的平移量与 c1 不同，模拟时间对齐误差
            shift2 = np.random.randint(-roll_max, roll_max)
        else:
            # 【同步平移】：保持相对相位不变
            shift2 = shift1

        c1 = np.roll(c1, shift1)
        c2 = np.roll(c2, shift2)

    return c1, c2


# ================= 数据集类 =================
class GWClassifierDataset(Dataset):
    def __init__(self, l1_data, l2_data, unl_data, indices, mode='train'):
        """
        l1_data, l2_data: 透镜数据 (mmap 对象)
        unl_data: 非透镜数据 (mmap 对象)
        indices: 当前集合使用的 lensed 事件索引列表
        """
        self.l1 = l1_data
        self.l2 = l2_data
        self.unl = unl_data
        self.indices = indices
        self.mode = mode

        # 预计算负样本采样概率
        ratios = cfg.NEG_RATIO
        total = ratios['diff_event'] + ratios['noise']
        self.p_diff = ratios['diff_event'] / total

        # 验证/测试模式：生成固定对子
        if self.mode != 'train':
            self.fixed_pairs = self._generate_fixed_pairs()

    def _generate_fixed_pairs(self):
        pairs = []
        rng = np.random.RandomState(cfg.SEED)

        for idx in self.indices:
            # 1. 正样本
            pairs.append({'type': 'pos', 'idx1': idx, 'idx2': idx, 'src2': 'l2'})

            # 2. 负样本
            if rng.rand() < self.p_diff:
                rand_idx = rng.choice(self.indices)
                while rand_idx == idx: rand_idx = rng.choice(self.indices)
                pairs.append({'type': 'neg', 'idx1': idx, 'idx2': rand_idx, 'src2': 'l2'})
            else:
                rand_unl = rng.randint(0, len(self.unl))
                pairs.append({'type': 'neg', 'idx1': idx, 'idx2': rand_unl, 'src2': 'unl'})
        return pairs

    def __len__(self):
        if self.mode == 'train':
            return len(self.indices) * 2
        else:
            return len(self.fixed_pairs)

    def __getitem__(self, item):
        # --- A. 确定数据来源 ---
        if self.mode == 'train':
            real_idx = self.indices[item // 2]

            if item % 2 == 0:
                # 正样本
                # 注意：这里通过索引访问 mmap 对象，才会真正将数据从磁盘加载到内存
                c1 = np.array(self.l1[real_idx])
                c2 = np.array(self.l2[real_idx])
                label = 1.0
            else:
                # 负样本
                c1 = np.array(self.l1[real_idx])
                label = 0.0
                if np.random.rand() < self.p_diff:
                    # 错配事件
                    rand_idx = np.random.choice(self.indices)
                    while rand_idx == real_idx: rand_idx = np.random.choice(self.indices)
                    c2 = np.array(self.l2[rand_idx])
                else:
                    # 噪声
                    rand_unl = np.random.randint(0, len(self.unl))
                    c2 = np.array(self.unl[rand_unl])

            # 训练时应用增强
            c1, c2 = apply_augmentations(c1, c2)

        else:
            # 验证模式
            pair_info = self.fixed_pairs[item]
            c1 = np.array(self.l1[pair_info['idx1']])

            if pair_info['src2'] == 'l2':
                c2 = np.array(self.l2[pair_info['idx2']])
            else:
                c2 = np.array(self.unl[pair_info['idx2']])

            label = 1.0 if pair_info['type'] == 'pos' else 0.0

        # --- B. 统一预处理 (裁剪/归一化) ---
        c1 = pad_or_trim(c1, cfg.TARGET_LEN, cfg.STRIDE)
        c2 = pad_or_trim(c2, cfg.TARGET_LEN, cfg.STRIDE)

        # Z-score (Instance Norm) - 移到这里做，避免内存爆炸
        # 防止除以0
        std1 = c1.std()
        std2 = c2.std()
        c1 = (c1 - c1.mean()) / (std1 + 1e-8)
        c2 = (c2 - c2.mean()) / (std2 + 1e-8)

        # --- C. 拼接输入 ---
        input_tensor = np.stack([c1, c2], axis=0).astype(np.float32)

        return torch.from_numpy(input_tensor), torch.tensor(label, dtype=torch.float32)