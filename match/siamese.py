#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Siamese 对比学习 + 事件级数据划分（防止数据泄露）+ 浅/细两阶段图匹配评估（最大权匹配）。

【主要改动点】
1) 事件级切分：同一事件的两像(L1[i], L2[i])始终分到同一 split（train/val/test）。
2) 训练仅使用 train 子集；验证仅使用 val 子集；最终评测仅在 test 子集上进行。
3) 训练采用 NT-Xent/InfoNCE 对比损失；batch 内其余样本天然作为负样本。
4) 推理阶段对 test 子集整体嵌入 → 余弦相似度 → （可选）GCC-PHAT 精炼 → 阈值(GMM→Otsu) → 互为Top-1 → 最大权匹配；
   评估采用 L1↔L2 为真对（U 无真对）。

【使用方法】
- 顶部“参数区”写好三个路径与训练/匹配参数；
- 直接运行：python siamese_split_no_leak_v2.py
- 输出在 OUT_DIR; 会保存：
  - 训练日志（控制台打印）
  - 测试集配对评估 summary.xlsx、pairs_detailed.xlsx（TP/FP拆分）
  - （可选）相似度矩阵 S0/S_ref 与滞后矩阵 L 的 xlsx（SAVE_XLSX_MATRICES=True 时）

【依赖】
- PyTorch, numpy, scikit-learn（GMM 阈值），networkx（最大权匹配，可选），openpyxl（写 xlsx）
"""

import os, math, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # Windows 下缓解 libomp/libiomp 冲突
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =====================【参数区（可改）】====================
# L1_PATH = "./data4/lensed_data_1.npz"         # 透镜像1
# L2_PATH = "./data4/lensed_data_2.npz"         # 透镜像2
# UNL_PATH = "./data3/All_unlensed_events_data.npz"  # 未透镜

L1_PATH = "./pm/lensed_data_1.npz"         # 透镜像1
L2_PATH = "./pm/lensed_data_2.npz"         # 透镜像2
UNL_PATHS = [
    "./pm/unlensed_events_data_0.npz",
]

LENSED_LIMIT = 1000
UNL_LIMIT    = 1000

OUT_DIR = "./runs/siamese_split_no_leak_ground_pm"       # 输出文件夹
SEED    = 42

# 事件级划分比例（lensed 与 unlensed 分别按同一比例切分）
SPLIT = dict(train=0.8, val=0.1, test=0.1)

# 训练参数
EPOCHS      = 100
BATCH_SIZE  = 128
LR          = 1e-3
WEIGHT_DECAY= 1e-4
TAU         = 0.07     # InfoNCE 温度
D_MODEL     = 128      # MLP 中间维度
EMB_DIM     = 128      # 最终嵌入维度
AUG_ROLL    = 128      # 训练时最大随机滚动点数（时移不变性）
AUG_SCALE   = 0.10     # 幅度缩放幅度（±10%）
AUG_NOISE   = 0.01     # 高斯噪声标准差（相对于信号 std 的比例）

# 匹配/评测参数（仅作用于 test 子集）
USE_GCC     = True     # 是否在 Top-K 候选上做 GCC-PHAT 精炼
TOPK        = 50       # 每行精炼候选数量
THRESHOLD   = None     # None=自动(GMM→Otsu)；或设为固定阈值(0~1)
SAVE_XLSX_MATRICES = False  # 是否把 S0/S_ref/L 写为 xlsx（4000×4000 会较慢/大）
ROUND_XLSX  = 6        # xlsx 保留小数位

# ==========================================================

# ---------------------- 基础工具 ----------------------

def _to_list(obj_array):
    if isinstance(obj_array, (list, tuple)):
        return [np.asarray(x) for x in obj_array]
    if isinstance(obj_array, np.ndarray) and obj_array.dtype == object:
        return [np.asarray(x) for x in obj_array.tolist()]
    if isinstance(obj_array, np.ndarray):
        return [obj_array[i] for i in range(obj_array.shape[0])] if obj_array.ndim >= 1 else [obj_array]
    return [np.asarray(obj_array)]


def pad_or_trim(x: np.ndarray, target_len: int) -> np.ndarray:
    n = x.shape[0]
    if n == target_len:
        return x
    if n > target_len:
        return x[:target_len]
    y = np.zeros((target_len,), dtype=x.dtype)
    y[:n] = x
    return y


def load_npz_series(path, tag, max_count=None):
    """
    修改后的读取函数，支持 max_count 限制读取数量。
    """
    z = np.load(path, allow_pickle=True)
    t_list = _to_list(z["time_array"])  # 可能是 object 数组
    x_list = _to_list(z["data_strain"])  # 可能是 object 数组

    # --- [修改点] 如果指定了数量，直接截取 ---
    if max_count is not None and max_count > 0:
        if len(x_list) > max_count:
            print(f"  [limit] Truncating {path} from {len(x_list)} to {max_count}")
            t_list = t_list[:max_count]
            x_list = x_list[:max_count]
    # --------------------------------------

    X, meta = [], []
    for idx, (t, x) in enumerate(zip(t_list, x_list)):
        t = np.asarray(t, dtype=np.float64)
        x = np.asarray(x, dtype=np.float32)
        x = x - float(x.mean())
        dt = float(np.median(np.diff(t))) if t.size >= 2 else None
        X.append(x)
        meta.append({"tag": tag, "file": path, "idx_in_file": idx, "dt": dt})
    return X, meta

# ---------------------- 数据增强（训练用） ----------------------

def augment_pair(x, y, roll_max=AUG_ROLL, scale=AUG_SCALE, noise=AUG_NOISE):
    """对一对序列分别做随机增强：roll（时移）、scale（幅度）、noise（高斯）。"""
    def aug(z):
        z = z.copy()
        if roll_max and roll_max > 0:
            r = np.random.randint(-roll_max, roll_max+1)
            z = np.roll(z, r)
        if scale and scale > 0:
            s = 1.0 + np.random.uniform(-scale, scale)
            z = z * s
        if noise and noise > 0:
            std = z.std() + 1e-8
            z = z + np.random.normal(0.0, noise*std, size=z.shape)
        return z
    return aug(x), aug(y)

# ---------------------- 训练数据集 ----------------------
class PairDataset(Dataset):
    """训练/验证用：生成两路视图 (xa, xb)。
    - 对透镜：正对 = (L1[i], L2[i])，两端各自独立增强；
    - 对未透镜：正对 = (u, u) 的两次独立增强（SimCLR 风格自增强）。
    """
    def __init__(self, X_l1, X_l2, idx_pairs, X_u, idx_u, target_len, zscore=True):
        self.l1 = X_l1; self.l2 = X_l2; self.idx_pairs = list(idx_pairs)
        self.u  = X_u;  self.idx_u = list(idx_u)
        self.target_len = target_len; self.zscore = zscore
        # 统一构造样本列表：前面是 lensed 对，后面是 unlensed 自增强对
        self.items = [("L", i) for i in self.idx_pairs] + [("U", j) for j in self.idx_u]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        tag, idx = self.items[k]
        if tag == "L":
            x = pad_or_trim(self.l1[idx], self.target_len)
            y = pad_or_trim(self.l2[idx], self.target_len)
            xa, xb = augment_pair(x, y)
        else:  # U：同一条做两次增强
            u = pad_or_trim(self.u[idx], self.target_len)
            xa, xb = augment_pair(u, u)
        if self.zscore:
            xa = (xa - xa.mean()) / (xa.std() + 1e-8)
            xb = (xb - xb.mean()) / (xb.std() + 1e-8)
        xa = torch.from_numpy(xa.astype(np.float32)[None, :])  # [1,T]
        xb = torch.from_numpy(xb.astype(np.float32)[None, :])
        return xa, xb

# ---------------------- 推理数据集 ----------------------
class SeriesDataset(Dataset):
    def __init__(self, X, target_len=None, zscore=True):
        self.X = X; self.target_len = target_len; self.zscore = zscore
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.target_len is not None:
            x = pad_or_trim(x, self.target_len)
        if self.zscore:
            x = (x - x.mean()) / (x.std() + 1e-8)
        x = torch.from_numpy(x.astype(np.float32)[None, :])
        return x

# ---------------------- 编码器 ----------------------
class ConvBlock1D(nn.Module):
    def __init__(self, c_in, c_out, k, s):
        super().__init__()
        p = k//2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm1d(c_out)
        self.act  = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Encoder1D(nn.Module):
    def __init__(self, d_model=128, emb_dim=128):
        super().__init__()
        self.feat = nn.Sequential(
            ConvBlock1D(1, 32,  k=15, s=4), nn.MaxPool1d(2),
            ConvBlock1D(32,64, k=15, s=4), nn.MaxPool1d(2),
            ConvBlock1D(64,128,k=11, s=2), nn.MaxPool1d(2),
            ConvBlock1D(128,256,k=9,  s=2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(256, d_model), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(d_model, emb_dim),
        )
    def forward(self, x):           # x: [B,1,T]
        h = self.feat(x)            # [B,256,T']
        z = self.head(h)            # [B,emb_dim]
        z = F.normalize(z, dim=-1)  # L2 归一
        return z

# ---------------------- 对比损失（NT-Xent / InfoNCE） ----------------------
class NTXentLoss(nn.Module):
    def __init__(self, tau=0.07):
        super().__init__()
        self.tau = tau
    def forward(self, z1, z2):
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        N = z1.size(0)
        z  = torch.cat([z1, z2], dim=0)              # [2N,D]
        sim = torch.mm(z, z.t()) / self.tau          # 余弦/温度
        mask = torch.eye(2*N, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -9e15)                # 去除自相似
        # 正样本索引：对角偏移 ±N
        pos = torch.cat([torch.diag(sim,  N), torch.diag(sim, -N)], dim=0)
        # InfoNCE: -log( exp(pos) / sum(exp(row)) )
        denom = torch.logsumexp(sim, dim=1)
        loss  = - (pos - denom).mean()
        return loss

# ---------------------- 训练/验证循环 ----------------------

def train_epoch(encoder, loader, optimizer, loss_fn, device):
    encoder.train()
    device = next(encoder.parameters()).device
    total = 0.0
    for xa, xb in loader:
        xa = xa.to(device); xb = xb.to(device)
        za = encoder(xa);   zb = encoder(xb)
        loss = loss_fn(za, zb)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += float(loss.item()) * xa.size(0)
    return total / max(1, len(loader.dataset))

def val_epoch(encoder, loader, loss_fn, device):
    encoder.eval(); total = 0.0
    device = next(encoder.parameters()).device
    with torch.no_grad():
        for xa, xb in loader:
            xa = xa.to(device); xb = xb.to(device)
            za = encoder(xa);   zb = encoder(xb)
            loss = loss_fn(za, zb)
            total += float(loss.item()) * xa.size(0)
    return total / max(1, len(loader.dataset))

# ---------------------- 推理：批量嵌入 ----------------------

def embed_all(encoder, X_all, batch_size=256, device="cpu", target_len=None, zscore=True):
    ds = SeriesDataset(X_all, target_len=target_len, zscore=zscore)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    encoder.to(device); encoder.eval()
    Z = []
    with torch.no_grad():
        for xb in dl:
            xb = xb.to(device)
            zb = encoder(xb)
            Z.append(zb.cpu())
    Z = torch.cat(Z, dim=0).numpy().astype(np.float32)
    Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return Z  # [N,D]

# ---------------------- 相似度与 GCC-PHAT ----------------------

def cosine_sim_matrix(F):
    return (F @ F.T).astype(np.float32)


def gcc_phat_corr(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        return 0.0, 0
    n = max(x.size, y.size)
    if x.size != n: x = pad_or_trim(x, n)
    if y.size != n: y = pad_or_trim(y, n)
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    nlin = 2*n - 1
    nfft = 1
    while nfft < nlin:
        nfft <<= 1
    Xf = np.fft.rfft(x, nfft)
    Yf = np.fft.rfft(y, nfft)
    R = Xf * np.conj(Yf)
    denom = np.abs(R)
    R = np.where(denom > 1e-12, R/denom, 0.0)
    r = np.fft.irfft(R, nfft)
    r_lin = np.concatenate([r[-(n-1):], r[:n]])
    k = int(np.argmax(np.abs(r_lin)))
    best = float(np.abs(r_lin[k]) / n)
    lag = k - (n - 1)
    return best, lag


def refine_scores(X, S0, topk=50):
    N = len(X)
    S = np.zeros((N, N), dtype=np.float32)
    L = np.zeros((N, N), dtype=np.int32)
    for i in range(N):
        k = min(topk, N)
        idx = np.argpartition(-S0[i], k-1)[:k]
        idx = idx[idx != i]
        for j in idx:
            c, lag = gcc_phat_corr(X[i], X[j])
            S[i, j] = c; L[i, j] = lag
    return S, L

# ---------------------- 自动阈值（GMM→Otsu） ----------------------

def auto_threshold(best_scores: np.ndarray) -> float:
    best_scores = np.asarray(best_scores, dtype=np.float64)
    thr = None
    try:
        from sklearn.mixture import GaussianMixture
        x = best_scores.reshape(-1,1)
        gmm = GaussianMixture(n_components=2, covariance_type='full', random_state=0).fit(x)
        m = gmm.means_.ravel(); v = gmm.covariances_.ravel(); w = gmm.weights_.ravel()
        mu1, mu2 = m[0], m[1]; v1, v2 = v[0], v[1]; w1, w2 = w[0], w[1]
        A = 1/(2*v2) - 1/(2*v1)
        B = mu1/v1 - mu2/v2
        C = (mu2*mu2)/(2*v2) - (mu1*mu1)/(2*v1) + math.log((w2*math.sqrt(v1))/(w1*math.sqrt(v2)) + 1e-12)
        roots = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                roots = [-C/B]
        else:
            disc = B*B - 4*A*C
            if disc >= 0:
                r1 = (-B - math.sqrt(disc)) / (2*A)
                r2 = (-B + math.sqrt(disc)) / (2*A)
                roots = [r1, r2]
        lo, hi = float(best_scores.min()), float(best_scores.max())
        cand = [r for r in roots if lo-1e-6 <= r <= hi+1e-6 and min(mu1,mu2) <= r <= max(mu1,mu2)]
        thr = float(cand[0]) if cand else float((mu1+mu2)/2)
    except Exception:
        x = np.clip(best_scores, 0.0, 1.0)
        hist, edges = np.histogram(x, bins=256, range=(0,1))
        p = hist.astype(np.float64); p /= (p.sum()+1e-12)
        omega = np.cumsum(p)
        centers = (edges[:-1] + edges[1:]) / 2.0
        mu = np.cumsum(p * centers)
        mu_t = mu[-1]
        sigma_b2 = (mu_t*omega - mu)**2 / (omega*(1-omega) + 1e-12)
        k = int(np.argmax(sigma_b2))
        thr = float(centers[k])
    return thr

# ---------------------- 建图与匹配 ----------------------

def build_edges_from_scores(S: np.ndarray, thr: float):
    N = S.shape[0]
    best_j = np.argmax(S, axis=1)
    best_s = S[np.arange(N), best_j]
    rev_best_i = np.argmax(S, axis=0)
    edge_best = {}
    for i in range(N):
        j = int(best_j[i]); s = float(best_s[i])
        if s >= thr and rev_best_i[j] == i and i != j:
            a, b = (i, j) if i < j else (j, i)
            k = (a, b)
            if (k not in edge_best) or (s > edge_best[k]):
                edge_best[k] = s
    edges = [(a,b,s) for (a,b),s in edge_best.items()]
    return edges, best_s


def max_weight_matching(edges, N):
    try:
        import networkx as nx
        G = nx.Graph(); G.add_nodes_from(range(N))
        for a,b,s in edges:
            G.add_edge(a,b,weight=float(s))
        M = nx.algorithms.matching.max_weight_matching(G, maxcardinality=False, weight='weight')
        pairs = [(min(u,v), max(u,v)) for (u,v) in M]
        used = set([i for p in pairs for i in p])
        unmatched = [i for i in range(N) if i not in used]
        return pairs, unmatched
    except Exception:
        items = sorted(edges, key=lambda e: e[2], reverse=True)
        used = np.zeros(N, dtype=bool)
        pairs = []
        for a,b,s in items:
            if (not used[a]) and (not used[b]):
                pairs.append((a,b)); used[a]=True; used[b]=True
        unmatched = np.where(~used)[0].tolist()
        return pairs, unmatched

# ---------------------- 真值/评估与导出 ----------------------

def build_ground_truth(meta_all):
    N = len(meta_all)
    gt = np.full(N, -1, dtype=int)
    pos_by_tag_idx = {}
    for gidx, m in enumerate(meta_all):
        pos_by_tag_idx[(m["tag"], m["idx_in_file"])]=gidx
    for gidx, m in enumerate(meta_all):
        if m["tag"] == "L1":
            key = ("L2", m["idx_in_file"])
            if key in pos_by_tag_idx: gt[gidx] = pos_by_tag_idx[key]
        elif m["tag"] == "L2":
            key = ("L1", m["idx_in_file"])
            if key in pos_by_tag_idx: gt[gidx] = pos_by_tag_idx[key]
    return gt


def split_tp_fp(pairs, gt_partner):
    tp, fp = [], []
    for (i,j) in pairs:
        if gt_partner[i] == j and gt_partner[j] == i:
            tp.append((i,j))
        else:
            fp.append((i,j))
    return tp, fp


def write_summary_xlsx(file_path: str, summary: dict):
    from openpyxl import Workbook
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = "summary"
    ws.append(["key", "value"])
    for k, v in summary.items():
        ws.append([str(k), str(v)])
    wb.save(file_path)


def write_pairs_detailed_xlsx(file_path: str, sheet_name: str, rows: list):
    from openpyxl import Workbook
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = sheet_name
    ws.append(["i","j","tag_i","idx_i","tag_j","idx_j","score","lag","is_true","pair_type"])
    for r in rows:
        ws.append([
            int(r["i"]), int(r["j"]), r["tag_i"], int(r["idx_i"]), r["tag_j"], int(r["idx_j"]),
            float(r["score"]) if r["score"] is not None else None,
            int(r["lag"]) if r.get("lag") is not None else None,
            int(r["is_true"]), r["pair_type"],
        ])
    wb.save(file_path)


def write_matrix_xlsx(file_path: str, sheet_name: str, A: np.ndarray, round_decimals: int = 6, as_int: bool = False):
    from openpyxl import Workbook
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = sheet_name
    A = np.asarray(A)
    n_rows, n_cols = A.shape
    header = ["idx"] + list(range(n_cols))
    ws.append(header)
    for i in range(n_rows):
        row = A[i]
        if as_int:
            data = row.astype(int).tolist()
        else:
            data = (np.round(row.astype(np.float32), round_decimals).tolist() if round_decimals is not None else row.astype(np.float32).tolist())
        ws.append([i] + data)
    wb.save(file_path)

# ---------------------- 事件级切分 ----------------------

def event_level_split(N_lensed, N_unl, seed=SEED, split=SPLIT):
    rng = np.random.default_rng(seed)
    # lensed: 按事件索引切分（L1/L2 同索引）
    idx_pairs = rng.permutation(N_lensed)
    n_tr = int(split['train']*N_lensed)
    n_va = int(split['val']  *N_lensed)
    tr_pairs = idx_pairs[:n_tr]
    va_pairs = idx_pairs[n_tr:n_tr+n_va]
    te_pairs = idx_pairs[n_tr+n_va:]
    # unlensed: 直接按样本索引切分
    idx_u = rng.permutation(N_unl)
    m_tr = int(split['train']*N_unl)
    m_va = int(split['val']  *N_unl)
    tr_u = idx_u[:m_tr]
    va_u = idx_u[m_tr:m_tr+m_va]
    te_u = idx_u[m_tr+m_va:]
    return (tr_pairs, va_pairs, te_pairs), (tr_u, va_u, te_u)

# ---------------------- 主流程 ----------------------

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    # 1) 读取数据
    # 只要 L1 和 L2 文件本身是按索引对齐的，[:N] 截取后依然对齐
    print(f"[load] Loading Lensed data (Limit={LENSED_LIMIT})...")
    X1, m1 = load_npz_series(L1_PATH, "L1", max_count=LENSED_LIMIT)
    X2, m2 = load_npz_series(L2_PATH, "L2", max_count=LENSED_LIMIT)
    # X1, m1 = load_npz_series(L1_PATH, "L1")
    # X2, m2 = load_npz_series(L2_PATH, "L2")
    # Xu, mu = load_npz_series(UNL_PATH, "U")


    # --- 修改部分：循环加载多个 Unlensed 文件 ---
    print(f"[load] Loading Unlensed data (Limit={UNL_LIMIT})...")
    Xu, mu = [], []
    curr_unl_count = 0
    for path in UNL_PATHS:
        # 如果已经读够了，就停止读取后续文件
        if UNL_LIMIT is not None and curr_unl_count >= UNL_LIMIT:
            break

        # 计算当前文件还需要读多少个
        if UNL_LIMIT is None:
            to_read = None
        else:
            to_read = UNL_LIMIT - curr_unl_count

        if os.path.exists(path):
            curr_X, curr_m = load_npz_series(path, "U", max_count=to_read)
            Xu.extend(curr_X)
            mu.extend(curr_m)
            curr_unl_count += len(curr_X)
            print(f"  -> Added {len(curr_X)} events from {os.path.basename(path)} (Total: {curr_unl_count})")
        else:
            print(f"[warning] File not found: {path}")

    N1, N2, Nu = len(X1), len(X2), len(Xu)
    assert N1 == N2, "L1 与 L2 数量不一致！"
    T = max(len(X1[0]), len(X2[0]), len(Xu[0]) if Nu>0 else 0)
    print(f"[load] L1={N1} L2={N2} U={Nu} | 统一长度 T={T}")

    # 2) 事件级切分（防止泄露）
    (tr_pairs, va_pairs, te_pairs), (tr_u, va_u, te_u) = event_level_split(N1, Nu)
    print(f"[split] Lensed train/val/test = {len(tr_pairs)}/{len(va_pairs)}/{len(te_pairs)}")
    print(f"[split] Unlens train/val/test = {len(tr_u)}/{len(va_u)}/{len(te_u)}")

    # 3) 构造训练/验证数据集与加载器
    tr_ds = PairDataset(X1, X2, tr_pairs, Xu, tr_u, target_len=T, zscore=True)
    va_ds = PairDataset(X1, X2, va_pairs, Xu, va_u, target_len=T, zscore=True)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 4) 模型、损失、优化器
    encoder = Encoder1D(d_model=D_MODEL, emb_dim=EMB_DIM).to(device)
    loss_fn = NTXentLoss(tau=TAU)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 5) 训练循环
    best_val = float('inf'); best_ep = -1
    for ep in range(1, EPOCHS+1):
        tr_loss = train_epoch(encoder, tr_loader, optimizer, loss_fn, device)
        va_loss = val_epoch(encoder, va_loader, loss_fn, device)
        scheduler.step()
        print(f"[Epoch {ep:03d}] train={tr_loss:.4f} | val={va_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")
        # 记录最好 val
        if va_loss < best_val:
            best_val = va_loss; best_ep = ep
            torch.save(encoder.state_dict(), os.path.join(OUT_DIR, "encoder_best.pt"))
    # 保存最后权重
    torch.save(encoder.state_dict(), os.path.join(OUT_DIR, "encoder_last.pt"))
    print(f"[train] done. best val={best_val:.4f} @epoch {best_ep}")

    # 6) 测试集推理（只在 test 子集上评测，避免泄露）
    X_te = [X1[i] for i in te_pairs] + [X2[i] for i in te_pairs] + [Xu[j] for j in te_u]
    meta_te = ([{**m1[i]} for i in te_pairs] + [{**m2[i]} for i in te_pairs] + [{**mu[j]} for j in te_u])
    N_te = len(X_te)
    # 嵌入
    encoder.load_state_dict(torch.load(os.path.join(OUT_DIR, "encoder_best.pt"), map_location=device))
    Z = embed_all(encoder, X_te, batch_size=BATCH_SIZE, device=device, target_len=T, zscore=True)
    # 余弦相似度
    S0 = Z @ Z.T; np.fill_diagonal(S0, -1.0)
    # 粗阈值（基于每行最大）
    bs0 = S0.max(axis=1)
    thr0 = THRESHOLD if THRESHOLD is not None else auto_threshold(bs0)
    edges0, _ = build_edges_from_scores(S0, thr0)
    pairs0, unmatch0 = max_weight_matching(edges0, N_te)

    # 可选：GCC-PHAT 精炼
    if USE_GCC:
        print(f"[refine] GCC-PHAT on Top-{TOPK} candidates per row…")
        S_ref, L = refine_scores(X_te, S0, topk=TOPK)
        bs1 = S_ref.max(axis=1)
        thr1 = THRESHOLD if THRESHOLD is not None else auto_threshold(bs1)
        edges1, _ = build_edges_from_scores(S_ref, thr1)
        pairs1, unmatch1 = max_weight_matching(edges1, N_te)
    else:
        S_ref, L = S0, np.zeros_like(S0, dtype=np.int32)
        thr1, edges1, pairs1, unmatch1 = thr0, edges0, pairs0, unmatch0

    # 7) 评估与导出（只在 test 子集上对 L1↔L2 作为真对）
    gt_partner = build_ground_truth(meta_te)
    N_true_pairs = len(te_pairs)  # 只有测试子集的 L1↔L2 计入真对

    def eval_pairs(pairs, name, S_used):
        tp, fp = split_tp_fp(pairs, gt_partner)
        P = len(pairs)
        precision = len(tp)/P if P>0 else 0.0
        recall    = len(tp)/N_true_pairs if N_true_pairs>0 else 0.0
        f1        = 2*precision*recall/(precision+recall+1e-12)
        print(f"[{name}] pairs={P} | TP={len(tp)} | FP={len(fp)} | precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
        # 详细行
        rows = []
        for (i,j) in pairs:
            rows.append({
                "i": i, "j": j,
                "tag_i": meta_te[i]["tag"], "idx_i": meta_te[i]["idx_in_file"],
                "tag_j": meta_te[j]["tag"], "idx_j": meta_te[j]["idx_in_file"],
                "score": float(S_used[i,j]),
                "lag": int(L[i,j]) if USE_GCC else None,
                "is_true": 1 if (gt_partner[i]==j and gt_partner[j]==i) else 0,
                "pair_type": f"{min(meta_te[i]['tag'], meta_te[j]['tag'])}-{max(meta_te[i]['tag'], meta_te[j]['tag'])}",
            })
        return dict(P=P, TP=len(tp), FP=len(fp), precision=precision, recall=recall, f1=f1), rows

    stats0, rows0 = eval_pairs(pairs0, "coarse", S0)
    stats1, rows1 = eval_pairs(pairs1, "refined", S_ref)

###########################################################################################################################
    # ====== [ADD] Figures for paper (rich & self-explanatory) ======
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
    from sklearn.manifold import TSNE

    FIG_DIR = os.path.join(OUT_DIR, "figs")
    os.makedirs(FIG_DIR, exist_ok=True)

    # ------------------------- helpers & safe getters -------------------------

    def _get_whiten_signals():
        for k in ["whiten_data", "xw_te", "whiten_data_te", "signals_te", "Xw_te"]:
            if k in globals() and globals()[k] is not None:
                v = np.asarray(globals()[k])
                # shape (N, T)
                if v.ndim == 2:
                    return v
        return None  # 允许无


    def _gcc_phat(x, y, sr, max_tau=None, eps=1e-12):
        """Robust GCC-PHAT for refined similarity fallback."""
        x = np.asarray(x, dtype=np.float64);
        y = np.asarray(y, dtype=np.float64)
        n = int(2 ** np.ceil(np.log2(len(x) + len(y) - 1)))
        X = np.fft.rfft(x, n=n);
        Y = np.fft.rfft(y, n=n)
        R = X * np.conj(Y);
        R /= (np.abs(R) + eps)
        cc = np.fft.irfft(R, n=n)
        cc = np.concatenate((cc[-(n // 2):], cc[:(n // 2)]))
        if max_tau is None:
            max_lag = n // 2
        else:
            max_lag = min(int(sr * max_tau), n // 2)
        center = n // 2
        win = slice(center - max_lag, center + max_lag + 1)
        cc_win = cc[win]
        lag = int(np.argmax(cc_win) - max_lag)
        score = float(cc_win[lag + max_lag])
        return lag, score

    def _build_refined_matrix(signals, sr=4096, max_tau=2.0):
        N = len(signals);
        S = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(i + 1, N):
                lag, sc = _gcc_phat(signals[i], signals[j], sr=sr, max_tau=max_tau)
                S[i, j] = S[j, i] = sc
        np.fill_diagonal(S, 0.0)
        # 归一到 0~1 以便与余弦可视化一致（线性缩放，不影响你主流程）
        if S.max() > S.min():
            S = (S - S.min()) / (S.max() - S.min())
        return S

    # 标签/重排：把 L1(idx), L2(idx) 相邻显示，然后是 Unlensed
    def make_reorder(meta_list):
        l1 = [(i, m["idx_in_file"]) for i, m in enumerate(meta_list) if m["tag"] == "L1"]
        l2 = [(i, m["idx_in_file"]) for i, m in enumerate(meta_list) if m["tag"] == "L2"]
        u = [i for i, m in enumerate(meta_list) if m["tag"] == "U"]
        order = []
        # 为每个 L1 找到相同 idx 的 L2
        idx2pos = {}
        for j, k in l2: idx2pos.setdefault(k, []).append(j)
        for i, k in l1:
            order.append(i)
            if k in idx2pos: order.append(idx2pos[k].pop(0))
        order += u
        # 去重
        seen = set();
        order = [x for x in order if not (x in seen or seen.add(x))]
        return np.array(order, dtype=int)

    # ground truth: partner 索引或 -1
    gt_partner = build_ground_truth(meta_te)
    is_lensed = (gt_partner >= 0)
    idx_l = np.where(is_lensed)[0]
    N_true_pairs = int(np.sum(is_lensed) // 2)


    # 如果 refined 全零或几乎常数，尝试用稳健 GCC-PHAT 重算一个只用于作图的矩阵
    # if S_ref is None or np.nanstd(S_ref) < 1e-6:
    #     _signals = _get_whiten_signals()
    #     if _signals is not None:
    #         try:
    #             print(
    #                 "[figs] refined matrix seems degenerate; rebuilding a visualization-only S_ref via robust GCC-PHAT...")
    #             S_ref_vis = _build_refined_matrix(_signals, sr=4096, max_tau=2.0)
    #         except Exception as e:
    #             print("[figs] GCC-PHAT rebuild failed:", e)
    #             S_ref_vis = None
    #     else:
    #         S_ref_vis = S_ref
    # else:
    #     S_ref_vis = S_ref

    # ----- Robust handling for sparse & tiny S_ref -----

    def _robust_row_norm(A, mask, lo=5, hi=95):
        """对每一行的有效元素做分位数归一化到 [0,1]，无效位置保持 NaN。"""
        B = A.astype(float).copy()
        B[~mask] = np.nan
        # 行分位数
        qlo = np.nanpercentile(B, lo, axis=1, keepdims=True)
        qhi = np.nanpercentile(B, hi, axis=1, keepdims=True)
        B = (B - qlo) / (qhi - qlo + 1e-12)
        return np.clip(B, 0.0, 1.0)

    def _symmetrize_max(A):
        return np.maximum(A, A.T)

    # 1) 统计有效性：只看非零/非NaN处
    if S_ref is not None:
        mask_ref = np.isfinite(S_ref) & (S_ref > 0)
        cov = mask_ref.mean()  # 覆盖率（有效元素占比）
        nz_std = np.nanstd(np.where(mask_ref, S_ref, np.nan))  # 仅有效元素的 std
    else:
        mask_ref = None
        cov, nz_std = 0.0, 0.0

    # 2) 判定是否“退化”：覆盖率过低或有效 std 过小才认为退化
    DEGEN_COV = 0.005  # <0.5% 有效覆盖算稀疏到不可用
    DEGEN_STD = 1e-8  # 有效条目几乎无离散
    degenerate = (S_ref is None) or (cov < DEGEN_COV) or (nz_std < DEGEN_STD)

    if degenerate:
        # 用 GCC-PHAT 重建一个“可视化专用”的 refined（不影响配对逻辑）
        _signals = _get_whiten_signals()
        if _signals is not None:
            try:
                print("[figs] S_ref very sparse/small "
                      f"(cov={cov:.4f}, std={nz_std:.2e}); building S_ref_vis via GCC-PHAT...")
                S_ref_vis = _build_refined_matrix(_signals, sr=4096, max_tau=2.0)
                # 只做可视化归一化
                mask_vis = np.isfinite(S_ref_vis) & (S_ref_vis > 0)
                S_ref_norm_vis = _robust_row_norm(S_ref_vis, mask_vis)
            except Exception as e:
                print("[figs] GCC-PHAT rebuild failed:", e)
                S_ref_vis = None
                S_ref_norm_vis = None
        else:
            S_ref_vis = None
            S_ref_norm_vis = None

        # 评测/配对仍然使用 coarse（没有 refined 可用）
        S_eval = _symmetrize_max(S0.copy())
    else:
        # 3) 正常：对 refined 做行内鲁棒归一化（仅有效元素），用于“看图”
        S_ref_vis = S_ref
        S_ref_norm_vis = _robust_row_norm(S_ref, mask_ref)

        # 4) 门控合并：有效→refined(归一化后)，无效→coarse
        S_eval = S0.astype(float).copy()
        S_eval[mask_ref] = S_ref_norm_vis[mask_ref]
        S_eval = _symmetrize_max(S_eval)

    # 5) 对角线禁用，避免自配对在阈值/排序中干扰
    np.fill_diagonal(S_eval, -1.0)
    if S_ref_norm_vis is not None:
        _tmp = S_ref_norm_vis.copy()
        np.fill_diagonal(_tmp, np.nan)
    else:
        _tmp = None

    # 重新排序索引
    reorder = make_reorder(meta_te)

    # ------------------------- 1) similarity heatmaps -------------------------
    def plot_heat(A, fname, title, maxN=400, mark_mutual=True):
        if A is None:
            print(f"[figs] skip {fname} (matrix is None)")
            return
        idx = reorder[:min(maxN, len(reorder))]
        B = A[np.ix_(idx, idx)]
        plt.figure(figsize=(6.2, 5.2))
        im = plt.imshow(B, vmin=0, vmax=1, origin='lower', aspect='auto', cmap="viridis")
        cb = plt.colorbar(im, fraction=0.046, pad=0.04)
        cb.set_label("similarity", rotation=270, labelpad=12)
        plt.title(title, fontsize=12);
        plt.xlabel("Index");
        plt.ylabel("Index")

        # 标注 mutual top-1（白点）
        if mark_mutual:
            top1 = A.argmax(axis=1)
            # 映射到子索引
            pos = {j: i for i, j in enumerate(idx)}
            dots_x, dots_y = [], []
            for i in idx:
                j = top1[i]
                if j in pos and top1[j] == i:  # mutual
                    dots_x.append(pos[j]);
                    dots_y.append(pos[i])
            if dots_x:
                plt.scatter(dots_x, dots_y, s=6, c="w", edgecolors="k", linewidths=0.2, alpha=0.8)

        plt.tight_layout();
        plt.savefig(os.path.join(FIG_DIR, fname), dpi=300);
        plt.close()

    plot_heat(S0, "heat_coarse_ordered.png", "Cosine similarity (reordered by pair)")
    plot_heat(S_eval, "heat_refined_ordered.png", "Refined similarity (reordered by pair)") #S_eval  S_ref_vis

    # Fig 2: row-max histogram — overlay coarse & refined in one panel
    def rowmax_hist_both(A0, thr0, A1, thr1, fname, title):
        if A0 is None:
            return
        m0 = A0.max(axis=1)

        plt.figure(figsize=(5.8, 4.3))
        plt.hist(m0, bins=60, range=(0, 1), alpha=0.55, label="coarse S0", color="#1f77b4")
        if A1 is not None:
            m1 = A1.max(axis=1)
            plt.hist(m1, bins=60, range=(0, 1), alpha=0.55, label="refined", color="#ff7f0e")

        if thr0 is not None:
            plt.axvline(float(thr0), linestyle='--', linewidth=1.5, color="#1f77b4")
        if (A1 is not None) and (thr1 is not None):
            plt.axvline(float(thr1), linestyle='--', linewidth=1.5, color="#ff7f0e")

        plt.xlabel("Row-wise max similarity")
        plt.ylabel("Count (log)")
        plt.yscale('log')
        plt.ylim(bottom=1)
        plt.title(title, fontsize=12)
        plt.legend(frameon=False, loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, fname), dpi=300)
        plt.close()

    # 调用（代替之前两个单独的直方图）
    rowmax_hist_both(S0, globals().get("thr0", None),
                     S_eval, globals().get("thr1", None), #S_eval  S_ref_vis
                     "hist_rowmax_both.png",
                     "Row-max distribution with thresholds (coarse & refined)")

    # ------------------------- 3) Recall@K -------------------------
    def recall_at_k(A, idx, ks=(1, 5, 10, 20, 50, 100)):
        if A is None:
            return np.zeros(len(ks))
        order = np.argsort(-A, axis=1)  # desc
        recalls = []
        for K in ks:
            hit = 0
            for i in idx:
                true = gt_partner[i]
                if true < 0:
                    continue
                if true in order[i, :K]:
                    hit += 1
            recalls.append(hit / len(idx))
        return np.array(recalls)

    Ks = np.array([1, 5, 10, 20, 50, 100])
    R0 = recall_at_k(S0, idx_l, Ks)
    R1 = recall_at_k(S_ref_vis, idx_l, Ks)

    plt.figure(figsize=(5.8, 4.3))
    plt.plot(Ks, R0, marker='o', label='coarse S0')
    if S_ref_vis is not None:
        plt.plot(Ks, R1, marker='o', label='refined (GCC-PHAT)')
    plt.xlabel("K");
    plt.ylabel("Recall@K");
    plt.title("Retrieval performance (lensed only)")
    plt.legend(frameon=False);
    plt.grid(True, linestyle=':')
    plt.tight_layout();
    plt.savefig(os.path.join(FIG_DIR, "recall_at_k.png"), dpi=300);
    plt.close()

    # ---------- helpers for ROC/PR (保持与原逻辑一致) ----------
    def pos_neg_scores(A):
        pos, neg = [], []
        for i in idx_l:
            j = gt_partner[i]
            s_pos = A[i, j]
            s_all = A[i].copy()
            s_all[j] = -1.0
            s_neg = float(s_all.max())
            pos.append(s_pos)
            neg.append(s_neg)
        return np.array(pos), np.array(neg)

    # Fig 4: ROC & PR — overlay coarse & refined in one figure each (both axes in log scale)
    def plot_roc_pr_both(A0, A1, roc_name="roc_both.png", pr_name="pr_both.png"):
        eps = 1e-6  # avoid zeros/ones on log axes
        curves = []

        for A, tag, color in [(A0, "coarse", "#1f77b4"), (A1, "refined", "#ff7f0e")]:
            if A is None:
                continue
            pos, neg = pos_neg_scores(A)
            y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
            s = np.concatenate([pos, neg])

            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            ap = average_precision_score(y, s)
            AUC = auc(fpr, tpr)

            # best-F1 (用于 PR 图标注)
            f1 = 2 * prec * rec / (prec + rec + 1e-12)
            k = int(np.nanargmax(f1))

            curves.append(dict(
                tag=tag, color=color,
                fpr=fpr, tpr=tpr, AUC=AUC,
                rec=rec, prec=prec, AP=ap,
                bestR=float(rec[k]), bestP=float(prec[k]), bestF1=float(f1[k])
            ))

        # ---------------- ROC (coarse vs refined) ----------------
        plt.figure(figsize=(5.6, 4.3))
        for c in curves:
            fpr = np.clip(c["fpr"], eps, 1 - eps)
            tpr = np.clip(c["tpr"], eps, 1 - eps)
            plt.plot(fpr, tpr, label=f"{c['tag']} (AUC={c['AUC']:.3f})", color=c["color"])
        # 对数坐标下的“随机猜测”参考线 y=x
        xx = np.logspace(np.log10(eps), np.log10(1 - eps), 200)
        plt.plot(xx, xx, linestyle='--', linewidth=1, color="#999")

        plt.xscale("log");
        plt.yscale("log")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC (coarse vs refined)")
        plt.legend(frameon=False)

        plt.grid(True, linestyle=":", which="both")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, roc_name), dpi=300)
        plt.close()

        # ---------------- PR (coarse vs refined) ----------------
        plt.figure(figsize=(5.6, 4.3))
        for c in curves:
            rec = np.clip(c["rec"], eps, 1 - eps)
            prec = np.clip(c["prec"], eps, 1 - eps)
            plt.plot(rec, prec, label=f"{c['tag']} (AP={c['AP']:.3f})", color=c["color"])
            # best-F1 标记（同样裁剪）
            br = max(min(c["bestR"], 1 - eps), eps)
            bp = max(min(c["bestP"], 1 - eps), eps)
            plt.scatter([br], [bp], s=26, color=c["color"], zorder=5)

        plt.xscale("log");
        plt.yscale("log")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("PR (coarse vs refined)")
        plt.legend(frameon=False)

        plt.grid(True, linestyle=":", which="both")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, pr_name), dpi=300)
        plt.close()

    # 调用（代替原先的两次单独 plot_roc_pr 调用）
    plot_roc_pr_both(S0, S_ref_vis)

    # ------------------------- 5) Lag histogram (true vs false) -------------------------
    if globals().get("USE_GCC", True):
        # 优先使用 rows1（若你的主流程已生成）；否则从 top-1 互选候选对中临时估计
        true_lags, false_lags = [], []
        if "rows1" in globals() and rows1:
            true_lags = [r["lag"] for r in rows1 if r.get("lag") is not None and r.get("is_true", 0) == 1]
            false_lags = [r["lag"] for r in rows1 if r.get("lag") is not None and r.get("is_true", 0) == 0]
        else:
            sigs = _get_whiten_signals()
            if sigs is not None:
                # mutual top-1 & similarity>median 作为候选
                top1 = S0.argmax(axis=1)
                cand = [(i, j) for i, j in enumerate(top1) if top1[j] == i and S0[i, j] >= np.median(S0)]
                for i, j in cand:
                    lag, sc = _gcc_phat(sigs[i], sigs[j], sr=4096, max_tau=2.0)
                    if gt_partner[i] == j:
                        true_lags.append(lag)
                    else:
                        false_lags.append(lag)

        if len(true_lags) + len(false_lags) > 0:
            lo = min(true_lags + false_lags) - 20;
            hi = max(true_lags + false_lags) + 20
            bins = np.linspace(lo, hi, 60)
            plt.figure(figsize=(5.8, 4.3))
            if true_lags:  plt.hist(true_lags, bins=bins, alpha=0.8, label="true pairs")
            if false_lags: plt.hist(false_lags, bins=bins, alpha=0.5, label="false pairs")
            plt.xlabel("Estimated lag (samples)");
            plt.ylabel("Count")
            plt.title("GCC-PHAT lag distribution")
            plt.legend(frameon=False);
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, "lag_hist_true_false.png"), dpi=300);
            plt.close()

    # ------------------------- 6) Ablation bar (coarse vs refined) -------------------------
    def _bar_if_available(stats0, stats1, fname):
        if stats0 is None or stats1 is None:
            return
        names = ["precision", "recall", "f1"]
        v0 = [float(stats0[k]) for k in names]
        v1 = [float(stats1[k]) for k in names]
        x = np.arange(len(names));
        w = 0.35
        plt.figure(figsize=(5.8, 4.0))
        plt.bar(x - w / 2, v0, width=w, label="coarse")
        plt.bar(x + w / 2, v1, width=w, label="refined")
        plt.xticks(x, names);
        plt.ylim(0, 1);
        plt.ylabel("score")
        plt.title("Ablation: GCC-PHAT refinement");
        plt.legend(frameon=False)
        plt.tight_layout();
        plt.savefig(os.path.join(FIG_DIR, fname), dpi=300);
        plt.close()

    _bar_if_available(globals().get("stats0"), globals().get("stats1"), "ablation_bars.png")

    # ------------------------- 7) t-SNE (三类上色 + 真配对连线) -------------------------
    try:
        Z_tsne = Z
        take = min(1500, Z_tsne.shape[0])
        sel = np.random.RandomState(0).choice(Z_tsne.shape[0], size=take, replace=False)
        xy = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=0).fit_transform(
            Z_tsne[sel])

        # 颜色映射
        tag_color = {"L1": "#1f77b4", "L2": "#ff7f0e", "U": "#9aa0a6"}
        colors = [tag_color[meta_te[i]["tag"]] for i in sel]
        plt.figure(figsize=(6.2, 5.0))
        plt.scatter(xy[:, 0], xy[:, 1], s=10, c=colors, alpha=0.9)

        # 真配对连线（仅在选中子集里）
        pid_to_idx = {}
        for i in sel:
            m = meta_te[i]
            if m["tag"] == "U": continue
            pid_to_idx.setdefault(m["idx_in_file"], []).append(i)
        for k, indices in pid_to_idx.items():
            if len(indices) != 2:
                continue
            a, b = indices
            try:
                ia = int(np.where(sel == a)[0][0]);
                ib = int(np.where(sel == b)[0][0])
                plt.plot([xy[ia, 0], xy[ib, 0]], [xy[ia, 1], xy[ib, 1]], c="#444", lw=0.8, alpha=0.8)
            except Exception:
                pass

        from matplotlib.lines import Line2D
        legend_elems = [
            Line2D([0], [0], marker='o', color='w', label='L1', markerfacecolor=tag_color["L1"], markersize=6),
            Line2D([0], [0], marker='o', color='w', label='L2', markerfacecolor=tag_color["L2"], markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Unlensed', markerfacecolor=tag_color["U"], markersize=6)]
        plt.legend(handles=legend_elems, frameon=False, loc="best")
        plt.title("t-SNE of test embeddings");
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "tsne_labeled.png"), dpi=300);
        plt.close()
    except Exception as e:
        print("[tsne] skipped:", e)

    # ------------------------- 8) Threshold sweep (#pairs & F1) -------------------------
    def sweep_threshold(A, gt_partner, steps=40):
        xs, n_pairs, f1s = [], [], []
        lo, hi = 0.1, 0.99
        for thr in np.linspace(lo, hi, steps):
            edges, _ = build_edges_from_scores(A, thr)  # 你已有的构图函数
            pairs, _ = max_weight_matching(edges, A.shape[0])  # 你已有的匹配函数
            tp, fp = split_tp_fp(pairs, gt_partner)  # 你已有的评估函数
            P = len(pairs)
            precision = len(tp) / P if P > 0 else 0.0
            recall = len(tp) / N_true_pairs if N_true_pairs > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall + 1e-12)
            xs.append(thr);
            n_pairs.append(P);
            f1s.append(f1)
        return np.array(xs), np.array(n_pairs), np.array(f1s)

    try:
        xs0, np0, f10 = sweep_threshold(S0, gt_partner)
        xs1, np1, f11 = sweep_threshold(S_eval if S_ref_vis is not None else S0, gt_partner)
        plt.figure(figsize=(6.4, 4.3))
        ax1 = plt.gca()
        ax1.plot(xs0, np0, label="#pairs (coarse)")
        ax1.plot(xs1, np1, label="#pairs (refined)")
        ax1.set_xlabel("threshold");
        ax1.set_ylabel("#pairs")
        ax2 = ax1.twinx()
        ax2.plot(xs0, f10, linestyle='--', label="F1 (coarse)")
        ax2.plot(xs1, f11, linestyle='--', label="F1 (refined)")
        ax2.set_ylabel("F1")
        lns = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lns, [l.get_label() for l in lns], loc="center right", frameon=False)
        plt.title("Threshold sweep: #pairs and F1");
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "threshold_sweep.png"), dpi=300);
        plt.close()
    except Exception as e:
        print("[sweep] skipped:", e)

    print(f"[figs] all figures saved to: {FIG_DIR}")
    # ====== [END ADD] ======

    # 导出 xlsx
    write_summary_xlsx(os.path.join(OUT_DIR, "summary.xlsx"), {
        "N_test": N_te, "N_true_pairs": N_true_pairs,
        "thr0": thr0, "thr1": thr1,
        "use_gcc": USE_GCC, "topk": TOPK,
        **{f"coarse_{k}": v for k,v in stats0.items()},
        **{f"refined_{k}": v for k,v in stats1.items()},
    })
    write_pairs_detailed_xlsx(os.path.join(OUT_DIR, "pairs_detailed_coarse.xlsx"),  "coarse",  rows0)
    write_pairs_detailed_xlsx(os.path.join(OUT_DIR, "pairs_detailed_refined.xlsx"), "refined", rows1)

    if SAVE_XLSX_MATRICES:
        write_matrix_xlsx(os.path.join(OUT_DIR, "S0_coarse.xlsx"),    "S0",       S0, round_decimals=ROUND_XLSX)
        write_matrix_xlsx(os.path.join(OUT_DIR, "S_refined_S.xlsx"),  "S_refined",S_ref, round_decimals=ROUND_XLSX)
        write_matrix_xlsx(os.path.join(OUT_DIR, "S_refined_L.xlsx"),  "L",       L,  as_int=True)

    print(f"[done] all finished in {(time.time()-t0):.1f}s | outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
