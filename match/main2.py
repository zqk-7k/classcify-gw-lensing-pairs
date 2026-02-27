import os
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

import config2 as cfg
import data
import model
import utils

# ==========================================
# 1. DDP 初始化环境
# ==========================================
def setup_ddp():
    if not dist.is_initialized():
        # 自动识别环境，支持多进程启动
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank
    return 0

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


# ==========================================
# 2. 修改训练逻辑 (适配 DDP)
# ==========================================
def train_epoch(encoder, loader, optimizer, loss_fn, device, is_ddp):
    encoder.train()
    if is_ddp:
        loader.sampler.set_epoch(dist.get_rank())  # 确保每轮数据打乱不同

    total_loss = 0.0
    for xa, xb in loader:
        xa, xb = xa.to(device), xb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(encoder(xa), encoder(xb))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # 如果是DDP，需要汇总所有卡的 Loss
    if is_ddp:
        dist.all_reduce(torch.tensor(total_loss).to(device))
        total_loss = total_loss / dist.get_world_size()

    return total_loss / len(loader)

# def train_epoch(encoder, loader, optimizer, loss_fn, device):
#     encoder.train()
#     total = 0.0
#     for xa, xb in loader:
#         xa, xb = xa.to(device), xb.to(device)
#         loss = loss_fn(encoder(xa), encoder(xb))
#         optimizer.zero_grad();
#         loss.backward();
#         optimizer.step()
#         total += loss.item() * xa.size(0)
#     return total / len(loader.dataset)


def val_epoch(encoder, loader, loss_fn, device):
    encoder.eval()
    total = 0.0
    with torch.no_grad():
        for xa, xb in loader:
            xa, xb = xa.to(device), xb.to(device)
            loss = loss_fn(encoder(xa), encoder(xb))
            total += loss.item() * xa.size(0)
    return total / len(loader.dataset)


def embed_all(encoder, X, device, target_len):
    ds = data.SeriesDataset(X, target_len)
    dl = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False)
    encoder.eval()
    Z = []
    with torch.no_grad():
        for x in dl:
            Z.append(encoder(x.to(device)).cpu())
    Z = torch.cat(Z, dim=0).numpy()
    # L2 normalize
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


# def load_mixed_lensed(paths_l1, paths_l2, limit, offset=0):
#     X1_all, m1_all, X2_all, m2_all = [], [], [], []
#     for p1, p2 in zip(paths_l1, paths_l2):
#         # 识别来源字符串
#         source_type = "PM" if "pm" in p1 else "SIS"
#
#         # 【修复1】Tag 必须是 "L1" 和 "L2"，否则后续没法配对
#         # 【修复2】把 source_type 传给 file_suffix，用于生成唯一的 unique_id (如 L1_PM_0)
#         curr_x1, curr_m1 = data.load_npz_series(p1, "L1", max_count=offset + limit, file_suffix=source_type)
#         curr_x2, curr_m2 = data.load_npz_series(p2, "L2", max_count=offset + limit, file_suffix=source_type)
#
#         # 切片取后半部分
#         if len(curr_x1) > offset:
#             X1_all.extend(curr_x1[offset:])
#             m1_all.extend(curr_m1[offset:])
#             X2_all.extend(curr_x2[offset:])
#             m2_all.extend(curr_m2[offset:])
#             print(f"  -> Loaded {len(curr_x1[offset:])} pairs from {source_type} (Skipped {offset})")
#     return X1_all, m1_all, X2_all, m2_all
#
#
# def build_ground_truth_fixed(meta_all):
#     """
#     修复版真值构建：基于 unique_id 进行精确匹配。
#     解决了混合数据集(PM+SIS)索引冲突的问题。
#     """
#     N = len(meta_all)
#     gt = np.full(N, -1, dtype=int)
#
#     # 1. 建立 unique_id -> index 的映射表
#     # ID 格式示例: "L1_PM_10", "L2_SIS_5"
#     id_to_idx = {}
#     for i, m in enumerate(meta_all):
#         if "unique_id" in m:
#             id_to_idx[m["unique_id"]] = i
#
#     # 2. 查找伙伴
#     for i, m in enumerate(meta_all):
#         uid = m.get("unique_id", "")
#         if not uid: continue
#
#         target_id = None
#         # 如果我是 L1，找对应的 L2 (保持后缀不变)
#         if m["tag"] == "L1":
#             target_id = uid.replace("L1", "L2", 1)
#         # 如果我是 L2，找对应的 L1
#         elif m["tag"] == "L2":
#             target_id = uid.replace("L2", "L1", 1)
#
#         # 如果找到了伙伴的 ID，记录其索引
#         if target_id and target_id in id_to_idx:
#             gt[i] = id_to_idx[target_id]
#
#     return gt
#
# def load_unlensed(paths, limit, offset=0):
#     X_all, m_all = [], []
#     current_skip = offset
#     for i, path in enumerate(paths):
#         if len(X_all) >= limit: break
#
#         # 区分 npy/npz
#         if path.endswith('.npy'):
#             x, m = data.load_npy_series(path, "U", max_count=None, file_suffix=str(i))
#         else:
#             x, m = data.load_npz_series(path, "U", max_count=None, file_suffix=str(i))
#
#         # 跳过逻辑
#         if current_skip > 0:
#             if len(x) > current_skip:
#                 x = x[current_skip:]
#                 m = m[current_skip:]
#                 current_skip = 0
#             else:
#                 current_skip -= len(x)
#                 continue
#
#                 # 截取逻辑
#         if len(X_all) + len(x) > limit:
#             needed = limit - len(X_all)
#             x = x[:needed]
#             m = m[:needed]
#
#         X_all.extend(x)
#         m_all.extend(m)
#     return X_all, m_all


def main():
    t0 = time.time()
    os.makedirs(cfg.OUT_DIR, exist_ok=True)

    # --- DDP 开关设定 ---
    # 逻辑：如果 cfg 开启了 DDP 且环境中有 LOCAL_RANK，则进入 DDP
    use_ddp = getattr(cfg, "USE_DDP", False) and "LOCAL_RANK" in os.environ
    local_rank = 0
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 只让主进程打印
    is_main_process = (not use_ddp) or (dist.get_rank() == 0)

    if use_ddp:
        local_rank = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
        print(f"[DDP] Rank {dist.get_rank()} started on GPU {local_rank}")
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # =========================================================================
    # Phase 1: 准备训练/验证集 (只加载用于学习的部分)
    # =========================================================================
    print("\n[Phase 1] Loading TRAIN/VAL Data...")
    if is_main_process: print("[Phase 1] Loading Data...")

    # 1. 加载混合透镜数据 (PM + SIS) - 仅读取前 TRAIN_LIMIT_PER_FILE 个
    # 注意：这里调用的是我在上一轮回复中提供的 load_mixed_lensed，你需要把它定义在 main 函数外面
    X1_tr, m1_tr, X2_tr, m2_tr = data.load_mixed_lensed(
        cfg.L1_PATHS, cfg.L2_PATHS, limit=cfg.TRAIN_LIMIT_PER_FILE, offset=0
    )

    # 2. 加载非透镜数据 (用于训练背景) - 仅读取前 UNL_TRAIN_LIMIT_TOTAL 个
    # 同理，需要定义 load_unlensed
    Xu_tr, mu_tr = data.load_unlensed(cfg.UNL_PATHS, limit=cfg.UNL_TRAIN_LIMIT_TOTAL, offset=0)

    # 3. 内部划分 Train/Val (例如 9:1)，不分 Test (Test单独加载)
    N_lensed = len(X1_tr)
    N_unl = len(Xu_tr)
    # 统一长度 T
    if N_lensed > 0:
        T = len(X1_tr[0])
    elif N_unl > 0:
        T = len(Xu_tr[0])
    else:
        T = 98304  # 默认值防止空

    print(f"[load] Train Pool: Lensed Pairs={N_lensed}, Unlensed={N_unl}, Len={T}")

    # 临时修改 split 比例 (只分 train/val)
    split_ratios = dict(train=0.9, val=0.1, test=0.0)
    (tr_p, va_p, _), (tr_u, va_u, _) = data.event_level_split(N_lensed, N_unl, split_ratios, cfg.SEED)

    # 4. 构造 DataLoader
    tr_ds = data.PairDataset(X1_tr, X2_tr, tr_p, Xu_tr, tr_u, T, cfg)
    va_ds = data.PairDataset(X1_tr, X2_tr, va_p, Xu_tr, va_u, T, cfg)
    tr_loader = DataLoader(tr_ds, cfg.BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(va_ds, cfg.BATCH_SIZE, shuffle=False)

    # =========================================================================
    # Phase 2: 模型训练
    # =========================================================================
    print("\n[Phase 2] Training...")

    # 初始化模型
    net = model.Encoder1D(d_model=cfg.D_MODEL, emb_dim=cfg.EMB_DIM).to(device)
    # net = model.MambaEncoder(d_model=cfg.D_MODEL, emb_dim=cfg.EMB_DIM, n_layers=cfg.N_LAYERS).to(device)
    print(f"[Model] Initialized. Params: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")

    crit = model.NTXentLoss(cfg.TAU)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

    best_loss = float('inf')
    # 简单的训练循环
    for ep in range(1, cfg.EPOCHS + 1):
        tr_l = train_epoch(net, tr_loader, opt, crit, device)
        va_l = val_epoch(net, va_loader, crit, device)
        print(f"Epoch {ep}: tr={tr_l:.4f}, va={va_l:.4f}")
        if va_l < best_loss:
            best_loss = va_l
            torch.save(net.state_dict(), os.path.join(cfg.OUT_DIR, "best.pt"))

        if ep % 50 == 0:
            ckpt_name = f"model_ep{ep}.pt"
            torch.save(net.state_dict(), os.path.join(cfg.OUT_DIR, ckpt_name))
            print(f"  [Checkpoint] Saved {ckpt_name}")
    # =========================================================================
    # Phase 3: 准备测试集 ("大海捞针" 场景)
    # =========================================================================
    print("\n[Phase 3] Loading TEST Data (Needle in Haystack)...")

    # 1. 释放训练内存 (重要！防止 OOM)
    del X1_tr, m1_tr, X2_tr, m2_tr, Xu_tr, mu_tr, tr_loader, va_loader
    import gc;
    gc.collect();
    torch.cuda.empty_cache()

    # 2. 加载完全不重叠的测试数据 (使用 offset 跳过训练数据)
    # 比如：跳过前 1000 个，再读 50 个用于抽取
    X1_te_pool, m1_te_pool, X2_te_pool, m2_te_pool = data.load_mixed_lensed(
        cfg.L1_PATHS, cfg.L2_PATHS,
        limit=cfg.TEST_LIMIT_PER_FILE,
        offset=cfg.TRAIN_LIMIT_PER_FILE
    )

    # 非透镜：跳过前 8000 个，再读 2000 个
    Xu_te_pool, mu_te_pool = data.load_unlensed(
        cfg.UNL_PATHS,
        limit=cfg.UNL_TEST_LIMIT,
        offset=cfg.UNL_TEST_OFFSET
    )

    # 3. 构造 "大海捞针" 列表
    final_X_te = []
    final_m_te = []

    # (A) 注入透镜信号 ("针")：例如 5 对 PM + 5 对 SIS
    pm_count = 0
    sis_count = 0
    target_each = 5

    for i in range(len(X1_te_pool)):
        tag = m1_te_pool[i]['tag']
        # 简单逻辑：取前N个符合条件的
        if tag == "PM" and pm_count < target_each:
            final_X_te.append(X1_te_pool[i]);
            final_X_te.append(X2_te_pool[i])
            final_m_te.append(m1_te_pool[i]);
            final_m_te.append(m2_te_pool[i])
            pm_count += 1
        elif tag == "SIS" and sis_count < target_each:
            final_X_te.append(X1_te_pool[i]);
            final_X_te.append(X2_te_pool[i])
            final_m_te.append(m1_te_pool[i]);
            final_m_te.append(m2_te_pool[i])
            sis_count += 1

    print(f"  Needles injected: {pm_count} PM pairs + {sis_count} SIS pairs")

    # (B) 注入所有背景噪音 ("大海")
    final_X_te.extend(Xu_te_pool)
    final_m_te.extend(mu_te_pool)

    N_total_test = len(final_X_te)
    print(f"  Final Haystack Size: {N_total_test} waveforms (Needles + Noise)")

    # =========================================================================
    # Phase 4: 推理与评估 (这里就是你问的“接哪里”)
    # =========================================================================

    # 1. 加载最佳模型
    net.load_state_dict(torch.load(os.path.join(cfg.OUT_DIR, "best.pt")))

    # 2. 计算真值表 (基于 final_m_te)
    # gt_partner = utils.build_ground_truth(final_m_te)
    gt_partner = data.build_ground_truth_fixed(final_m_te)
    N_true_pairs = sum(1 for x in gt_partner if x >= 0) // 2
    print(f"[Info] Test True Pairs: {N_true_pairs}")

    # 3. 嵌入所有测试数据
    # 注意：调用的是 main.py 里定义的 embed_all，不是 model.embed_all
    Z = embed_all(net, final_X_te, device, T)

    # 4. 计算相似度矩阵
    S0 = Z @ Z.T
    np.fill_diagonal(S0, -1)

    # --- 接原本的评估代码 (变量名已适配) ---

    # 自动阈值
    thr0 = cfg.THRESHOLD if cfg.THRESHOLD else utils.auto_threshold(S0.max(1))
    edges0, _ = utils.build_edges_from_scores(S0, thr0)

    # 最大权匹配 (注意用 N_total_test 替换了 N_te)
    pairs0, _ = utils.max_weight_matching(edges0, N_total_test)

    # 【打印 Coarse 结果】
    # 注意用 final_m_te 替换了 m_te
    stats0, rows0 = utils.evaluate_and_print(
        pairs0, "coarse", gt_partner, N_true_pairs, final_m_te, S0, cfg.USE_GCC, L_matrix=None
    )

    # --- 精细匹配 (Refined / GCC-PHAT) ---
    if cfg.USE_GCC:
        print("[Info] Refining scores with GCC-PHAT...")
        # 注意用 final_X_te
        S_ref, L = utils.refine_scores(final_X_te, S0, topk=cfg.TOPK)

        # Refined 阈值
        thr1 = cfg.THRESHOLD if cfg.THRESHOLD else utils.auto_threshold(S_ref.max(1))
        edges1, _ = utils.build_edges_from_scores(S_ref, thr1)
        pairs1, _ = utils.max_weight_matching(edges1, N_total_test)

        # 【打印 Refined 结果】
        stats1, rows1 = utils.evaluate_and_print(
            pairs1, "refined", gt_partner, N_true_pairs, final_m_te, S_ref, cfg.USE_GCC, L_matrix=L
        )
    else:
        S_ref, L = None, None
        stats1, rows1 = None, []
        thr1 = None

    # --- 绘图与导出 ---
    # 调用 utils 绘图
    # utils.plot_all_figures(...)

    # 导出 Excel
    if cfg.SAVE_XLSX:
        utils.write_pairs_detailed_xlsx(os.path.join(cfg.OUT_DIR, "pairs_coarse.xlsx"), "coarse", rows0)
        if cfg.USE_GCC:
            utils.write_pairs_detailed_xlsx(os.path.join(cfg.OUT_DIR, "pairs_refined.xlsx"), "refined", rows1)

    print(f"[Done] Finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()