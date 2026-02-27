# main.py
import os
import time
import torch
import numpy as np
from torch.utils.data import DataLoader

# 导入模块
import config as cfg
import data
import model
import utils


def train_epoch(encoder, loader, optimizer, loss_fn, device):
    encoder.train()
    total = 0.0
    for i, (xa, xb) in enumerate(loader):
        # --- 关键修改：搬运到 GPU ---
        xa, xb = xa.to(device), xb.to(device)

        if i == 0:
            print(f"Input batch shape: {xa.shape}")

        loss = loss_fn(encoder(xa), encoder(xb))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * xa.size(0)
    return total / len(loader.dataset)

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


def main():
    torch.autograd.set_detect_anomaly(True)

    t0 = time.time()
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载数据
    print(f"[Info] Loading data (NPY mode)... Limit L={cfg.LENSED_LIMIT}, U={cfg.UNL_LIMIT}")

    # 读取透镜数据 (使用 load_npy_series)
    # tag="L1"/"L2", file_suffix用于生成 unique_id
    X1, m1 = data.load_npy_series(cfg.L1_PATH, "L1", cfg.LENSED_LIMIT, file_suffix="PM")
    X2, m2 = data.load_npy_series(cfg.L2_PATH, "L2", cfg.LENSED_LIMIT, file_suffix="PM")

    Xu, mu = [], []
    curr_u = 0
    for i, path in enumerate(cfg.UNL_PATHS):
        if cfg.UNL_LIMIT and curr_u >= cfg.UNL_LIMIT: break
        to_read = cfg.UNL_LIMIT - curr_u if cfg.UNL_LIMIT else None

        # 使用 load_npy_series 读取背景/非透镜数据
        x, m = data.load_npy_series(path, "U", to_read, file_suffix=str(i))

        Xu.extend(x)
        mu.extend(m)
        curr_u += len(x)

    # 简单的检查
    if len(X1) == 0:
        print("[Error] No Lensed data loaded! Check your paths in config.py.")
        return

    N1 = len(X1)
    T = max(len(X1[0]), len(X2[0]), len(Xu[0]) if Xu else 0)
    print(f"[Info] Loaded. L1={len(X1)}, L2={len(X2)}, U={len(Xu)}, Len={T}")

    # 2. 切分
    (tr_p, va_p, te_p), (tr_u, va_u, te_u) = data.event_level_split(N1, len(Xu), cfg.SPLIT, cfg.SEED)

    # 3. Dataloader
    tr_ds = data.PairDataset(X1, X2, tr_p, Xu, tr_u, T, cfg)
    va_ds = data.PairDataset(X1, X2, va_p, Xu, va_u, T, cfg)
    tr_loader = DataLoader(tr_ds, cfg.BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, cfg.BATCH_SIZE, shuffle=False)

    # 4. 模型训练
    net = model.Encoder1D(d_model=cfg.D_MODEL, emb_dim=cfg.EMB_DIM).to(device)

    print(f"\n[System] Using device: {device.upper()}")
    # net = model.MambaLibEncoder(
    #     d_model=cfg.D_MODEL,
    #     emb_dim=cfg.EMB_DIM,
    #     n_layers=cfg.N_LAYERS
    # ).to(device)

    # net = model.Mamba2ResFlowEncoder(
    #     d_model=cfg.D_MODEL,
    #     emb_dim=cfg.EMB_DIM,
    #     n_layers=cfg.N_LAYERS
    # ).to(device)

    # 打印一下参数量，确认模型没问题
    print(f"[Model] model Initialized. Params: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")

    crit = model.NTXentLoss(cfg.TAU)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

    best_loss = float('inf')
    for ep in range(1, cfg.EPOCHS + 1):
        tr_l = train_epoch(net, tr_loader, opt, crit, device)
        va_l = val_epoch(net, va_loader, crit, device)
        print(f"Epoch {ep}: tr={tr_l:.4f}, va={va_l:.4f}")
        if va_l < best_loss:
            best_loss = va_l
            torch.save(net.state_dict(), os.path.join(cfg.OUT_DIR, "best.pt"))


    # 5. 测试与评估
    print("\n[Info] Starting evaluation on Test set...")
    net.load_state_dict(torch.load(os.path.join(cfg.OUT_DIR, "best.pt")))

    # 构造测试集数据
    X_te = [X1[i] for i in te_p] + [X2[i] for i in te_p] + [Xu[i] for i in te_u]
    m_te = [m1[i] for i in te_p] + [m2[i] for i in te_p] + [mu[i] for i in te_u]
    N_te = len(X_te)

    # 计算真值表 (Ground Truth)
    gt_partner = utils.build_ground_truth(m_te)
    # 计算测试集中真实的透镜对数量（用于计算 Recall）
    N_true_pairs = sum(1 for x in gt_partner if x >= 0) // 2
    print(f"[Info] Test set size: {N_te}, True Pairs: {N_true_pairs}")

    # --- 1. 粗匹配 (Coarse) ---
    Z = embed_all(net, X_te, device, T)
    S0 = Z @ Z.T
    np.fill_diagonal(S0, -1)

    # 自动阈值
    thr0 = cfg.THRESHOLD if cfg.THRESHOLD else utils.auto_threshold(S0.max(1))
    edges0, _ = utils.build_edges_from_scores(S0, thr0)
    pairs0, _ = utils.max_weight_matching(edges0, N_te)

    # 【打印 Coarse 结果】
    stats0, rows0 = utils.evaluate_and_print(
        pairs0, "coarse", gt_partner, N_true_pairs, m_te, S0, cfg.USE_GCC, L_matrix=None
    )

    # --- 2. 精细匹配 (Refined / GCC-PHAT) ---
    if cfg.USE_GCC:
        print("[Info] Refining scores with GCC-PHAT...")
        # S_ref, L = utils.refine_scores(X_te, S0, topk=cfg.TOPK)
        S_ref, L = utils.refine_scores_gpu(X_te, S0, topk=cfg.TOPK, device=device)

        s_max = S_ref.max()
        if s_max > 1e-12:
            print(f"  -> Normalizing S_ref (Max raw score: {s_max:.4e})")
            S_ref = S_ref / s_max
        else:
            print("  [Warn] S_ref scores are all zero!")

        # Refined 阈值 (通常重新计算)
        thr1 = cfg.THRESHOLD if cfg.THRESHOLD else utils.auto_threshold(S_ref.max(1))
        edges1, _ = utils.build_edges_from_scores(S_ref, thr1)
        pairs1, _ = utils.max_weight_matching(edges1, N_te)

        # 【打印 Refined 结果】
        stats1, rows1 = utils.evaluate_and_print(
            pairs1, "refined", gt_partner, N_true_pairs, m_te, S_ref, cfg.USE_GCC, L_matrix=L
        )
    else:
        S_ref, L = None, None
        stats1, rows1 = None, []
        thr1 = None

    # --- 3. 绘图与导出 ---
    # 调用 utils 里的绘图函数 (如果 utils 里封装好了的话)
    # utils.plot_all_figures(...)

    # 导出 Excel (如果你需要)
    if cfg.SAVE_XLSX:
        utils.write_pairs_detailed_xlsx(os.path.join(cfg.OUT_DIR, "pairs_coarse.xlsx"), "coarse", rows0)
        if cfg.USE_GCC:
            utils.write_pairs_detailed_xlsx(os.path.join(cfg.OUT_DIR, "pairs_refined.xlsx"), "refined", rows1)

    print(f"[Done] Finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()