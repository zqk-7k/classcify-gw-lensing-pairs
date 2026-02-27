import os
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import config3 as cfg
import data
import model
import utils


# ==========================================
# 1. DDP 环境管理
# ==========================================
def setup_ddp():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank
    return 0


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


# ==========================================
# 2. 训练/验证核心逻辑 (强化版)
# ==========================================
def train_epoch(encoder, loader, optimizer, loss_fn, device, is_ddp, epoch):
    encoder.train()
    if is_ddp:
        loader.sampler.set_epoch(epoch)

    pbar = tqdm(loader, desc=f"Epoch {epoch}", disable=(is_ddp and dist.get_rank() != 0))
    total_loss = 0.0

    for xa, xb in pbar:
        # xa, xb = xa.to(device, non_blocking=True), xb.to(device, non_blocking=True)
        xa = xa.to(device, non_blocking=True).contiguous().clone()
        xb = xb.to(device, non_blocking=True).contiguous().clone()
        optimizer.zero_grad()

        # 使用 Mamba2 建议开启自动混合精度 (AMP) 提速并省显存
        with torch.cuda.amp.autocast():
            z1, z2 = encoder(xa), encoder(xb)
            loss = loss_fn(z1, z2)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    if is_ddp:
        avg_tensor = torch.tensor(avg_loss).to(device)
        dist.all_reduce(avg_tensor, op=dist.ReduceOp.SUM)
        avg_loss = avg_tensor.item() / dist.get_world_size()
    return avg_loss


def val_epoch(encoder, loader, loss_fn, device, is_ddp):
    encoder.eval()
    total_loss = 0.0
    with torch.no_grad():
        for xa, xb in loader:
            xa, xb = xa.to(device), xb.to(device)
            loss = loss_fn(encoder(xa), encoder(xb))
            total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    if is_ddp:
        avg_tensor = torch.tensor(avg_loss).to(device)
        dist.all_reduce(avg_tensor, op=dist.ReduceOp.SUM)
        avg_loss = avg_tensor.item() / dist.get_world_size()
    return avg_loss


# ==========================================
# 3. 数据加载辅助函数
# ==========================================
def load_mixed_lensed(paths_l1, paths_l2, limit, offset=0):
    X1_all, m1_all, X2_all, m2_all = [], [], [], []
    for p1, p2 in zip(paths_l1, paths_l2):
        source_type = "PM" if "pm" in p1.lower() else "SIS"
        curr_x1, curr_m1 = data.load_npz_series(p1, "L1", max_count=offset + limit, file_suffix=source_type)
        curr_x2, curr_m2 = data.load_npz_series(p2, "L2", max_count=offset + limit, file_suffix=source_type)
        if len(curr_x1) > offset:
            X1_all.extend(curr_x1[offset:offset + limit])
            m1_all.extend(curr_m1[offset:offset + limit])
            X2_all.extend(curr_x2[offset:offset + limit])
            m2_all.extend(curr_m2[offset:offset + limit])
    return X1_all, m1_all, X2_all, m2_all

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
    # torch.autograd.set_detect_anomaly(True)
    t0 = time.time()
    # DDP 环境检测
    use_ddp = getattr(cfg, "USE_DDP", False) and "LOCAL_RANK" in os.environ
    local_rank = 0
    if use_ddp:
        local_rank = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    is_main = (not use_ddp) or (dist.get_rank() == 0)
    if is_main: os.makedirs(cfg.OUT_DIR, exist_ok=True)

    # --- Phase 1: 加载训练数据 ---
    if is_main: print("\n[Phase 1] Loading TRAIN/VAL Data...")
    X1_tr, m1_tr, X2_tr, m2_tr = load_mixed_lensed(cfg.L1_PATHS, cfg.L2_PATHS, cfg.TRAIN_LIMIT_PER_FILE)
    Xu_tr, mu_tr = data.load_unlensed(cfg.UNL_PATHS, limit=cfg.UNL_TRAIN_LIMIT_TOTAL)

    target_len = 98304
    split_ratios = {'train': 0.9, 'val': 0.1, 'test': 0.0}
    (tr_p, va_p, _), (tr_u, va_u, _) = data.event_level_split(len(X1_tr), len(Xu_tr), split_ratios, cfg.SEED)

    tr_ds = data.PairDataset(X1_tr, X2_tr, tr_p, Xu_tr, tr_u, target_len, cfg)
    va_ds = data.PairDataset(X1_tr, X2_tr, va_p, Xu_tr, va_u, target_len, cfg)

    # main3.py 中的 DataLoader 修正
    tr_loader = DataLoader(
        tr_ds,
        batch_size=cfg.BATCH_SIZE,
        sampler=DistributedSampler(tr_ds) if use_ddp else None,
        shuffle=(not use_ddp),
        num_workers=4,
        pin_memory=True,
        drop_last=True  # 核心修正：防止最后一个不整齐的 Batch 触发 stride 报错
    )
    va_loader = DataLoader(va_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=4)

    # --- Phase 2: 训练 ---
    # 使用你最新要求的高性能 Mamba2Hydra 模型
    # net = model.Mamba2HydraEncoder(d_model=cfg.D_MODEL, emb_dim=cfg.EMB_DIM, n_layers=cfg.N_LAYERS).to(device)

    net = model.Mamba2ResFlowEncoder(
        d_model=cfg.D_MODEL,
        emb_dim=cfg.EMB_DIM,
        n_layers=cfg.N_LAYERS
    ).to(device)

    if use_ddp:
        net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)

    if use_ddp:
        # net = DDP(net, device_ids=[local_rank], output_device=local_rank)
        net = DDP(net, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    crit = model.NTXentLoss(cfg.TAU)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)

    if is_main: print(f"[Model] {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M Params. Training starts...")

    best_loss = float('inf')
    for ep in range(1, cfg.EPOCHS + 1):
        tr_loss = train_epoch(net, tr_loader, optimizer, crit, device, use_ddp, ep)
        va_loss = val_epoch(net, va_loader, crit, device, use_ddp)
        scheduler.step()

        if is_main:
            print(
                f"Epoch {ep} | Tr_Loss: {tr_loss:.4f} | Va_Loss: {va_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            if va_loss < best_loss:
                best_loss = va_loss
                torch.save(net.state_dict(), os.path.join(cfg.OUT_DIR, "best.pt"))
            if ep % 50 == 0:
                torch.save(net.state_dict(), os.path.join(cfg.OUT_DIR, f"ckpt_ep{ep}.pt"))

    # --- Phase 3 & 4: 推理评估 (仅在主进程执行) ---
    if is_main:
        print("\n[Phase 3] Evaluation (Main Process Only)...")
        # 清理训练内存
        del X1_tr, Xu_tr, tr_loader, va_loader
        torch.cuda.empty_cache()

        # 加载测试集 (大海捞针)
        X1_te, m1_te, X2_te, m2_te = load_mixed_lensed(cfg.L1_PATHS, cfg.L2_PATHS, cfg.TEST_LIMIT_PER_FILE,
                                                       cfg.TRAIN_LIMIT_PER_FILE)
        Xu_te, mu_te = data.load_unlensed(cfg.UNL_PATHS, limit=cfg.UNL_TEST_LIMIT, offset=cfg.UNL_TEST_OFFSET)

        # 注入逻辑
        final_X, final_meta = [], []
        for i in range(len(X1_te)):  # 注入所有测试透镜对
            final_X.extend([X1_te[i], X2_te[i]]);
            final_meta.extend([m1_te[i], m2_te[i]])
        final_X.extend(Xu_te);
        final_meta.extend(mu_te)

        # 嵌入提取
        net.load_state_dict(torch.load(os.path.join(cfg.OUT_DIR, "best.pt")))
        Z = embed_all(net.module if use_ddp else net, final_X, device, target_len)

        # 评估
        gt_partner = data.build_ground_truth_fixed(final_meta)
        S0 = Z @ Z.T
        np.fill_diagonal(S0, -1)

        # Coarse Matching
        thr0 = utils.auto_threshold(S0.max(1))
        edges0, _ = utils.build_edges_from_scores(S0, thr0)
        pairs0, _ = utils.max_weight_matching(edges0, len(final_X))
        utils.evaluate_and_print(pairs0, "Coarse", gt_partner, len(X1_te), final_meta, S0, False)
        utils.analyze_and_save_dist(pairs0, S0, gt_partner, os.path.join(cfg.OUT_DIR, "coarse_dist.csv"))

        if cfg.USE_GCC:
            S_ref, L = utils.refine_scores(final_X, S0, topk=cfg.TOPK)
            thr1 = utils.auto_threshold(S_ref.max(1))
            edges1, _ = utils.build_edges_from_scores(S_ref, thr1)
            pairs1, _ = utils.max_weight_matching(edges1, len(final_X))
            utils.evaluate_and_print(pairs1, "Refined", gt_partner, len(X1_te), final_meta, S_ref, True, L)
            utils.analyze_and_save_dist(pairs1, S_ref, gt_partner, os.path.join(cfg.OUT_DIR, "refined_dist.csv"))

    if use_ddp: cleanup_ddp()
    print(f"\n[Done] Total Time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()