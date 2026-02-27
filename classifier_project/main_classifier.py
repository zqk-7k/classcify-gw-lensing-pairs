# main_classifier.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

import config_classifier as cfg
import data_classifier as data_lib
import model_classifier as model_lib


# ================= DDP Setup =================
def setup_ddp():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank, True
    else:
        return 0, False


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


# ================= Train Loop =================
def train_epoch(model, loader, opt, crit, device, epoch):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)

    for i, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)

        opt.zero_grad()
        logits = model(inputs).squeeze(1)  # [B, 1] -> [B]
        loss = crit(logits, labels)
        loss.backward()
        opt.step()

        total_loss += loss.item()

        # Metrics check
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


# ================= Val Loop =================
def val_epoch(model, loader, crit, device):
    model.eval()
    total_loss = 0
    all_probs, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in enumerate(loader):
            # loader 返回的格式是 (idx, (data, label)) 还是 (data, label)?
            # 这里要注意 enumerate 的行为。DataLoader 直接返回 batch
            inputs, labels = inputs if not isinstance(inputs, int) else labels

            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs).squeeze(1)
            loss = crit(logits, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    preds = [1 if p > 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_labels, preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5

    return avg_loss, acc, auc


# ================= Main =================
def main():
    local_rank, is_ddp = setup_ddp()
    is_main = (local_rank == 0)
    device = torch.device(f"cuda:{local_rank}")

    if is_main:
        print(f"[Init] DDP={is_ddp}, Mode={cfg.DATA_MODE}, Model={cfg.MODEL_TYPE}")
        print(f"[Config] Indep Roll={cfg.AUG_INDEPENDENT_ROLL}, Neg Ratio={cfg.NEG_RATIO}")
        os.makedirs(cfg.OUT_DIR, exist_ok=True)

    # 1. Load Data
    l1 = data_lib.load_npy_data(cfg.L1_PATH)
    l2 = data_lib.load_npy_data(cfg.L2_PATH)
    unl = data_lib.load_npy_data(cfg.UNL_PATHS[0])  # 简单起见只取第一个

    # 划分索引
    n_samples = len(l1)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)

    n_tr = int(n_samples * cfg.SPLIT['train'])
    n_va = int(n_samples * cfg.SPLIT['val'])

    idx_tr = indices[:n_tr]
    idx_va = indices[n_tr:n_tr + n_va]

    tr_ds = data_lib.GWClassifierDataset(l1, l2, unl, idx_tr, mode='train')
    va_ds = data_lib.GWClassifierDataset(l1, l2, unl, idx_va, mode='val')

    if is_ddp:
        tr_sampler = DistributedSampler(tr_ds)
        tr_loader = DataLoader(tr_ds, cfg.BATCH_SIZE, sampler=tr_sampler, num_workers=4, pin_memory=True)
    else:
        tr_loader = DataLoader(tr_ds, cfg.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    va_loader = DataLoader(va_ds, cfg.BATCH_SIZE, shuffle=False, num_workers=4)

    if is_main:
        print(f"[Data] Train samples: {len(tr_ds)} (Dynamic), Val samples: {len(va_ds)} (Fixed)")

    # 2. Model
    model = model_lib.BinaryPeriodicResNet1D(d_model=256, width_scale=4.0).to(device)

    if is_ddp:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank])

    crit = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

    # 3. Training Loop
    best_acc = 0.0

    for ep in range(1, cfg.EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, tr_loader, opt, crit, device, ep)

        # Validation
        va_loss, va_acc, va_auc = val_epoch(model, va_loader, crit, device)

        # Reduce metrics for logging
        if is_ddp:
            metrics = torch.tensor([tr_loss, tr_acc, va_loss, va_acc, va_auc], device=device)
            dist.all_reduce(metrics)
            metrics /= dist.get_world_size()
            tr_loss, tr_acc, va_loss, va_acc, va_auc = metrics.tolist()

        if is_main:
            print(
                f"Ep {ep}: Tr_Loss={tr_loss:.4f} Acc={tr_acc:.4f} | Va_Loss={va_loss:.4f} Acc={va_acc:.4f} AUC={va_auc:.4f}")

            if va_acc > best_acc:
                best_acc = va_acc
                save_dict = model.module.state_dict() if is_ddp else model.state_dict()
                torch.save(save_dict, os.path.join(cfg.OUT_DIR, "best_classifier.pt"))
                print("  --> Saved Best Model")

    cleanup_ddp()


if __name__ == "__main__":
    main()