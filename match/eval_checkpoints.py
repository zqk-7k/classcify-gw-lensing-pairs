import os
import re
import time
import torch
import numpy as np
import glob
from collections import OrderedDict

# 导入您的模块
import config3 as cfg
import data
import model
import utils


# =========================================================
# 🛠️ 1. 强制修复真值逻辑 (Bypass data.py bug)
# =========================================================
def build_ground_truth_strict(meta_all):
    """
    严格版真值构建：
    只允许 L1 和 L2 进行匹配，绝对忽略 U (噪音)。
    解决 '1100 vs 100' 的问题。
    """
    N = len(meta_all)
    gt = np.full(N, -1, dtype=int)
    # 建立 ID 映射表 (只包含透镜)
    id_to_idx = {
        m["unique_id"]: i
        for i, m in enumerate(meta_all)
        if "unique_id" in m and m.get("tag") in ["L1", "L2"]
    }

    for i, m in enumerate(meta_all):
        uid = m.get("unique_id", "")
        tag = m.get("tag", "")

        if not uid or tag == "U":
            continue

        target_id = None
        if tag == "L1":
            target_id = uid.replace("L1", "L2", 1)
        elif tag == "L2":
            target_id = uid.replace("L2", "L1", 1)

        if target_id and target_id in id_to_idx:
            gt[i] = id_to_idx[target_id]

    return gt


# =========================================================
# 🛠️ 2. 核心辅助函数
# =========================================================

def load_checkpoint_compatible(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        return False
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)
        return True
    except Exception:
        return False


def embed_all_safe(encoder, X, device, target_len):
    ds = data.SeriesDataset(X, target_len)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    encoder.eval()
    Z = []
    with torch.no_grad():
        for x in dl:
            x = x.to(device).contiguous()
            with torch.cuda.amp.autocast():
                z = encoder(x)
            Z.append(z.float().cpu())
    if len(Z) > 0:
        Z = torch.cat(Z, dim=0).numpy()
        norm = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        return Z / norm
    return np.array([])


def get_sorted_checkpoints(ckpt_dir):
    if not os.path.exists(ckpt_dir): return []
    files = os.listdir(ckpt_dir)
    checkpoints = []

    # 优先加入 Best
    if "best.pt" in files:
        checkpoints.append((-1, "Best Model", os.path.join(ckpt_dir, "best.pt")))

    ep_pattern = re.compile(r"ckpt_ep(\d+)\.pt")
    ep_files = []
    for f in files:
        match = ep_pattern.search(f)
        if match:
            ep = int(match.group(1))
            ep_files.append((ep, f"Ep {ep}", os.path.join(ckpt_dir, f)))

    ep_files.sort(key=lambda x: x[0])
    return ep_files + checkpoints


def calc_metrics(pairs, gt_partner, N_true_pairs):
    tp = 0
    fp = 0
    for i, j in pairs:
        if gt_partner[i] == j and gt_partner[j] == i:
            tp += 1
        else:
            fp += 1

    rec = tp / N_true_pairs if N_true_pairs > 0 else 0.0
    prec = tp / len(pairs) if len(pairs) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return tp, fp, rec, prec, f1


# =========================================================
# 🚀 主流程
# =========================================================

def main():
    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 准备数据
    print(f"\n[1/4] Loading Test Data (Needles + Haystack)...")
    X1, m1, X2, m2 = data.load_mixed_lensed(cfg.L1_PATHS, cfg.L2_PATHS, cfg.TEST_LIMIT_PER_FILE,
                                            cfg.TRAIN_LIMIT_PER_FILE)
    Xu, mu = data.load_unlensed(cfg.UNL_PATHS, cfg.UNL_TEST_LIMIT, cfg.UNL_TEST_OFFSET)

    final_X = []
    final_meta = []
    # 注入透镜
    for i in range(len(X1)):
        final_X.extend([X1[i], X2[i]])
        final_meta.extend([m1[i], m2[i]])
    # 注入噪声
    final_X.extend(Xu)
    final_meta.extend(mu)

    target_len = 98304
    N_total = len(final_X)

    # ✅ 使用本地定义的修复版真值函数
    gt_partner = build_ground_truth_strict(final_meta)
    N_true_pairs = sum(1 for x in gt_partner if x >= 0) // 2

    print(f"  -> Total Waveforms: {N_total}")
    print(f"  -> Ground Truth Pairs: {N_true_pairs} (Should be {len(X1)})")

    # 2. 初始化模型
    print(f"\n[2/4] Initializing Model...")
    net = model.Mamba2ResFlowEncoder(d_model=cfg.D_MODEL, emb_dim=cfg.EMB_DIM, n_layers=cfg.N_LAYERS).to(device)

    # 3. 扫描 Checkpoints
    ckpt_list = get_sorted_checkpoints(cfg.OUT_DIR)
    print(f"\n[3/4] Found {len(ckpt_list)} checkpoints. Starting Evaluation...")

    # 结果容器
    results = []

    # 4. 循环评估
    for _, name, path in ckpt_list:
        print(f">> Eval: {name}...", end="\r")

        if not load_checkpoint_compatible(net, path, device):
            continue

        # --- A. Embedding & Coarse ---
        Z = embed_all_safe(net, final_X, device, target_len)
        S0 = Z @ Z.T
        np.fill_diagonal(S0, -1)

        # Coarse Stats
        thr0 = utils.auto_threshold(S0.max(1))
        edges0, _ = utils.build_edges_from_scores(S0, thr0)
        pairs0, _ = utils.max_weight_matching(edges0, N_total)
        tp0, fp0, rec0, prec0, f1_0 = calc_metrics(pairs0, gt_partner, N_true_pairs)

        # --- B. Refined (GCC-PHAT) ---
        tp1, fp1, rec1, prec1, f1_1 = 0, 0, 0.0, 0.0, 0.0
        thr1 = 0.0

        if cfg.USE_GCC:
            # 只对 Top-K 候选做 GCC
            S_ref, L = utils.refine_scores(final_X, S0, topk=cfg.TOPK)

            # 归一化
            s_max = S_ref.max()
            if s_max > 1e-9: S_ref /= s_max

            thr1 = utils.auto_threshold(S_ref.max(1))
            thr1 = max(thr1, 0.4)  # 兜底

            edges1, _ = utils.build_edges_from_scores(S_ref, thr1)
            pairs1, _ = utils.max_weight_matching(edges1, N_total)
            tp1, fp1, rec1, prec1, f1_1 = calc_metrics(pairs1, gt_partner, N_true_pairs)

        # 记录结果
        results.append({
            "Name": name,
            "C_TP": tp0, "C_FP": fp0, "C_Rec": rec0,
            "R_TP": tp1, "R_FP": fp1, "R_Rec": rec1, "R_Prec": prec1,
            "Thr": thr1
        })

    # 5. 打印最终大表
    print("\n" + "=" * 105)
    print(f"{'EVALUATION REPORT (True Pairs: ' + str(N_true_pairs) + ')':^105}")
    print("=" * 105)
    print(f"{'Checkpoint':<12} | {'[Coarse]':<18} | {'[GCC Refined]':<35} | {'Thr':<6}")
    print(f"{'':<12} | {'TP / FP':<8} {'Recall':<8} | {'TP / FP':<8} {'Recall':<8} {'Prec':<8} {'F1':<6} | {'(Ref)'}")
    print("-" * 105)

    for r in results:
        coarse_str = f"{r['C_TP']:<3}/{r['C_FP']:<3} {r['C_Rec']:.1%}"
        ref_str = f"{r['R_TP']:<3}/{r['R_FP']:<3} {r['R_Rec']:.1%}   {r['R_Prec']:.1%}   {r['R_Prec']:.3f}"  # F1用Prec位置占位显示太挤了，这里微调

        # 优化显示格式
        print(f"{r['Name']:<12} | {r['C_TP']:>3}/{r['C_FP']:<3} {r['C_Rec']:>6.1%} | "
              f"{r['R_TP']:>3}/{r['R_FP']:<3} {r['R_Rec']:>6.1%} {r['R_Prec']:>6.1%} {r['Name']:<0} | {r['Thr']:.3f}")

    print("=" * 105)
    print("Note: 'Coarse' = Cosine Similarity only. 'GCC Refined' = Coarse TopK + GCC-PHAT.")
    print(f"Total Time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()