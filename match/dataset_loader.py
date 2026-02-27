import os
import data  # 确保 data.py 在同一目录下

# ==============================================================================
# 1. PM 透镜模型数据集 (Path: ./pm/)
# ==============================================================================
PM_DIR = "./pm"


def load_pm_l1(limit=None):
    """读取 PM 透镜模型的像 1"""
    path = os.path.join(PM_DIR, "lensed_data_1.npz")
    return data.load_npz_series(path, tag="L1", max_count=limit, file_suffix="PM")


def load_pm_l2(limit=None):
    """读取 PM 透镜模型的像 2"""
    path = os.path.join(PM_DIR, "lensed_data_2.npz")
    return data.load_npz_series(path, tag="L2", max_count=limit, file_suffix="PM")


def load_pm_unlensed_sim(limit=None):
    """读取与 PM 非常相似的非透镜信号"""
    path = os.path.join(PM_DIR, "unlensed_events_data_0.npz")
    # tag 设为 "U"，file_suffix 设为 "PM_Sim" 以示区分
    return data.load_npz_series(path, tag="U", max_count=limit, file_suffix="PM_Sim")


def load_pm_dataset(limit=None):
    """
    【组合函数】同时读取 PM 数据集下的三个文件
    :param limit: 每个文件读取的数量 (例如 2500)
    :return: ((X1, m1), (X2, m2), (Xu, mu))
    """
    print(f"[Loader] Loading PM dataset (Limit={limit})...")
    X1, m1 = load_pm_l1(limit)
    X2, m2 = load_pm_l2(limit)
    Xu, mu = load_pm_unlensed_sim(limit)

    # 简单的数量检查
    min_len = min(len(X1), len(X2), len(Xu))
    if min_len < (limit or 0):
        print(f"  [Warn] PM dataset requested {limit}, but actual min len is {min_len}")

    return (X1, m1), (X2, m2), (Xu, mu)


# ==============================================================================
# 2. SIS 透镜模型数据集 (Path: ./sis/)
# ==============================================================================
SIS_DIR = "./sis"


def load_sis_l1(limit=None):
    """读取 SIS 透镜模型的像 1"""
    path = os.path.join(SIS_DIR, "lensed_data_1.npz")
    return data.load_npz_series(path, tag="L1", max_count=limit, file_suffix="SIS")


def load_sis_l2(limit=None):
    """读取 SIS 透镜模型的像 2"""
    path = os.path.join(SIS_DIR, "lensed_data_2.npz")
    return data.load_npz_series(path, tag="L2", max_count=limit, file_suffix="SIS")


def load_sis_unlensed_sim(limit=None):
    """读取与 SIS 非常相似的非透镜信号"""
    path = os.path.join(SIS_DIR, "unlensed_events_data_0.npz")
    return data.load_npz_series(path, tag="U", max_count=limit, file_suffix="SIS_Sim")


def load_sis_dataset(limit=None):
    """
    【组合函数】同时读取 SIS 数据集下的三个文件
    :return: ((X1, m1), (X2, m2), (Xu, mu))
    """
    print(f"[Loader] Loading SIS dataset (Limit={limit})...")
    X1, m1 = load_sis_l1(limit)
    X2, m2 = load_sis_l2(limit)
    Xu, mu = load_sis_unlensed_sim(limit)
    return (X1, m1), (X2, m2), (Xu, mu)


# ==============================================================================
# 3. 通用非透镜数据集 (Path: ./unlensed/)
# ==============================================================================
UNL_DIR = "./unlensed"


def load_general_unlensed_1(limit=None):
    """读取通用非透镜信号 1 (.npy)"""
    path = os.path.join(UNL_DIR, "unlensed_data_strain1.npy")
    # 注意：这里调用的是 load_npy_series
    return data.load_npy_series(path, tag="U", max_count=limit, file_suffix="Gen_U1")


def load_general_unlensed_2(limit=None):
    """读取通用非透镜信号 2 (.npy)"""
    path = os.path.join(UNL_DIR, "unlensed_data_strain2.npy")
    return data.load_npy_series(path, tag="U", max_count=limit, file_suffix="Gen_U2")


def load_general_unlensed_all(limit=None):
    """
    【组合函数】读取 ./unlensed 下的所有通用背景数据
    注意：limit 是指“每个文件”读取多少
    """
    print(f"[Loader] Loading General Unlensed dataset (Limit per file={limit})...")
    X_all, m_all = [], []

    # 文件 1
    x1, m1 = load_general_unlensed_1(limit)
    X_all.extend(x1);
    m_all.extend(m1)

    # 文件 2
    x2, m2 = load_general_unlensed_2(limit)
    X_all.extend(x2);
    m_all.extend(m2)

    return X_all, m_all