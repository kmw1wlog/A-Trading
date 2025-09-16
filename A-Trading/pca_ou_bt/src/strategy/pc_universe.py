import numpy as np

def pc_universe_indices(eigvecs: np.ndarray, pc_j: int, top_abs_loading_pct: float=0.30):
    """
    eigvecs: (N,m)
    pc_j: 0..m-1
    반환: 선택된 종목의 인덱스 배열
    """
    v = eigvecs[:, pc_j]
    abs_v = np.abs(v)
    thr = np.quantile(abs_v[~np.isnan(abs_v)], 1.0 - top_abs_loading_pct)
    idx = np.where(abs_v >= thr)[0]
    return idx
