import numpy as np

def build_QF(eigvecs: np.ndarray, sd: np.ndarray, R: np.ndarray):
    """
    eigvecs: (N, m), sd: (N,), R: (M, N)  # 창 구간
    Q_{i,j} = v_{i,j} / sd_i
    F_{t,j} = sum_i (v_{i,j} / sd_i) * R_{t,i}
    """
    sd_safe = np.where(sd==0, 1e9, sd)
    Q = eigvecs / sd_safe[:, None]     # (N, m)
    F = R @ Q                          # (M, m)
    return Q, F
