import numpy as np

def regress_residuals(R: np.ndarray, F: np.ndarray):
    """
    R: (M,N), F: (M,m)
    각 종목 i에 대해: R_i = alpha + F * beta + eps
    반환: residuals E (M,N), betas (m,N), alphas (N,)
    """
    M, N = R.shape
    m = F.shape[1]
    X = np.hstack([np.ones((M,1)), F])     # (M, 1+m)
    # OLS (X'X)^{-1} X' R  -> (1+m, N)
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    coef = XtX_inv @ X.T @ R               # (1+m, N)
    alphas = coef[0, :]
    betas  = coef[1:, :]
    R_hat = X @ coef                        # (M,N)
    E = R - R_hat
    return E, betas, alphas
