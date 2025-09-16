import numpy as np

def ou_params_from_residuals_window(E_win: np.ndarray, b_max: float=0.9672):
    """
    E_win: (L, N)  # L=252
    각 종목 i에 대해 X_n = sum_{k=1..n} eps_k,  AR(1): X_{n+1} = a + b X_n + zeta
    반환: a(N,), b(N,), varz(N,), valid_mask(N,)
    """
    L, N = E_win.shape
    X = np.cumsum(E_win, axis=0)           # (L,N)
    Xn = X[:-1, :]
    Xn1= X[1:,  :]
    # 회귀: Xn1 = a + b*Xn
    # b = Cov(Xn, Xn1) / Var(Xn); a = mean(Xn1) - b*mean(Xn)
    Xn_mean  = Xn.mean(axis=0)
    Xn1_mean = Xn1.mean(axis=0)
    var_Xn   = ((Xn - Xn_mean) ** 2).sum(axis=0) / (Xn.shape[0]-1)
    cov      = ((Xn - Xn_mean) * (Xn1 - Xn1_mean)).sum(axis=0) / (Xn.shape[0]-1)
    # 수치 안정
    eps = 1e-12
    b = np.where(var_Xn>eps, cov / (var_Xn+eps), 0.0)
    a = Xn1_mean - b * Xn_mean

    # 잔차 분산
    resid = Xn1 - (a[None,:] + b[None,:]*Xn)
    varz  = (resid**2).sum(axis=0) / max(1, resid.shape[0]-1)

    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(varz) & (b>=0.0) & (b<b_max) & (varz>eps)
    # 비정상치 클리핑
    b = np.clip(b, 0.0, b_max)
    varz = np.where(varz<=eps, np.nan, varz)
    return a, b, varz, valid

def sscore_from_params(a: np.ndarray, b: np.ndarray, varz: np.ndarray,
                       center_cross_section: bool=True):
    """
    s = - m / sigma_eq
    m = a/(1-b), sigma_eq = sqrt(varz/(1-b^2))
    centered mean: m <- m - mean(m_valid)
    """
    eps = 1e-12
    one_minus_b = np.maximum(1.0 - b, eps)
    m = a / one_minus_b
    sigma_eq = np.sqrt(varz / np.maximum(1.0 - b*b, eps))
    if center_cross_section:
        mean_m = np.nanmean(m)
        m = m - mean_m
    s = - m / np.where(sigma_eq<=0, np.nan, sigma_eq)
    return s
