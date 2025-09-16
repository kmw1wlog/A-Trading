from dataclasses import dataclass
import numpy as np

@dataclass
class BTConfig:
    fee_bps: float = 5.0
    slip_bps: float = 5.0
    tax_bps: float = 0.0

def compute_hedged_returns(R_next: np.ndarray,    # (N,)
                           F_next: np.ndarray,    # (m,)
                           betas_i: np.ndarray):  # (m,)
    """
    r_hedged_i = R_{i,t+1} - beta_i dot F_{t+1}
    """
    return R_next - betas_i @ F_next

def step_pnl(R_next_vec: np.ndarray, F_next_vec: np.ndarray,
             betas: np.ndarray, pos_prev: np.ndarray, pos_new: np.ndarray,
             cfg: BTConfig):
    """
    R_next_vec: (N,), F_next_vec: (m,), betas: (m,N)
    pos_prev,pos_new: -1/0/+1
    비용: turnover * (fee+slip+tax) bps
    """
    N = R_next_vec.shape[0]
    turnover = np.sum(np.abs(pos_new - pos_prev)) / 2.0   # 단위: 라인 수 기준
    cost = turnover * (cfg.fee_bps + cfg.slip_bps + cfg.tax_bps) / 10000.0

    # 등가중 (유니버스 내 비중 합=1 가정)
    active = np.where(pos_new!=0)[0]
    pnl = 0.0
    if active.size>0:
        w = np.ones(active.size) / active.size
        # 각 포지션의 헤지된 수익률
        r_i = []
        for k, i in enumerate(active):
            r_hedged = compute_hedged_returns(R_next_vec[i], F_next_vec, betas[:,i])
            r_i.append(r_hedged * (1 if pos_new[i]>0 else -1))
        pnl_gross = float(np.dot(w, np.array(r_i)))
        pnl = pnl_gross - cost
    return pnl, cost, turnover
