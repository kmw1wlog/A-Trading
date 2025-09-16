import numpy as np

def trade_signal_from_s(s_now: np.ndarray,    # (N,)
                        pos_now: np.ndarray,   # (N,) -1/0/+1
                        entry: float=1.25,
                        exit_short: float=0.75,
                        exit_long: float=0.50):
    """
    반환: target_pos (N,) -1/0/+1
    진입: s<=-entry -> +1(롱), s>=+entry -> -1(숏)
    청산: 롱은 s>=-exit_long -> 0,  숏은 s<=+exit_short -> 0
    """
    target = pos_now.copy()
    # 진입
    target = np.where(s_now <= -entry, 1, target)
    target = np.where(s_now >=  entry, -1, target)
    # 청산
    target = np.where((pos_now==1) & (s_now >= -exit_long), 0, target)
    target = np.where((pos_now==-1) & (s_now <=  exit_short), 0, target)
    return target
