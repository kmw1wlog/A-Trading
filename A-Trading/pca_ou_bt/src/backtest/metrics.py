import numpy as np
import pandas as pd

def metrics_from_pnl(pnl_series: pd.Series, freq: str="D"):
    if pnl_series.empty:
        return {"CAGR":0,"Vol":0,"Sharpe":0,"MDD":0}
    ret = pnl_series.fillna(0.0)
    ann = 252 if freq=="D" else 52 if freq=="W" else 12
    mu = ret.mean() * ann
    vol = ret.std(ddof=1) * np.sqrt(ann)
    sharpe = 0.0 if vol==0 else mu/vol
    cum = (1.0 + ret).cumprod()
    peak = cum.cummax()
    dd = cum/peak - 1.0
    mdd = dd.min()
    return {"CAGR":float(mu), "Vol":float(vol), "Sharpe":float(sharpe), "MDD":float(mdd)}
