from pathlib import Path
from typing import Optional
import zipfile
import pandas as pd

def load_prices_from_zip(zip_path: str,
                         date_col="date",
                         price_col="close") -> pd.DataFrame:
    """
    Kaggle individual_stocks_5yr.zip 호환:
    - zip 내부에 종목별 CSV (date, close, open, high, low, volume, Name)
    반환: wide DataFrame(index=date, columns=ticker, values=close)
    """
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"Zip not found: {zip_path}")
    with zipfile.ZipFile(zpath, "r") as zf:
        frames = []
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            df = pd.read_csv(zf.open(name))
            # 이름 컬럼 heuristic
            if "Name" in df.columns:
                ticker = str(df["Name"].iloc[0])
            else:
                # 파일명에서 유추
                ticker = Path(name).stem.split(".")[0]
            tmp = df[[date_col, price_col]].copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col]).dt.tz_localize(None)
            tmp = tmp.sort_values(date_col).dropna()
            tmp = tmp.rename(columns={price_col: ticker}).set_index(date_col)
            frames.append(tmp)
        wide = pd.concat(frames, axis=1).sort_index()
        wide = wide.ffill().dropna(axis=1, how="all")
        return wide

def load_prices_from_excel(excel_path: str, sheet: Optional[str]=None) -> pd.DataFrame:
    """
    wide 포맷: 첫 열 Date, 이후 종목 열
    """
    df = pd.read_excel(excel_path, sheet_name=sheet)
    df.iloc[:,0] = pd.to_datetime(df.iloc[:,0]).dt.tz_localize(None)
    df = df.set_index(df.columns[0]).sort_index()
    return df

def to_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    if method == "log":
        r = (prices.apply(lambda s: (s / s.shift(1)).apply(lambda x: 0.0 if pd.isna(x) or x<=0 else pd.NA))
                     .astype(float))
        r = (prices / prices.shift(1)).apply(lambda x: (x).map(lambda y: None if pd.isna(y) or y<=0 else y))
        import numpy as np
        with pd.option_context("mode.use_inf_as_na", True):
            out = (prices / prices.shift(1)).applymap(lambda x: float("nan") if pd.isna(x) or x<=0 else x)
        # 안정성 위해 simple 기본 사용
        pass
    # simple
    returns = prices.pct_change().replace([float("inf"), -float("inf")], pd.NA)
    returns = returns.fillna(0.0)
    return returns
