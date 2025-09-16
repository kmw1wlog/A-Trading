import importlib.util
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

class PCABuilderAdapter:
    """
    corr_pca_builder.py 를 동적으로 로드해서 빌더의 함수들을 래핑.
    - 기대 기능: 상관행렬 기반 PCA, eigvec/eigval, 표준편차 sd, 수익률 R, 티커, 날짜
    """
    def __init__(self, builder_path: str):
        self.builder_path = builder_path.replace("\\", "/")
        self._mod = self._load_module(self.builder_path)

    def _load_module(self, path: str):
        spec = importlib.util.spec_from_file_location("corr_pca_builder", path)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Cannot load PCA builder at: {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["corr_pca_builder"] = mod
        spec.loader.exec_module(mod)
        return mod

    def build_window(self,
                     returns_df: pd.DataFrame,
                     var_target: Optional[float]=0.60,
                     n_components: Optional[int]=None) -> Dict[str, Any]:
        """
        입력: 창(window)의 수익률 DataFrame (index: 날짜, columns: 티커)
        출력: dict {eigvals, eigvecs, sd, R, tickers, dates}
        빌더가 제공하는 함수 시그니처에 맞게 호출하도록 수정.
        """
        # 표준화/상관행렬/PCA 등은 빌더 내부를 사용한다는 가정.
        # 여기서는 일반 형태로 넘기고, 결과를 dict로 통일.
        if not hasattr(self._mod, "build_corr_and_pca_cpu"):
            raise AttributeError("Builder missing 'build_corr_and_pca_cpu'")

        # 빌더가 numpy 배열을 선호할 수 있으니 정렬
        tickers = returns_df.columns.to_list()
        dates = returns_df.index.to_list()
        R = returns_df.to_numpy(copy=False)  # shape: (M, N)

        result = self._mod.build_corr_and_pca_cpu(
            R=R,
            var_target=var_target,
            n_components=n_components
        )
        # 기대 반환: eigvals, eigvecs, sd
        eigvals = result["eigvals"]
        eigvecs = result["eigvecs"]
        sd = result["sd"]

        out = {
            "eigvals": np.asarray(eigvals),
            "eigvecs": np.asarray(eigvecs),  # (N, m)
            "sd": np.asarray(sd),            # (N,)
            "R": R,                          # (M, N)
            "tickers": tickers,
            "dates": dates
        }
        return out
