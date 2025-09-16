import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from src.io.load_prices import load_prices_from_zip, load_prices_from_excel, to_returns
from src.core.builder_adapter import PCABuilderAdapter
from src.factors.eigenportfolios import build_QF
from src.core.residuals import regress_residuals
from src.ou.sscore_ou import ou_params_from_residuals_window, sscore_from_params
from src.strategy.pc_universe import pc_universe_indices
from src.strategy.signals import trade_signal_from_s
from src.backtest.engine import step_pnl, BTConfig
from src.backtest.metrics import metrics_from_pnl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/example.yaml")
    ap.add_argument("--builder", required=True, help="corr_pca_builder.py 경로")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    # ---------- 데이터 로드 ----------
    if cfg["data"]["excel_wide"]:
        prices = load_prices_from_excel(cfg["data"]["excel_wide"])
    else:
        prices = load_prices_from_zip(cfg["data"]["zip_of_csvs"],
                                      date_col=cfg["data"]["date_col"],
                                      price_col=cfg["data"]["price_col"])
    prices = prices.sort_index()
    rets = to_returns(prices)  # simple return, (T,N)
    dates = rets.index
    tickers = rets.columns.to_list()
    T, N = rets.shape

    lookback = int(cfg["pca"]["lookback"])
    var_target = cfg["pca"]["var_target"]
    n_components = cfg["pca"]["n_components"]
    min_tickers = int(cfg["pca"]["min_tickers"])
    top_pct = float(cfg["pc_universe"]["top_abs_loading_pct"])

    entry = float(cfg["signals"]["entry"])
    exit_short = float(cfg["signals"]["exit_short"])
    exit_long = float(cfg["signals"]["exit_long"])

    bt_cfg = BTConfig(fee_bps=float(cfg["execution"]["fee_bps"]),
                      slip_bps=float(cfg["execution"]["slip_bps"]),
                      tax_bps=float(cfg["execution"]["tax_bps"]))

    builder = PCABuilderAdapter(args.builder)

    # 출력 매트릭스
    sscore_mat = np.full((T, N), np.nan, dtype=float)
    resid_mat  = np.full((T, N), np.nan, dtype=float)

    # 백테스트 기록 (PC별 dict)
    pc_results = {}

    # 롤링: t는 창 끝(포지션 결정일)
    for t in range(lookback-1, T-1):  # 다음날 t+1 수익 적용
        win = slice(t - (lookback-1), t)  # 길이 252
        R_win = rets.iloc[win, :].to_numpy()
        # 유효 티커 필터
        valid_cols = np.where(np.isfinite(R_win).all(axis=0))[0]
        if valid_cols.size < min_tickers:
            continue
        Rw = R_win[:, valid_cols]
        sub_tickers = [tickers[i] for i in valid_cols]

        # PCA 빌드
        fit = builder.build_window(
            returns_df=pd.DataFrame(Rw, columns=sub_tickers, index=rets.index[win]),
            var_target=var_target, n_components=n_components
        )
        eigvecs = fit["eigvecs"]          # (N_sub, m)
        sd      = fit["sd"]
        R_arr   = fit["R"]                # == Rw
        Q, F = build_QF(eigvecs, sd, R_arr)

        # 잔차
        E_win, betas, alphas = regress_residuals(R_arr, F)
        # 저장: 창 마지막 시점 잔차는 t 시점에 대응
        resid_mat[t, valid_cols] = E_win[-1, :]

        # OU 파라미터 -> s-score (크로스섹션 센터링)
        a, b, varz, valid = ou_params_from_residuals_window(E_win, b_max=float(cfg["ou"]["b_max"]))
        s_vec = sscore_from_params(a, b, varz, center_cross_section=cfg["ou"]["center_cross_section"])
        # 유효치만
        s_vec = np.where(valid, s_vec, np.nan)
        sscore_mat[t, valid_cols] = s_vec

        # ===== PC별 백테스트 =====
        m = eigvecs.shape[1]
        F_next = rets.iloc[t+1, valid_cols].to_numpy()[None,:] @ (eigvecs / np.where(sd==0, 1e9, sd))  # (1,m)
        F_next = F_next.ravel()  # (m,)

        for j in range(m):
            key = f"PC{j+1}"
            if key not in pc_results:
                pc_results[key] = {
                    "pos": np.zeros(N),             # 전체 N 기준으로 저장(외부는 0)
                    "pnl": [],
                    "dates": []
                }
            # 유니버스: 현 창의 eigvecs 기준 상위 로딩
            idx_sub = pc_universe_indices(eigvecs, j, top_abs_loading_pct=top_pct)  # 서브 인덱스
            idx_global = [valid_cols[i] for i in idx_sub]

            # 현재 포지션 꺼내와서 유니버스 부분만 갱신
            pos_now_global = pc_results[key]["pos"]
            pos_now_sub = pos_now_global[idx_global].copy()

            s_now_sub = sscore_mat[t, idx_global]
            # 시그널
            target_sub = trade_signal_from_s(s_now_sub, pos_now_sub,
                                             entry=entry, exit_short=exit_short, exit_long=exit_long)

            # 새 포지션 반영
            pos_new_global = pos_now_global.copy()
            pos_new_global[:] = 0  # 유니버스 외 종목은 항상 0으로 관리
            pos_new_global[idx_global] = target_sub

            # 다음날 수익 반영 (헤지: factor 공제)
            R_next_vec = rets.iloc[t+1, :].to_numpy()
            # betas는 서브 공간(N_sub). 글로벌로 확장 필요
            betas_global = np.zeros((betas.shape[0], N))
            betas_global[:, valid_cols] = betas

            pnl, cost, turnover = step_pnl(
                R_next_vec=R_next_vec,
                F_next_vec=F_next,
                betas=betas_global,
                pos_prev=pc_results[key]["pos"],
                pos_new=pos_new_global,
                cfg=bt_cfg
            )
            pc_results[key]["pos"] = pos_new_global
            pc_results[key]["pnl"].append(pnl)
            pc_results[key]["dates"].append(dates[t+1])

    # ===== 결과 저장 =====
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sscore_mat, index=dates, columns=tickers).to_parquet(out_dir/"sscore_TxN.parquet")
    pd.DataFrame(resid_mat,  index=dates, columns=tickers).to_parquet(out_dir/"residuals_TxN.parquet")

    # PC별 성과 요약
    summary_rows = []
    for key, res in pc_results.items():
        if len(res["pnl"])==0: 
            continue
        pnl_s = pd.Series(res["pnl"], index=res["dates"])
        m = metrics_from_pnl(pnl_s, freq="D")
        summary_rows.append({"PC":key, **m})
        # 개별 PC 성과 저장
        pnl_s.to_csv(out_dir/f"pnl_{key}.csv", encoding="utf-8")
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir/"summary_metrics.csv", index=False, encoding="utf-8")

    print("DONE. sscore/residuals parquet + PC별 pnl/summary 저장 완료 -> ./outputs")

if __name__ == "__main__":
    main()
