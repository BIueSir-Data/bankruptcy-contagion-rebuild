# -*- coding: utf-8 -*-
"""
run_v2_1d_cash_buffer.py —— 第三节稳健性①：V2.1d 现金缓冲成对实验 (C_i(0) = 货币资金, U_i = 0)
====================================================================================================
严格遵循导师补充指导第三节要求：
  1. C_i(0) = 货币资金 (money_cap)，破产阈值 U_i = 0；
  2. B(0) 仍按 γ 规则（γ=0.25）和所有者权益 <= 0 确定，不随缓冲口径改变；
  3. 在 V2.1d 上按 D1 方式成对运行（传播开启 vs 传播关闭，同一 B(0)、同一种子），
     输出与 D1 相同的各项指标 + 三种损失率（Direct_Loss_Ratio、Total_Loss_Ratio、Prop_Added_Loss_Ratio），
     并自动与原 V2.1d（所有者权益缓冲）基准并列对照。

用法（PowerShell）：
  # 冒烟测试（2 个行业）
  python 01_核心代码/run_v2_1d_cash_buffer.py --inds 建筑材料,煤炭 --workers 2 --out-dir 06_原始运行日志_runs/smoke_cash_buffer

  # 全量 29 个实体主样本行业
  python 01_核心代码/run_v2_1d_cash_buffer.py --workers 8
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import compute_sri_tables, discover_industries, get_git_commit, load_config, quarter_seed
from engine_v2 import prepare_quarter_v2, simulate_network_v2


def _cash_paired_worker(task) -> Optional[dict]:
    raw_root, ind, q, gamma_q, params, strip_mode = task
    prep, reason = prepare_quarter_v2(raw_root, ind, q, gamma_q, params, strip_mode)
    if prep is None:
        return None

    df = prep["df"]
    p0 = float(params.get("p0", 0.5))
    phi = float(params.get("phi", 0.5))
    seed_salt = int(params.get("seed_salt", 0))
    sd = quarter_seed(ind, q, gamma_q, p0, phi, salt=seed_salt)

    k_arr = df["k_agent"].values.astype(float)
    tau_arr = df["tau_agent"].values.astype(float)
    vis_arr = df["vis"].values.astype(float)
    init_buf = df["init_buffer"].values.astype(float)
    threshold = df["threshold_buf"].values.astype(float)
    is_init = (df["is_bankrupt"].values == 1)

    res_off = simulate_network_v2(
        A=prep["A"], k_arr=k_arr, tau_arr=tau_arr, vis_arr=vis_arr,
        init_buf=init_buf, threshold=threshold, is_initial=is_init,
        params=params, seed=sd, propagation_enabled=False,
    )
    res_on = simulate_network_v2(
        A=prep["A"], k_arr=k_arr, tau_arr=tau_arr, vis_arr=vis_arr,
        init_buf=init_buf, threshold=threshold, is_initial=is_init,
        params=params, seed=sd, propagation_enabled=True,
    )

    direct_l = float(res_off["Loss_Ratio"])
    total_l = float(res_on["Loss_Ratio"])
    prop_l = (total_l - direct_l) if (pd.notna(total_l) and pd.notna(direct_l)) else np.nan
    brt_on = float(res_on["BRT"])
    irci_on = (brt_on * total_l) if pd.notna(total_l) else np.nan
    irci_off = (float(res_off["BRT"]) * direct_l) if pd.notna(direct_l) else np.nan

    return {
        "Quarter": q,
        "Industry": ind,
        "N_firms": prep["n"],
        "N_missing_cash": prep["n_missing_cash"],
        "N_initial": int(res_on["N_initial"]),
        "N_final_off": int(res_off["N_final"]),
        "N_final_on": int(res_on["N_final"]),
        "N_secondary": int(res_on["N_secondary"]),
        "BR0": float(res_on["BR0"]),
        "BRT_off": float(res_off["BRT"]),
        "BRT_on": brt_on,
        "BRT": brt_on,
        "dBR": float(res_on["dBR"]),
        "lambda": float(res_on["lambda"]),
        "Direct_Loss_Ratio": direct_l,
        "Total_Loss_Ratio": total_l,
        "Prop_Added_Loss_Ratio": prop_l,
        "Loss_Ratio": total_l,
        "IRCI_off": irci_off,
        "IRCI_on": irci_on,
        "IRCI": irci_on,
        "Max_Prop_Gen": int(res_on["Max_Prop_Gen"]),
        "T_last_activation": int(res_on["T_last_activation"]),
        "T_loss_stop": int(res_on["T_loss_stop"]),
        "T_run": int(res_on["T_run"]),
        "WCC": prep["wcc"],
        "Leverage": prep["lev"],
        "seed": sd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="第三节稳健性①：V2.1d 现金缓冲成对实验")
    parser.add_argument("--config", default="02_实验配置/v2_1d_cash_buffer.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--inds", default=None, help="可选：逗号分隔行业名用于冒烟测试")
    parser.add_argument("--out-dir", default="00_最新产出与图表总汇/00_最新_V2.1d_现金缓冲稳健性对照")
    args = parser.parse_args()

    t0 = time.time()
    proj = Path(__file__).resolve().parent.parent
    cfg_path = proj / args.config
    cfg = load_config(str(cfg_path))
    raw_root = str(proj / cfg["raw_data_root"])
    quarters = list(cfg["quarters"])
    excluded = set(cfg.get("excluded_industries", ["银行", "非银金融"]))
    strip_mode = cfg.get("strip_last_row_mode", "auto_by_name")
    params = dict(cfg["model_params"])
    gamma_q = float(params["gamma_q"])
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 8))

    all_inds = [x for x in discover_industries(raw_root) if x not in excluded]
    if args.inds:
        req = [x.strip().rstrip("I") for x in args.inds.split(",") if x.strip()]
        inds = [x for x in req if x in all_inds]
    else:
        inds = all_inds

    out_dir = proj / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / cfg_path.name).write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    tasks = [(raw_root, ind, q, gamma_q, params, strip_mode) for ind in inds for q in quarters]
    commit = get_git_commit(str(proj))
    print("=" * 72)
    print(f"V2.1d 现金缓冲成对实验 | commit={commit} | 行业={len(inds)} | 任务={len(tasks)} | workers={workers}")
    print("=" * 72)

    if workers > 1 and len(tasks) > 4:
        with Pool(workers) as pool:
            res = pool.map(_cash_paired_worker, tasks)
    else:
        res = [_cash_paired_worker(t) for t in tasks]

    rows = [r for r in res if r is not None]
    panel = pd.DataFrame(rows).sort_values(["Quarter", "Industry"]).reset_index(drop=True)
    panel.to_csv(out_dir / "panel_paired.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    # 分行业汇总
    ind_sum = panel.groupby("Industry").agg(
        Windows=("Quarter", "count"),
        Mean_Firms=("N_firms", "mean"),
        Missing_Cash_Obs=("N_missing_cash", "sum"),
        BR0_mean=("BR0", "mean"),
        BRT_on_mean=("BRT_on", "mean"),
        dBR_mean=("dBR", "mean"),
        lambda_mean=("lambda", "mean"),
        Direct_Loss_Ratio=("Direct_Loss_Ratio", "mean"),
        Total_Loss_Ratio=("Total_Loss_Ratio", "mean"),
        Prop_Added_Loss_Ratio=("Prop_Added_Loss_Ratio", "mean"),
        Max_Prop_Gen_max=("Max_Prop_Gen", "max"),
        Max_Prop_Gen_mean=("Max_Prop_Gen", "mean"),
        T_last_act_mean=("T_last_activation", "mean"),
        Windows_with_dBR_gt0=("dBR", lambda s: int((s > 0).sum())),
    ).reset_index().sort_values("dBR_mean", ascending=False)
    ind_sum.to_csv(out_dir / "industry_summary.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    # SRI 时序
    sri_df = compute_sri_tables(panel).reset_index()
    sri_df.to_csv(out_dir / "sri_index.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    # 与 V2.1d 权益缓冲基准对照
    eq_base_path = proj / "00_最新产出与图表总汇/06_20261123_V2.1d_全下游按权下传/panel_main.csv"
    comp_rows = [
        {
            "Setting": "V2.1d_Cash_Buffer (C0=货币资金)",
            "Valid_Windows": int(len(panel)),
            "Industries": int(panel["Industry"].nunique()),
            "BR0_mean": float(panel["BR0"].mean()),
            "BRT_mean": float(panel["BRT_on"].mean()),
            "dBR_mean": float(panel["dBR"].mean()),
            "lambda_mean": float(panel["lambda"].mean()),
            "Windows_dBR_gt0": int((panel["dBR"] > 0).sum()),
            "Total_Secondary_Firms": int(panel["N_secondary"].sum()),
            "Direct_Loss_Ratio": float(panel["Direct_Loss_Ratio"].mean()),
            "Total_Loss_Ratio": float(panel["Total_Loss_Ratio"].mean()),
            "Prop_Added_Loss_Ratio": float(panel["Prop_Added_Loss_Ratio"].mean()),
            "Max_Prop_Gen_max": int(panel["Max_Prop_Gen"].max()),
            "T_last_act_mean": float(panel["T_last_activation"].mean()),
        }
    ]
    if eq_base_path.exists():
        eq_df = pd.read_csv(eq_base_path)
        eq_sub = eq_df[eq_df["Industry"].isin(panel["Industry"].unique())].copy()
        if not eq_sub.empty:
            eq_dir = float(eq_sub["Direct_Loss_Ratio"].mean()) if "Direct_Loss_Ratio" in eq_sub.columns else np.nan
            eq_tot = float(eq_sub["Loss_Ratio"].mean())
            comp_rows.append({
                "Setting": "V2.1d_Equity_Baseline (同行业子集对照)",
                "Valid_Windows": int(len(eq_sub)),
                "Industries": int(eq_sub["Industry"].nunique()),
                "BR0_mean": float(eq_sub["BR0"].mean()),
                "BRT_mean": float(eq_sub["BRT"].mean()),
                "dBR_mean": float(eq_sub["dBR"].mean()),
                "lambda_mean": float((eq_sub["dBR"] / (1.0 - eq_sub["BR0"]).replace(0, np.nan)).mean()),
                "Windows_dBR_gt0": int((eq_sub["dBR"] > 0).sum()),
                "Total_Secondary_Firms": int(eq_sub["N_secondary"].sum()) if "N_secondary" in eq_sub.columns else -1,
                "Direct_Loss_Ratio": eq_dir,
                "Total_Loss_Ratio": eq_tot,
                "Prop_Added_Loss_Ratio": (eq_tot - eq_dir) if pd.notna(eq_dir) else np.nan,
                "Max_Prop_Gen_max": int(eq_sub["Max_Prop_Gen"].max()),
                "T_last_act_mean": float(eq_sub["T_last_activation"].mean()),
            })
    overall_df = pd.DataFrame(comp_rows)
    overall_df.to_csv(out_dir / "overall_summary.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    print("\n=== [核心对比] 现金缓冲 (C0=货币资金) vs 权益缓冲基准 (V2.1d, γ=0.25) ===")
    print(overall_df.round(6).to_string(index=False))
    print(f"\n[OK] 全部产出已保存至: {out_dir} (耗时 {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
