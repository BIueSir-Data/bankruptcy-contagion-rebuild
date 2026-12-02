# -*- coding: utf-8 -*-
"""
run_sensitivity_v2.py —— V2.1d 高 γ (0.45) 与多参数敏感性分析脚本（缓存加速版）
================================================================================
特点：
  1) 一次全量扫描 31 行业，自动分别汇总输出两套结果：
       - Main29_不含金融/  （29 个实体主样本行业，严格排除银行与非银金融）
       - All31_含金融/     （31 个全行业，含银行与非银金融对照）
  2) 缓存优化：每个 (行业, 季度) 仅构建一次稀疏网络与介数中心性，跨 27 组参数复用，
     速度提升约 10 倍，全量 31 行业在 --workers 8 下约 2–3 分钟跑完。
  3) 所有汇总表严格按第一节第 1 条同时列示三种损失率：
     Direct_Loss_Ratio（传播关）、Total_Loss_Ratio（传播开）、Prop_Added_Loss_Ratio（开 − 关）。

用法（在 重建实验方案/ 目录下运行）：
    # 全量 31 行业运行全部 4 组敏感性扫描（推荐 8 进程）
    python src/run_sensitivity_v2.py --workers 8

    # 可选：只跑某一组扫描（gamma_sweep / p_phi_grid_g045 / vis_grid_g045 / delta_sweep_g045）
    python src/run_sensitivity_v2.py --workers 8 --scans gamma_sweep,p_phi_grid_g045
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import compute_sri_tables, discover_industries, get_git_commit, load_config, quarter_seed
from engine_v2 import prepare_quarter_v2, simulate_network_v2

DPI = 300
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["font.sans-serif"] = ["Times New Roman", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def _build_scenarios(cfg: dict, selected_scans: List[str] | None) -> List[dict]:
    """根据 YAML 生成全部待运行参数情景列表。"""
    base = dict(cfg["base_params"])
    scans = cfg["scans"]
    scenarios: List[dict] = []

    def _wanted(name: str) -> bool:
        return selected_scans is None or name in selected_scans

    if _wanted("gamma_sweep") and "gamma_sweep" in scans:
        for g in scans["gamma_sweep"]["gamma_list"]:
            p = dict(base)
            p["gamma_q"] = float(g)
            scenarios.append({
                "scan": "gamma_sweep",
                "label": f"gamma={g:.2f}",
                "gamma_q": float(g),
                "p0": p["p0"], "phi": p["phi"],
                "alpha_p": p["alpha_p"], "gamma_v": p["gamma_v"],
                "delta_shock": p["delta_shock"],
                "params": p,
            })

    if _wanted("p_phi_grid_g045") and "p_phi_grid_g045" in scans:
        sc = scans["p_phi_grid_g045"]
        g = float(sc["gamma_q"])
        for p0 in sc["p0_list"]:
            for phi in sc["phi_list"]:
                p = dict(base)
                p["gamma_q"] = g
                p["p0"] = float(p0)
                p["phi"] = float(phi)
                scenarios.append({
                    "scan": "p_phi_grid_g045",
                    "label": f"p0={p0:.1f}_phi={phi:.1f}",
                    "gamma_q": g,
                    "p0": float(p0), "phi": float(phi),
                    "alpha_p": p["alpha_p"], "gamma_v": p["gamma_v"],
                    "delta_shock": p["delta_shock"],
                    "params": p,
                })

    if _wanted("vis_grid_g045") and "vis_grid_g045" in scans:
        sc = scans["vis_grid_g045"]
        g = float(sc["gamma_q"])
        for a in sc["alpha_list"]:
            for gv in sc["gamma_v_list"]:
                p = dict(base)
                p["gamma_q"] = g
                p["alpha_p"] = float(a)
                p["gamma_v"] = float(gv)
                scenarios.append({
                    "scan": "vis_grid_g045",
                    "label": f"alpha={a:.1f}_gv={gv:.1f}",
                    "gamma_q": g,
                    "p0": p["p0"], "phi": p["phi"],
                    "alpha_p": float(a), "gamma_v": float(gv),
                    "delta_shock": p["delta_shock"],
                    "params": p,
                })

    if _wanted("delta_sweep_g045") and "delta_sweep_g045" in scans:
        sc = scans["delta_sweep_g045"]
        g = float(sc["gamma_q"])
        for dlt in sc["delta_list"]:
            p = dict(base)
            p["gamma_q"] = g
            p["delta_shock"] = float(dlt)
            scenarios.append({
                "scan": "delta_sweep_g045",
                "label": f"delta={dlt:.2f}",
                "gamma_q": g,
                "p0": p["p0"], "phi": p["phi"],
                "alpha_p": p["alpha_p"], "gamma_v": p["gamma_v"],
                "delta_shock": float(dlt),
                "params": p,
            })

    return scenarios


def _cell_worker(task):
    """
    单个 (行业, 季度) 工作单元：
    按不同的 (gamma_q, delta_shock) 仅调用一次 prepare_quarter_v2 缓存网络与介数中心性，
    然后遍历全部情景执行同步仿真，大幅降低重复构网开销。
    """
    raw_root, ind, q, scenarios, strip_mode = task

    # 缓存 key = (gamma_q, delta_shock)，因为稀疏网与介数只依赖基础数据，初态只依赖 gamma 与 delta
    prep_cache: Dict[Tuple[float, float], dict | None] = {}
    out_rows = []

    for sc in scenarios:
        g = float(sc["gamma_q"])
        dlt = float(sc["delta_shock"])
        key = (g, dlt)
        if key not in prep_cache:
            prep, _ = prepare_quarter_v2(raw_root, ind, q, g, sc["params"], strip_mode)
            prep_cache[key] = prep
        prep = prep_cache[key]
        if prep is None:
            continue

        df = prep["df"]
        p = sc["params"]
        sd = quarter_seed(ind, q, g, float(p["p0"]), float(p["phi"]), salt=int(p.get("seed_salt", 0)))

        res = simulate_network_v2(
            A=prep["A"],
            k_arr=df["k_agent"].values.astype(float),
            tau_arr=df["tau_agent"].values.astype(float),
            vis_arr=df["vis"].values.astype(float),
            init_buf=df["init_buffer"].values.astype(float),
            threshold=df["threshold_buf"].values.astype(float),
            is_initial=(df["is_bankrupt"].values == 1),
            params=p,
            seed=sd,
            propagation_enabled=True,
        )
        direct_l = float(res["Direct_Loss_Ratio"])
        total_l = float(res["Loss_Ratio"])
        prop_l = (total_l - direct_l) if (pd.notna(total_l) and pd.notna(direct_l)) else np.nan

        out_rows.append({
            "scan": sc["scan"],
            "label": sc["label"],
            "gamma": g,
            "p0": sc["p0"],
            "phi": sc["phi"],
            "alpha_p": sc["alpha_p"],
            "gamma_v": sc["gamma_v"],
            "delta_shock": dlt,
            "Quarter": q,
            "Industry": ind,
            "BR0": res["BR0"],
            "BRT": res["BRT"],
            "dBR": res["dBR"],
            "lambda": res["lambda"],
            "Direct_Loss_Ratio": direct_l,
            "Total_Loss_Ratio": total_l,
            "Prop_Added_Loss_Ratio": prop_l,
            "Loss_Ratio": total_l,
            "Max_Prop_Gen": res["Max_Prop_Gen"],
            "WCC": prep["wcc"],
            "Leverage": prep["lev"],
            "N_firms": prep["n"],
            "converged": int(res["converged"]),
        })
    return out_rows


def _summarize_scan(df_sub: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df_sub.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        sri_tbl = compute_sri_tables(g)
        sri_raw_mean = float(sri_tbl["SRI_raw_19q"].mean()) if not sri_tbl.empty else np.nan
        sri_ma4_mean = float(sri_tbl["SRI_ma4_16q"].dropna().mean()) if (not sri_tbl.empty and sri_tbl["SRI_ma4_16q"].notna().any()) else np.nan
        rec.update({
            "Valid_Windows": int(len(g)),
            "BR0_mean": round(float(g["BR0"].mean()), 4),
            "BRT_mean": round(float(g["BRT"].mean()), 4),
            "dBR_mean": round(float(g["dBR"].mean()), 4),
            "Prop_Window_Pct": round(float((g["dBR"] > 0).mean() * 100.0), 2),
            "Gen_ge2_Pct": round(float((g["Max_Prop_Gen"] >= 2).mean() * 100.0), 2),
            "Max_Gen_max": int(g["Max_Prop_Gen"].max()),
            "Direct_Loss_Ratio": round(float(g["Direct_Loss_Ratio"].mean()), 6),
            "Total_Loss_Ratio": round(float(g["Total_Loss_Ratio"].mean()), 6),
            "Prop_Added_Loss_Ratio": round(float(g["Prop_Added_Loss_Ratio"].mean()), 6),
            "SRI_raw_mean": round(sri_raw_mean, 4) if pd.notna(sri_raw_mean) else np.nan,
            "SRI_ma4_mean": round(sri_ma4_mean, 4) if pd.notna(sri_ma4_mean) else np.nan,
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def _plot_line_scan(df_sum: pd.DataFrame, x_col: str, x_label: str, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = df_sum[x_col].values

    # 左图：BR0, BRT, dBR
    ax = axes[0]
    ax.plot(x, df_sum["BR0_mean"], marker="o", lw=2, color="#1976D2", label="BR0 (Initial)")
    ax.plot(x, df_sum["BRT_mean"], marker="s", lw=2, color="#D32F2F", label="BRT (Final)")
    ax.plot(x, df_sum["dBR_mean"], marker="^", lw=2, ls="--", color="#388E3C", label="ΔBR (Contagion)")
    ax.set_xlabel(x_label, fontsize=11, fontweight="bold")
    ax.set_ylabel("Bankruptcy Ratio", fontsize=11, fontweight="bold")
    ax.set_title("Bankruptcy Ratio & Contagion Increment", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, ls="--")
    ax.legend(fontsize=9.5)

    # 右图：Prop_Added_Loss_Ratio & SRI_ma4
    ax2 = axes[1]
    l1 = ax2.plot(x, df_sum["Prop_Added_Loss_Ratio"], marker="D", lw=2, color="#F57C00", label="Prop_Added_Loss_Ratio")
    ax2.set_xlabel(x_label, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Prop_Added_Loss_Ratio", fontsize=11, fontweight="bold", color="#F57C00")
    ax2.grid(True, alpha=0.3, ls="--")
    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(x, df_sum["SRI_ma4_mean"], marker="s", lw=2, ls="--", color="#7B1FA2", label="SRI (MA4 Mean)")
    ax2_r.set_ylabel("SRI (MA4 Mean)", fontsize=11, fontweight="bold", color="#7B1FA2")
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9.5)
    ax2.set_title("Propagation-Added Loss & SRI", fontsize=12, fontweight="bold")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def _plot_2d_heatmap(
    df_sum: pd.DataFrame, row_col: str, col_col: str, title: str, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    specs = [
        (axes[0], "dBR_mean", "ΔBR (Contagion Increment)", "YlOrRd"),
        (axes[1], "Prop_Added_Loss_Ratio", "Prop_Added_Loss_Ratio", "Reds"),
    ]
    for ax, val_col, sub_t, cmap in specs:
        piv = df_sum.pivot(index=row_col, columns=col_col, values=val_col)
        data = piv.values.astype(float)
        vmax = float(np.nanmax(data)) if np.any(np.isfinite(data)) and np.nanmax(data) > 0 else 1e-4
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = data[i, j]
                c = "white" if v > vmax * 0.55 else "black"
                ax.text(j, i, f"{v:.5f}", ha="center", va="center", fontsize=10, color=c, fontweight="bold")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels([f"{c}" for c in piv.columns], fontsize=10)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([f"{r}" for r in piv.index], fontsize=10)
        ax.set_xlabel(col_col, fontsize=11, fontweight="bold")
        ax.set_ylabel(row_col, fontsize=11, fontweight="bold")
        ax.set_title(sub_t, fontsize=12, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def _export_scope(df_scope: pd.DataFrame, scope_dir: Path, scope_title: str) -> Dict[str, pd.DataFrame]:
    scope_dir.mkdir(parents=True, exist_ok=True)
    summaries: Dict[str, pd.DataFrame] = {}

    if "gamma_sweep" in df_scope["scan"].values:
        sub = df_scope[df_scope["scan"] == "gamma_sweep"]
        s_df = _summarize_scan(sub, ["gamma"])
        s_df.to_csv(scope_dir / "sens_gamma_sweep.csv", index=False, encoding="utf-8-sig")
        _plot_line_scan(s_df, "gamma", "Initial Calibration Quantile (γ)",
                        f"V2.1d Sensitivity: γ Sweep ({scope_title})",
                        scope_dir / "1_Gamma_Sweep.png")
        summaries["gamma_sweep"] = s_df

        # 额外导出 γ=0.45 基准逐行业汇总
        sub45 = sub[np.isclose(sub["gamma"], 0.45)]
        if not sub45.empty:
            sub45.to_csv(scope_dir / "panel_v21d_g045.csv", index=False, encoding="utf-8-sig")
            ind45 = sub45.groupby("Industry").agg(
                Valid_Quarters=("Quarter", "count"),
                BR0_mean=("BR0", "mean"),
                BRT_mean=("BRT", "mean"),
                dBR_mean=("dBR", "mean"),
                Direct_Loss_Ratio=("Direct_Loss_Ratio", "mean"),
                Total_Loss_Ratio=("Total_Loss_Ratio", "mean"),
                Prop_Added_Loss_Ratio=("Prop_Added_Loss_Ratio", "mean"),
                Max_Prop_Gen_max=("Max_Prop_Gen", "max"),
            ).reset_index().sort_values("dBR_mean", ascending=False)
            ind45.to_csv(scope_dir / "industry_summary_v21d_g045.csv", index=False, encoding="utf-8-sig")

    if "p_phi_grid_g045" in df_scope["scan"].values:
        sub = df_scope[df_scope["scan"] == "p_phi_grid_g045"]
        s_df = _summarize_scan(sub, ["p0", "phi"])
        s_df.to_csv(scope_dir / "sens_p_phi_grid_g045.csv", index=False, encoding="utf-8-sig")
        _plot_2d_heatmap(s_df, "p0", "phi",
                         f"V2.1d Sensitivity (γ=0.45): p0 × φ Grid ({scope_title})",
                         scope_dir / "2_P_Phi_Heatmap_g045.png")
        summaries["p_phi_grid_g045"] = s_df

    if "vis_grid_g045" in df_scope["scan"].values:
        sub = df_scope[df_scope["scan"] == "vis_grid_g045"]
        s_df = _summarize_scan(sub, ["alpha_p", "gamma_v"])
        s_df.to_csv(scope_dir / "sens_vis_grid_g045.csv", index=False, encoding="utf-8-sig")
        _plot_2d_heatmap(s_df, "alpha_p", "gamma_v",
                         f"V2.1d Sensitivity (γ=0.45): α × γ_v Grid ({scope_title})",
                         scope_dir / "3_Vis_Heatmap_g045.png")
        summaries["vis_grid_g045"] = s_df

    if "delta_sweep_g045" in df_scope["scan"].values:
        sub = df_scope[df_scope["scan"] == "delta_sweep_g045"]
        s_df = _summarize_scan(sub, ["delta_shock"])
        s_df.to_csv(scope_dir / "sens_delta_sweep_g045.csv", index=False, encoding="utf-8-sig")
        _plot_line_scan(s_df, "delta_shock", "Exogenous Equity Buffer Haircut (δ)",
                        f"V2.1d Stress Test (γ=0.45): δ Sweep ({scope_title})",
                        scope_dir / "4_Delta_Stress_g045.png")
        summaries["delta_sweep_g045"] = s_df

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.1d 高 γ (0.45) 与多参数敏感性分析（分别输出 29 主样本与 31 含金融）")
    parser.add_argument("--config", default="02_实验配置/v2_1d_sensitivity_g045.yaml", help="配置文件路径")
    parser.add_argument("--workers", type=int, default=None, help="并行进程数（推荐 8）")
    parser.add_argument("--scans", default=None, help="可选：逗号分隔要跑的扫描名，默认全部 4 组")
    parser.add_argument("--inds", default=None, help="可选：逗号分隔行业名用于冒烟测试")
    args = parser.parse_args()

    t0 = time.time()
    proj = Path(__file__).resolve().parent.parent
    cfg_path = proj / args.config
    cfg = load_config(str(cfg_path))
    raw_root = str(proj / cfg["raw_data_root"])
    quarters = list(cfg["quarters"])
    excluded = set(cfg.get("excluded_industries", ["银行", "非银金融"]))
    strip_mode = cfg.get("strip_last_row_mode", "auto_by_name")
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 8))
    selected_scans = [x.strip() for x in args.scans.split(",") if x.strip()] if args.scans else None

    all_inds = discover_industries(raw_root)
    if args.inds:
        req = [x.strip().rstrip("I") for x in args.inds.split(",") if x.strip()]
        inds = [x for x in req if x in all_inds]
    else:
        inds = all_inds

    scenarios = _build_scenarios(cfg, selected_scans)
    tasks = [(raw_root, ind, q, scenarios, strip_mode) for ind in inds for q in quarters]

    print("=" * 72)
    print(f"开始 V2.1d 高 γ (0.45) 敏感性分析 | commit={get_git_commit(str(proj))}")
    print(f"行业数={len(inds)} (含金融) | 季度数={len(quarters)} | 参数情景数={len(scenarios)} | workers={workers}")
    print("=" * 72)

    if workers > 1 and len(tasks) > 4:
        with Pool(workers) as pool:
            nested = pool.map(_cell_worker, tasks)
    else:
        nested = [_cell_worker(t) for t in tasks]

    all_rows = [r for chunk in nested for r in chunk]
    df_all = pd.DataFrame(all_rows)
    df_main = df_all[~df_all["Industry"].isin(excluded)].copy()

    out_root = proj / "00_最新产出与图表总汇" / "V2.1d_高gamma敏感性分析"
    out_root.mkdir(parents=True, exist_ok=True)
    # 保存配置副本
    (out_root / cfg_path.name).write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    sum_main = _export_scope(df_main, out_root / "Main29_不含金融", "Main 29 Non-Financial")
    sum_all = _export_scope(df_all, out_root / "All31_含金融", "All 31 incl. Financial")

    # 控制台打印 γ 扫描对照预览
    if "gamma_sweep" in sum_main:
        print("\n=== [Main29 不含金融] γ 敏感性预览 ===")
        print(sum_main["gamma_sweep"][["gamma", "BR0_mean", "BRT_mean", "dBR_mean", "Direct_Loss_Ratio", "Total_Loss_Ratio", "Prop_Added_Loss_Ratio", "SRI_ma4_mean"]].to_string(index=False))
    if "gamma_sweep" in sum_all:
        print("\n=== [All31 含金融] γ 敏感性预览 ===")
        print(sum_all["gamma_sweep"][["gamma", "BR0_mean", "BRT_mean", "dBR_mean", "Direct_Loss_Ratio", "Total_Loss_Ratio", "Prop_Added_Loss_Ratio", "SRI_ma4_mean"]].to_string(index=False))

    # 写入 README.md
    readme = f"""# V2.1d 高 γ (0.45) 与多参数敏感性分析

- **基准模型**：`V2.1d`（净资产缓冲、毛利率 V2、稀疏骨干网、全下游按权下传、同步更新、双重早停）
- **复现命令**：`python src/run_sensitivity_v2.py --workers 8`
- **配置文件**：`{cfg_path.name}`（共 `{len(scenarios)}` 组参数设定，总耗时 `{time.time() - t0:.1f}s`）
- **两套独立产出目录**：
  - `Main29_不含金融/`：严格剔除银行与非银金融后的 29 个实体主样本行业结果与图表
  - `All31_含金融/`：包含银行与非银金融在内的 31 个全行业对照结果与图表
- **每套目录包含 4 组扫描 CSV 与 4 张学术图**：
  1. `sens_gamma_sweep.csv` & `1_Gamma_Sweep.png`：`γ ∈ [0.15, 0.25, 0.35, 0.45, 0.55]`（附 `γ=0.45` 逐行业汇总 `industry_summary_v21d_g045.csv`）
  2. `sens_p_phi_grid_g045.csv` & `2_P_Phi_Heatmap_g045.png`：`γ = 0.45` 下 `p0 × φ`（3×3 网格）
  3. `sens_vis_grid_g045.csv` & `3_Vis_Heatmap_g045.png`：`γ = 0.45` 下可视度 `α × γ_v`（3×3 网格）
  4. `sens_delta_sweep_g045.csv` & `4_Delta_Stress_g045.png`：`γ = 0.45` 下外生缓冲扣减 `δ ∈ [0.0, 0.25, 0.50, 0.75]`
"""
    (out_root / "README.md").write_text(readme, encoding="utf-8")
    print(f"\n[OK] 全部敏感性分析完成 (耗时 {time.time() - t0:.1f}s)！输出目录: {out_root}")


if __name__ == "__main__":
    main()
