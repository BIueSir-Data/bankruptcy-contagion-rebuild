# -*- coding: utf-8 -*-
"""
run_chapter5_sensitivity_v2.py —— 移植自 Sensitivity_5_1 的第五章标准敏感性分析与双语出图
================================================================================
严格按照原第五章（5.1 γ 四相态演化 & 5.2 p × φ 结构不变性与趋势一致性）方案，
迁移至当前冻结基准模型 V2.1d，并同时输出两套独立口径：
  - Main29_不含金融/（29 个实体主样本行业）
  - All31_含金融/   （31 个全行业对照）

用法示例（在 重建实验方案/ 目录下运行）：
  # 全量 31 行业一键跑完 5.1 (20点 γ) + 5.2 (γ=0.45, 25组 p×φ) + 中英双语图 5-1~5-13：
  python 01_核心代码/run_chapter5_sensitivity_v2.py --workers 8

  # 仅跑 5.1 或 5.2：
  python 01_核心代码/run_chapter5_sensitivity_v2.py --workers 8 --part 51
  python 01_核心代码/run_chapter5_sensitivity_v2.py --workers 8 --part 52
"""
from __future__ import annotations

import argparse
import itertools
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import chi2, pearsonr, rankdata, spearmanr

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import discover_industries, get_git_commit, load_config, quarter_seed
from engine_v2 import prepare_quarter_v2, simulate_network_v2

plt.rcParams["axes.unicode_minus"] = False

DPI = 300
ALPHA_KW = 0.001
CMAP_RISK = LinearSegmentedColormap.from_list("risk", ["#F7F9FB", "#9EC5E0", "#3B7EA1", "#1B4F72"])

IND_EN = {
    "交通运输": "Transportation", "休闲服务": "Leisure Services", "传媒": "Media",
    "公用事业": "Utilities", "农林牧渔": "Agriculture", "化工": "Chemicals",
    "医药生物": "Pharma & Biotech", "商业贸易": "Commerce & Trade",
    "国防军工": "Defense & Military", "家用电器": "Home Appliances",
    "建筑材料": "Building Materials", "建筑装饰": "Construction",
    "房地产": "Real Estate", "有色金属": "Non-ferrous Metals",
    "机械设备": "Machinery", "汽车": "Automobiles", "煤炭": "Coal",
    "环保": "Environmental Prot.", "电子": "Electronics",
    "电气设备": "Electrical Equip.", "石油石化": "Petroleum & Petrochem.",
    "纺织服装": "Textiles & Apparel", "综合": "Conglomerates",
    "美容护理": "Beauty & Care", "计算机": "Computers",
    "轻工制造": "Light Industry", "通信": "Telecom", "钢铁": "Iron & Steel",
    "银行": "Banking", "非银金融": "Non-bank Financials", "食品饮料": "Food & Beverage",
}

TEXT = {
    "en": {
        "xlabel": r"External shock intensity  $\gamma$",
        "y_lambda": r"Secondary conditional penetration rate  $\bar{\lambda}$",
        "y_tconv": r"Convergence step  $\bar{T}_{conv}$",
        "y_eta2": r"Industry differentiation  $\eta^{2}_{Industry}$",
        "y_br": "Bankruptcy rate",
        "t_lambda": "Secondary Conditional Penetration vs Shock Intensity (V2.1d)",
        "t_tconv": "Multi-hop Cascade Duration (V2.1d)",
        "t_eta2": "Industry Structural Differentiation (V2.1d)",
        "t_br": "Initial vs Final Bankruptcy Rate (V2.1d)",
        "l_br0": r"$BR_0$ (initial)", "l_brt": r"$BR_T$ (final)",
        "sup": r"External Shock Intensity ($\gamma$) Sweep Overview (V2.1d)",
        "a1": r"$\gamma^{*}$=0.25", "a2": r"$\gamma$=0.45", "xsym": r"$\gamma$",
        "p1": "(a) Secondary conditional penetration", "p2": "(b) Cascade duration",
        "p3": "(c) Industry differentiation", "p4": "(d) Initial vs final bankruptcy rate",
        "loss_t": "Three Equity Loss Ratios vs External Shock Intensity (V2.1d)",
        "loss_y1": "Equity Loss Ratio", "loss_y2": "Propagation-Added Loss Ratio",
        "loss_dir": "Direct Loss Ratio (prop off)", "loss_tot": "Total Loss Ratio (prop on)",
        "loss_prop": "Prop-Added Loss Ratio (Total - Direct)",
        "loss_p1": "(a) Direct Loss Ratio vs Total Loss Ratio",
        "loss_p2": "(b) Propagation-Added Loss Ratio (Total - Direct)",
        "rho_t": "Industry Rank Spearman %s Matrix",
        "rho_s": "(%s = %g, n = %d scenarios)",
        "tb_y": "Jaccard similarity vs baseline", "tb_t": "Top / Bottom 5 Industry Set Invariance",
        "tb_s": "(baseline p = %g, %s = %g)", "tb_top": "Top 5", "tb_bot": "Bottom 5",
        "sri_x": "Quarter", "sri_y": "Systemic Risk Index (SRI)",
        "sri_t": "SRI Trajectories under %d Propagation-Parameter Settings",
        "sri_s": "(%s = %g, baseline in bold)", "sri_base": "baseline p=%g, %s=%g",
        "ss_l": "Varying p  (%s = %g)", "ss_r": "Varying %s  (p = %g)",
        "surf1": "Mean SRI level", "surf2": "Mean final bankruptcy rate (BRT)",
        "surf_t": "Amplitude Response Surface: p x %s   (%s = %g)",
        "con_y": "Correlation with baseline SRI", "con_t": "Trend Concordance of SRI Series",
        "con_1": "Pearson (quarterly SRI)", "con_2": "Pearson (annual means)",
        "ref": "0.95 reference",
        "kw_ax": "Industry (sorted by median rank)",
        "kw_ay": "Rank across %d scenarios (1 = riskiest)",
        "kw_t1": "(a) Rank distribution of %d industries", "kw_t2": "(b) W and %s vs decision thresholds",
        "kw_obs": "observed", "kw_thr": "threshold", "kw_chi": r"$\chi^{2}$" + " (df=%d)",
        "tm_x": "Quarter", "tm_y": "SRI",
        "tm_t1": "(a) Baseline turning points vs all scenarios",
        "tm_t2": "(b) Turning-point match rate by scenario",
        "tm_base": "baseline", "tm_pk": "baseline peaks", "tm_tr": "baseline troughs",
        "tm_p2": "Peak", "tm_t2b": "Trough", "tm_sx": "Scenario (p, %s)",
        "tm_y2": "Match rate vs baseline", "tm_ref": "1.00 reference",
        "phi_sym": r"$\phi$", "gamma_sym": r"$\gamma$", "rho_sym": r"$\rho$",
        "chi_sym": r"$\chi^{2}$",
    },
    "zh": {
        "xlabel": "外部冲击强度  γ",
        "y_lambda": "次生条件穿透率  λ̄",
        "y_tconv": "稳态收敛步长  T̄conv",
        "y_eta2": "行业结构区分度  η²",
        "y_br": "破产率",
        "t_lambda": "次生条件穿透率随冲击强度演化（V2.1d）",
        "t_tconv": "多跳级联持续期（V2.1d）",
        "t_eta2": "行业结构区分度（V2.1d）",
        "t_br": "初始与期末破产率对比（V2.1d）",
        "l_br0": "BR0（初始）", "l_brt": "BRT（期末）",
        "sup": "外部冲击强度 γ 扫描演化总览（V2.1d）",
        "a1": "γ*=0.25", "a2": "γ=0.45", "xsym": "γ",
        "p1": "（a）次生条件穿透率", "p2": "（b）级联持续期",
        "p3": "（c）行业结构区分度", "p4": "（d）初始与期末破产率",
        "loss_t": "三类损失率随外部冲击强度 γ 的演化（V2.1d）",
        "loss_y1": "净资产损失率", "loss_y2": "传播新增损失率",
        "loss_dir": "直接损失率（传播关闭）", "loss_tot": "总损失率（传播开启）",
        "loss_prop": "传播新增损失率（总损失 - 直接损失）",
        "loss_p1": "（a）直接损失率 vs 总损失率",
        "loss_p2": "（b）传播新增损失率（总损失 - 直接损失）",
        "rho_t": "行业位序 Spearman %s 相关矩阵",
        "rho_s": "（%s = %g，%d 个情景）",
        "tb_y": "与基准组的 Jaccard 相似度", "tb_t": "头尾 5 行业集合不变性",
        "tb_s": "（基准 p = %g，%s = %g）", "tb_top": "前 5 高危行业", "tb_bot": "后 5 低危行业",
        "sri_x": "季度", "sri_y": "系统性风险指数（SRI）",
        "sri_t": "%d 组传导参数下的 SRI 演化轨迹",
        "sri_s": "（%s = %g，基准情景加粗）", "sri_base": "基准 p=%g，%s=%g",
        "ss_l": "固定 %s=%g，变动 p", "ss_r": "变动 %s（固定 p=%g）",
        "surf1": "SRI 时序均值", "surf2": "期末破产率均值（BRT）",
        "surf_t": "振幅响应面：p × %s   （%s = %g）",
        "con_y": "与基准 SRI 的相关系数", "con_t": "SRI 时序趋势一致性",
        "con_1": "Pearson（季度 SRI）", "con_2": "Pearson（年度均值）",
        "ref": "0.95 参考线",
        "kw_ax": "行业（按中位排名排序）",
        "kw_ay": "%d 个情景下的排名（1 = 最高危）",
        "kw_t1": "（a）%d 个行业的排名分布", "kw_t2": "（b）W 与 %s 对照判定阈值",
        "kw_obs": "实测值", "kw_thr": "判定阈值", "kw_chi": "χ²（df=%d）",
        "tm_x": "季度", "tm_y": "SRI",
        "tm_t1": "（a）基准拐点与其他情景曲线",
        "tm_t2": "（b）各情景拐点匹配率",
        "tm_base": "基准情景", "tm_pk": "基准峰值季度", "tm_tr": "基准谷值季度",
        "tm_p2": "峰值", "tm_t2b": "谷值", "tm_sx": "情景（p, %s）",
        "tm_y2": "相对基准的匹配率", "tm_ref": "1.00 参考线",
        "phi_sym": "φ", "gamma_sym": "γ", "rho_sym": "ρ", "chi_sym": "χ²",
    },
}


def set_lang(lang: str) -> List[str]:
    latin, cjk = "Times New Roman", "SimSun" if lang == "zh" else "Times New Roman"
    ff = [latin] if lang == "en" else [latin, cjk]
    plt.rcParams["font.family"] = ff
    plt.rcParams["font.serif"] = ff
    plt.rcParams["font.sans-serif"] = ff + ["Microsoft YaHei", "SimHei"]
    plt.rcParams["mathtext.fontset"] = "stix"
    return ff


def ind_label(name: str, lang: str) -> str:
    return IND_EN.get(name, name) if lang == "en" else name


def style_ax(ax, ff: List[str], size: float = 9) -> None:
    ax.tick_params(labelsize=size)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_family(ff)
    ax.grid(True, alpha=0.3, linestyle="--")


def draw_anchors(ax, ff: List[str], a1: str, a2: str) -> None:
    ax.axvline(0.25, color="#1F618D", linestyle="--", linewidth=1.2, zorder=1)
    ax.axvline(0.45, color="#943126", linestyle="--", linewidth=1.2, zorder=1)
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    if span <= 0:
        ax.set_ylim(y0 - 0.5, y1 + 0.5)
        y0, y1 = ax.get_ylim()
        span = y1 - y0
    ax.annotate(a1, xy=(0.25, y1), xytext=(0.262, y0 + 0.88 * span),
                fontsize=8, family=ff, color="#1F618D")
    ax.annotate(a2, xy=(0.45, y1), xytext=(0.462, y0 + 0.88 * span),
                fontsize=8, family=ff, color="#943126")


def save_fig(fig, out_dir: Path, filename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / filename
    fig.savefig(p, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ============================ 并行仿真 Worker ============================
def _worker_part51(task):
    raw_root, ind, q, gamma_list, base_params, strip_mode = task
    rows = []
    for g in gamma_list:
        p = dict(base_params)
        g = float(g)
        prep, _ = prepare_quarter_v2(raw_root, ind, q, g, p, strip_mode)
        if prep is None:
            continue
        df = prep["df"]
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
        rows.append({
            "Quarter": q, "Industry": ind, "gamma": g,
            "BR0": res["BR0"], "BRT": res["BRT"], "dBR": res["dBR"],
            "lambda": res["lambda"],
            "Direct_Loss_Ratio": direct_l, "Total_Loss_Ratio": total_l,
            "Prop_Added_Loss_Ratio": prop_l, "Loss_Ratio": total_l,
            "T_last_activation": res["T_last_activation"], "T_run": res["T_run"],
            "WCC": prep["wcc"], "Leverage": prep["lev"],
            "N_firms": prep["n"], "N_initial": res["N_initial"],
            "N_final": res["N_final"], "N_secondary": res["N_secondary"],
        })
    return rows


def _worker_part52(task):
    raw_root, ind, q, gamma_fixed, p_list, phi_list, base_params, strip_mode = task
    p_prep = dict(base_params)
    prep, _ = prepare_quarter_v2(raw_root, ind, q, float(gamma_fixed), p_prep, strip_mode)
    if prep is None:
        return []

    df = prep["df"]
    A = prep["A"]
    k_arr = df["k_agent"].values.astype(float)
    tau_arr = df["tau_agent"].values.astype(float)
    vis_arr = df["vis"].values.astype(float)
    init_buf = df["init_buffer"].values.astype(float)
    threshold = df["threshold_buf"].values.astype(float)
    is_initial = (df["is_bankrupt"].values == 1)
    salt = int(base_params.get("seed_salt", 0))

    rows = []
    for p0, ph in itertools.product(p_list, phi_list):
        p0, ph = float(p0), float(ph)
        sim_p = dict(base_params)
        sim_p["p0"] = p0
        sim_p["phi"] = ph
        sd = quarter_seed(ind, q, float(gamma_fixed), p0, ph, salt=salt)
        res = simulate_network_v2(
            A=A, k_arr=k_arr, tau_arr=tau_arr, vis_arr=vis_arr,
            init_buf=init_buf, threshold=threshold, is_initial=is_initial,
            params=sim_p, seed=sd, propagation_enabled=True,
        )
        direct_l = float(res["Direct_Loss_Ratio"])
        total_l = float(res["Loss_Ratio"])
        prop_l = (total_l - direct_l) if (pd.notna(total_l) and pd.notna(direct_l)) else np.nan
        rows.append({
            "Quarter": q, "Industry": ind,
            "gamma": float(gamma_fixed), "p": p0, "phi": ph,
            "BR0": res["BR0"], "BRT": res["BRT"], "dBR": res["dBR"],
            "lambda": res["lambda"],
            "Direct_Loss_Ratio": direct_l, "Total_Loss_Ratio": total_l,
            "Prop_Added_Loss_Ratio": prop_l, "Loss_Ratio": total_l,
            "T_last_activation": res["T_last_activation"],
            "WCC": prep["wcc"], "Leverage": prep["lev"],
        })
    return rows


# ============================ 指标聚合（对齐 Sensitivity_5_1） ============================
def _compute_panel_metrics(d: pd.DataFrame) -> dict:
    d = d.sort_values(["Industry", "Quarter"]).copy()
    for src, dst in [("BRT", "R_BR"), ("Loss_Ratio", "R_LS"),
                     ("Leverage", "R_LEV"), ("WCC", "R_WCC")]:
        d[dst] = d.groupby("Industry")[src].transform(lambda s: s.rolling(4).mean())
    d["IRCI"] = d["R_BR"] * d["R_LS"]
    d["lam_eff"] = ((d["BRT"] - d["BR0"]) / (1.0 - d["BR0"]).clip(lower=1e-12)).clip(0.0, 1.0)

    ind_irci = d.groupby("Industry")["IRCI"].mean()

    w = d.dropna(subset=["IRCI", "R_LEV", "R_WCC"]).copy()
    if w.empty:
        sri = pd.Series(dtype=float)
    else:
        w["RawW"] = w["R_LEV"] * w["R_WCC"]
        w["TotW"] = w.groupby("Quarter")["RawW"].transform("sum")
        w["Nw"] = np.where(w["TotW"] > 0, w["RawW"] / w["TotW"], 0.0)
        w["WR"] = w["Nw"] * w["IRCI"]
        sri = w.groupby("Quarter")["WR"].sum().sort_index()

    lambda_bar = float(d.groupby("Quarter")["lam_eff"].mean().mean())
    tconv_bar = float(d.groupby("Quarter")["T_last_activation"].median().median())

    sub = d.dropna(subset=["IRCI"])
    if len(sub) >= 5 and sub["IRCI"].nunique() >= 2:
        mu = float(sub["IRCI"].mean())
        sst = float(((sub["IRCI"] - mu) ** 2).sum())
        nk = sub.groupby("Industry")["IRCI"].count()
        xk = sub.groupby("Industry")["IRCI"].mean()
        ss_ind = float(((xk - mu) ** 2 * nk).sum())
        nt = sub.groupby("Quarter")["IRCI"].count()
        xt = sub.groupby("Quarter")["IRCI"].mean()
        ss_time = float(((xt - mu) ** 2 * nt).sum())
        eta2_ind = ss_ind / sst if sst > 0 else float("nan")
        eta2_time = ss_time / sst if sst > 0 else float("nan")
    else:
        eta2_ind = eta2_time = float("nan")

    return {
        "ind_irci": ind_irci,
        "sri": sri,
        "lambda_bar": lambda_bar,
        "tconv_bar": tconv_bar,
        "eta2_ind": eta2_ind,
        "eta2_time": eta2_time,
        "br0_mean": float(d["BR0"].mean()),
        "brt_mean": float(d["BRT"].mean()),
        "dBR_mean": float(d["dBR"].mean()),
        "direct_loss_mean": float(d["Direct_Loss_Ratio"].mean()),
        "total_loss_mean": float(d["Total_Loss_Ratio"].mean()),
        "prop_loss_mean": float(d["Prop_Added_Loss_Ratio"].mean()),
        "cells": int(len(d)),
        "irci_cells": int(len(sub)),
    }


def _safe_spearman(a: pd.Series, b: pd.Series) -> Tuple[float, float]:
    va, vb = np.asarray(a, float), np.asarray(b, float)
    if np.std(va) < 1e-15 and np.std(vb) < 1e-15:
        return 1.0, 0.0
    if np.std(va) < 1e-15 or np.std(vb) < 1e-15:
        return 0.0, 1.0
    r, p = spearmanr(va, vb)
    return (float(r) if np.isfinite(r) else 1.0), (float(p) if np.isfinite(p) else 0.0)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    va, vb = np.asarray(a, float), np.asarray(b, float)
    if len(va) < 2:
        return 1.0, 0.0
    if np.std(va) < 1e-15 and np.std(vb) < 1e-15:
        return (1.0, 0.0) if np.allclose(va, vb) else (0.0, 1.0)
    if np.std(va) < 1e-15 or np.std(vb) < 1e-15:
        return 0.0, 1.0
    r, p = pearsonr(va, vb)
    return (float(r) if np.isfinite(r) else 1.0), (float(p) if np.isfinite(p) else 0.0)


# ============================ 5.1 出表与出图 ============================
def run_part51_report(df_p51: pd.DataFrame, scope_dir: Path, langs: List[str]) -> None:
    if df_p51.empty:
        return
    tab_dir = scope_dir / "表格"
    tab_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = scope_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    df_p51.to_csv(cache_dir / "panel_part51_gamma.csv", index=False, encoding="utf-8-sig")

    rows = []
    for g_val, grp in df_p51.groupby("gamma"):
        m = _compute_panel_metrics(grp)
        rows.append({
            "gamma": float(g_val),
            "lambda_bar": m["lambda_bar"],
            "tconv_bar": m["tconv_bar"],
            "eta2_ind": m["eta2_ind"],
            "eta2_time": m["eta2_time"],
            "br0_mean": m["br0_mean"],
            "brt_mean": m["brt_mean"],
            "dBR_mean": m["dBR_mean"],
            "Direct_Loss_Ratio": m["direct_loss_mean"],
            "Total_Loss_Ratio": m["total_loss_mean"],
            "Prop_Added_Loss_Ratio": m["prop_loss_mean"],
            "cells": m["cells"],
            "irci_cells": m["irci_cells"],
        })
    sum_df = pd.DataFrame(rows).sort_values("gamma").reset_index(drop=True)
    sum_df.round(6).to_csv(tab_dir / "table_51_gamma_phases.csv", index=False, encoding="utf-8-sig")

    g_arr = sum_df["gamma"].values
    max_t = float(np.nanmax(sum_df["tconv_bar"].values)) if len(sum_df) else 0.0
    t_ticks = list(range(0, max(int(np.ceil(max_t)) + 2, 3)))

    for lang in langs:
        ff = set_lang(lang)
        t = TEXT[lang]
        out_dir = scope_dir / ("中文版" if lang == "zh" else "English")
        for old_name in ["图5-1_γ四相态演化总览.png", "Fig5-1_Gamma_Four_Phase_Overview.png"]:
            old_p = out_dir / old_name
            if old_p.exists():
                old_p.unlink()

        fig_specs = [
            (
                "图5-2_次生条件穿透率.png" if lang == "zh" else "Fig5-2_Secondary_Penetration_Rate.png",
                "lambda_bar", "-o", "#1F618D", t["y_lambda"], t["t_lambda"], None,
            ),
            (
                "图5-3_稳态收敛步长.png" if lang == "zh" else "Fig5-3_Convergence_Step.png",
                "tconv_bar", "-s", "#B9770E", t["y_tconv"], t["t_tconv"], t_ticks,
            ),
            (
                "图5-4_行业结构区分度.png" if lang == "zh" else "Fig5-4_Industry_Differentiation.png",
                "eta2_ind", "-^", "#1E8449", t["y_eta2"], t["t_eta2"], None,
            ),
        ]
        for fname, col, fmt, color, ylabel, title, yticks in fig_specs:
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            ax.plot(g_arr, sum_df[col], fmt, color=color, linewidth=1.8, markersize=5,
                    markeredgecolor="black", markeredgewidth=0.4)
            ax.set_xlim(0.03, 1.02)
            if yticks is not None:
                ax.set_yticks(yticks)
            ax.set_xlabel(t["xlabel"], fontsize=11, fontweight="bold", family=ff)
            ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", family=ff)
            ax.set_title(title, fontsize=12, fontweight="bold", family=ff)
            style_ax(ax, ff)
            draw_anchors(ax, ff, t["a1"], t["a2"])
            save_fig(fig, out_dir, fname)

        # 图 5-5：同时绘制 BR0（初始）与 BRT（期末）
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.plot(g_arr, sum_df["br0_mean"], "-o", color="#2E86C1", linewidth=1.8, markersize=5,
                markeredgecolor="black", markeredgewidth=0.4, label=t["l_br0"])
        ax.plot(g_arr, sum_df["brt_mean"], "-s", color="#C0392B", linewidth=1.8, markersize=5,
                markeredgecolor="black", markeredgewidth=0.4, label=t["l_brt"])
        ax.set_xlim(0.03, 1.02)
        ax.set_xlabel(t["xlabel"], fontsize=11, fontweight="bold", family=ff)
        ax.set_ylabel(t["y_br"], fontsize=11, fontweight="bold", family=ff)
        ax.set_title(t["t_br"], fontsize=12, fontweight="bold", family=ff)
        style_ax(ax, ff)
        draw_anchors(ax, ff, t["a1"], t["a2"])
        ax.legend(prop={"family": ff, "size": 9}, loc="upper left")
        save_fig(fig, out_dir, "图5-5_初始与期末破产率.png" if lang == "zh" else "Fig5-5_BR0_BRT.png")

        # 图 5-5b：三类损失率（直接、总、传播新增）随 γ 演化（双联图）
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 7.0), sharex=True)
        ax1.plot(g_arr, sum_df["Direct_Loss_Ratio"], "-o", color="#2E86C1", linewidth=1.8, markersize=5,
                 markeredgecolor="black", markeredgewidth=0.4, label=t["loss_dir"])
        ax1.plot(g_arr, sum_df["Total_Loss_Ratio"], "-s", color="#C0392B", linewidth=1.8, markersize=5,
                 markeredgecolor="black", markeredgewidth=0.4, label=t["loss_tot"])
        ax1.set_ylabel(t["loss_y1"], fontsize=10.5, fontweight="bold", family=ff)
        ax1.set_title(t["loss_p1"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax1, ff)
        draw_anchors(ax1, ff, t["a1"], t["a2"])
        ax1.legend(prop={"family": ff, "size": 9}, loc="upper left")

        ax2.plot(g_arr, sum_df["Prop_Added_Loss_Ratio"], "-^", color="#27AE60", linewidth=1.8, markersize=5,
                 markeredgecolor="black", markeredgewidth=0.4, label=t["loss_prop"])
        ax2.set_xlim(0.03, 1.02)
        ax2.set_xlabel(t["xlabel"], fontsize=10.5, fontweight="bold", family=ff)
        ax2.set_ylabel(t["loss_y2"], fontsize=10.5, fontweight="bold", family=ff)
        ax2.set_title(t["loss_p2"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax2, ff)
        draw_anchors(ax2, ff, t["a1"], t["a2"])
        ax2.legend(prop={"family": ff, "size": 9}, loc="upper left")

        fig.suptitle(t["loss_t"], fontsize=12, fontweight="bold", family=ff)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        save_fig(fig, out_dir, "图5-5b_三类损失率随γ演化.png" if lang == "zh" else "Fig5-5b_Three_Loss_Ratios.png")

        # 图 5-1：2×2 γ 扫描总览（无相态底色与名称）
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
        ax = axes[0, 0]
        ax.plot(g_arr, sum_df["lambda_bar"], "-o", color="#1F618D", linewidth=1.7, markersize=4)
        ax.set_ylabel(t["y_lambda"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["p1"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax, ff); draw_anchors(ax, ff, t["a1"], t["a2"])

        ax = axes[0, 1]
        ax.plot(g_arr, sum_df["tconv_bar"], "-s", color="#B9770E", linewidth=1.7, markersize=4)
        ax.set_yticks(t_ticks)
        ax.set_ylabel(t["y_tconv"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["p2"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax, ff); draw_anchors(ax, ff, t["a1"], t["a2"])

        ax = axes[1, 0]
        ax.plot(g_arr, sum_df["eta2_ind"], "-^", color="#1E8449", linewidth=1.7, markersize=4)
        ax.set_ylabel(t["y_eta2"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["p3"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax, ff); draw_anchors(ax, ff, t["a1"], t["a2"])

        ax = axes[1, 1]
        ax.plot(g_arr, sum_df["br0_mean"], "-o", color="#2E86C1", linewidth=1.7, markersize=4, label=t["l_br0"])
        ax.plot(g_arr, sum_df["brt_mean"], "-s", color="#C0392B", linewidth=1.7, markersize=4, label=t["l_brt"])
        ax.set_ylabel(t["y_br"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["p4"], fontsize=10.5, fontweight="bold", family=ff)
        style_ax(ax, ff); draw_anchors(ax, ff, t["a1"], t["a2"])
        ax.legend(prop={"family": ff, "size": 9}, loc="upper left")

        for ax_sub in axes.ravel():
            ax_sub.set_xlim(0.03, 1.02)
            ax_sub.set_xlabel(t["xsym"], fontsize=11, fontweight="bold", family=ff)
        fig.suptitle(t["sup"], fontsize=13, fontweight="bold", family=ff)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        save_fig(fig, out_dir, "图5-1_γ扫描演化总览.png" if lang == "zh" else "Fig5-1_Gamma_Sweep_Overview.png")


# ============================ 5.2 出表与出图 ============================
def _turning_points(v: np.ndarray) -> Tuple[List[int], List[int]]:
    pk = [i for i in range(1, len(v) - 1) if v[i] > v[i - 1] and v[i] > v[i + 1]]
    tr = [i for i in range(1, len(v) - 1) if v[i] < v[i - 1] and v[i] < v[i + 1]]
    return pk, tr


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa | sb), 1)


def _scen_label(p0: float, phi: float) -> str:
    return f"p{p0:g}_f{phi:g}"


def run_part52_report(
    df_p52: pd.DataFrame,
    scope_dir: Path,
    gamma_fixed: float,
    p_list: List[float],
    phi_list: List[float],
    base_pair: Tuple[float, float],
    langs: List[str],
) -> None:
    if df_p52.empty:
        return
    tab_dir = scope_dir / "表格"
    tab_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = scope_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    df_p52.to_csv(cache_dir / "panel_part52_pphi.csv", index=False, encoding="utf-8-sig")

    data: Dict[str, dict] = {}
    for (p0, ph), grp in df_p52.groupby(["p", "phi"]):
        k = _scen_label(float(p0), float(ph))
        data[k] = _compute_panel_metrics(grp)

    bp, bph = float(base_pair[0]), float(base_pair[1])
    base = _scen_label(bp, bph)
    if base not in data:
        base = sorted(data.keys())[0]

    keys = sorted(data.keys(), key=lambda k: (float(k.split("_")[0][1:]), float(k.split("_")[1][1:])))
    ind = pd.DataFrame({k: data[k]["ind_irci"] for k in keys})
    sri = pd.DataFrame({k: data[k]["sri"] for k in keys}).dropna(how="any")
    if sri.empty:
        return
    q = list(sri.index)
    P = np.array(sorted(set(float(x) for x in p_list)))
    PH = np.array(sorted(set(float(x) for x in phi_list)))
    n = len(keys)
    n_k = ind.shape[0]

    # S1: Spearman rho 矩阵
    RHO = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            rho, _ = _safe_spearman(ind[keys[i]].rank(ascending=False), ind[keys[j]].rank(ascending=False))
            RHO[i, j] = RHO[j, i] = rho
    off = RHO[np.triu_indices(n, 1)] if n > 1 else np.array([1.0])

    # S2: Kendall's W
    ranks = np.apply_along_axis(lambda v: rankdata(-v, method="average"), 0, ind.values)
    Rk = ranks.sum(axis=1)
    S_stat = float(((Rk - Rk.mean()) ** 2).sum())
    denom_kw = n ** 2 * (n_k ** 3 - n_k)
    W = (12.0 * S_stat / denom_kw) if denom_kw > 0 else 1.0
    dfree = max(n_k - 1, 1)
    chi2_stat = n * dfree * W
    kp = float(chi2.sf(chi2_stat, dfree))
    crit = float(chi2.isf(ALPHA_KW, dfree))

    # S3: Top5 / Bottom5 Jaccard
    k_top = min(5, n_k)
    top5_b = list(ind[base].nlargest(k_top).index)
    bot5_b = list(ind[base].nsmallest(k_top).index)
    jt = {k: _jaccard(list(ind[k].nlargest(k_top).index), top5_b) for k in keys}
    jb = {k: _jaccard(list(ind[k].nsmallest(k_top).index), bot5_b) for k in keys}

    # T1–T4: SRI 趋势一致性
    sb = sri[base].values
    pk_b, tr_b = _turning_points(sb)
    pk_b_q = [q[i] for i in pk_b]
    tr_b_q = [q[i] for i in tr_b]
    yr = np.array([str(x)[:4] for x in q])
    yrs = sorted(set(yr))
    ann_b = np.array([sb[yr == y].mean() for y in yrs])
    dsign_b = np.sign(np.diff(sb))

    rows = []
    for k in keys:
        v = sri[k].values
        r, rp = _safe_pearson(sb, v)
        rs, _ = _safe_spearman(pd.Series(sb), pd.Series(v))
        ann = np.array([v[yr == y].mean() for y in yrs])
        r_ann, _ = _safe_pearson(ann_b, ann)
        agree = float((np.sign(np.diff(v)) == dsign_b).mean()) if len(v) > 1 else 1.0
        pk, tr = _turning_points(v)
        pk_q = [q[i] for i in pk]
        tr_q = [q[i] for i in tr]
        rows.append({
            "scen": k, "p": float(k.split("_")[0][1:]), "phi": float(k.split("_")[1][1:]),
            "pearson": r, "pearson_p": rp, "spearman_t": rs,
            "pearson_annual": r_ann, "dsign_agree": agree,
            "peak_same": pk == pk_b, "trough_same": tr == tr_b,
            "peak_match": (len(set(pk_q) & set(pk_b_q)) / len(pk_b_q)) if pk_b_q else 1.0,
            "trough_match": (len(set(tr_q) & set(tr_b_q)) / len(tr_b_q)) if tr_b_q else 1.0,
            "peaks": "、".join(pk_q), "troughs": "、".join(tr_q),
            "top5_J": jt[k], "bot5_J": jb[k],
            "SRI_mean": float(v.mean()), "SRI_max": float(v.max()),
            "SRI_min": float(v.min()), "SRI_range": float(v.max() - v.min()),
            "lambda_bar": data[k]["lambda_bar"], "T_conv": data[k]["tconv_bar"],
            "eta2": data[k]["eta2_ind"], "BR0": data[k]["br0_mean"], "BRT": data[k]["brt_mean"],
            "Direct_Loss_Ratio": data[k]["direct_loss_mean"],
            "Total_Loss_Ratio": data[k]["total_loss_mean"],
            "Prop_Added_Loss_Ratio": data[k]["prop_loss_mean"],
        })
    tt = pd.DataFrame(rows)

    # 输出三张核心汇总 CSV（轻量级，供 GitHub 直接查阅）
    tt.round(6).to_csv(tab_dir / "table_52_scenarios.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "kendall_W": [W], "chi2": [chi2_stat], "df": [dfree], "p": [kp],
        "chi2_crit_0.001": [crit], "n_scenario": [n], "n_industry": [n_k],
        "rho_min": [float(off.min())], "rho_mean": [float(off.mean())], "rho_max": [float(off.max())],
    }).round(6).to_csv(tab_dir / "table_52_kendall_W.csv", index=False, encoding="utf-8-sig")
    tt[["scen", "p", "phi", "pearson", "pearson_annual", "peak_match", "trough_match",
        "SRI_mean", "BR0", "BRT", "Direct_Loss_Ratio", "Total_Loss_Ratio", "Prop_Added_Loss_Ratio"
        ]].round(6).to_csv(tab_dir / "table_52_sri_concordance.csv", index=False, encoding="utf-8-sig")

    # 双语出图（图 5-6 ~ 图 5-13）
    for lang in langs:
        ff = set_lang(lang)
        t = TEXT[lang]
        out_dir = scope_dir / ("中文版" if lang == "zh" else "English")

        # 图 5-6：行业位序 Spearman ρ 矩阵
        fig, ax = plt.subplots(figsize=(8.2, 7.4))
        im = ax.imshow(RHO, cmap=CMAP_RISK, vmin=0.90, vmax=1.0, origin="lower")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(keys, rotation=90, fontsize=6.5, family=ff)
        ax.set_yticklabels(keys, fontsize=6.5, family=ff)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8)
        for lb in cb.ax.get_yticklabels():
            lb.set_family(ff)
        ax.set_title((t["rho_t"] + "\n" + t["rho_s"]) % (t["rho_sym"], t["gamma_sym"], gamma_fixed, n),
                     fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 6.5)
        save_fig(fig, out_dir, "图5-6_行业位序秩相关矩阵.png" if lang == "zh" else "Fig5-6_Rank_Correlation_Matrix.png")

        # 图 5-7：肯德尔和谐系数检验
        order = np.argsort(np.median(ranks, axis=1))
        fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9))
        ax = axes[0]
        bp_box = ax.boxplot([ranks[i] for i in order], patch_artist=True, widths=0.6,
                            medianprops=dict(color="#C0392B", linewidth=1.1),
                            flierprops=dict(marker="o", markersize=2.2, markerfacecolor="#555555", markeredgecolor="none"))
        for b in bp_box["boxes"]:
            b.set(facecolor="#D6EAF8", edgecolor="#1F618D", linewidth=0.6, alpha=0.95)
        for w in bp_box["whiskers"] + bp_box["caps"]:
            w.set(color="#7F8C8D", linewidth=0.7)
        ax.invert_yaxis()
        ax.set_xticks(range(1, n_k + 1))
        ax.set_xticklabels([ind_label(ind.index[i], lang) for i in order], rotation=90, fontsize=7, family=ff)
        ax.set_xlabel(t["kw_ax"], fontsize=10, fontweight="bold", family=ff)
        ax.set_ylabel(t["kw_ay"] % n, fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["kw_t1"] % n_k, fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        txt = ("Kendall's W = %.4f\n" % W) + (t["chi_sym"] + " = %.2f, df = %d" % (chi2_stat, dfree)) + ("\np = %.2e" % kp)
        ax.text(0.985, 0.975, txt, transform=ax.transAxes, ha="right", va="top", fontsize=9, family=ff,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#34495E", linewidth=0.7))

        ax = axes[1]
        ax.bar([0], [W], width=0.45, color="#1F618D", edgecolor="black", linewidth=0.6, label=t["kw_obs"])
        ax.axhline(0.90, color="#C0392B", linestyle="--", linewidth=1.3, label=t["kw_thr"] + " (W = 0.90)")
        ax.set_ylim(0, 1.45)
        ax.set_xticks([0]); ax.set_xticklabels(["Kendall's W"], family=ff)
        ax.set_ylabel("Kendall's W", fontsize=10, fontweight="bold", family=ff)
        ax.text(0, W + 0.02, "%.4f" % W, ha="center", fontsize=9.5, family=ff)
        ax2 = ax.twinx()
        ax2.bar([1], [chi2_stat], width=0.45, color="#B9770E", edgecolor="black", linewidth=0.6)
        ax2.axhline(crit, color="#7D3C98", linestyle=":", linewidth=1.3)
        ax2.set_xlim(-0.6, 1.6)
        ax2.set_ylim(0, max(chi2_stat, crit, 1.0) * 1.45)
        ax2.set_ylabel(t["kw_chi"] % dfree, fontsize=10, fontweight="bold", family=ff)
        ax2.tick_params(labelsize=8)
        for lb in ax2.get_yticklabels():
            lb.set_family(ff)
        ax2.text(1, chi2_stat * 1.02, "%.1f" % chi2_stat, ha="center", fontsize=9.5, family=ff)
        ax2.text(1.45, crit, "crit. %.1f" % crit, ha="right", va="bottom", fontsize=8.5, family=ff, color="#7D3C98")
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(t["kw_t2"] % t["chi_sym"], fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        h1, l1 = ax.get_legend_handles_labels()
        ax.legend(h1, l1, prop={"family": ff, "size": 8.5}, loc="upper right", framealpha=0.92)
        fig.tight_layout()
        save_fig(fig, out_dir, "图5-7_肯德尔和谐系数检验.png" if lang == "zh" else "Fig5-7_Kendall_W_Test.png")

        # 图 5-8：Top5/Bottom5 Jaccard 不变性
        fig, ax = plt.subplots(figsize=(11.5, 4.4))
        xs = np.arange(n)
        ax.bar(xs - 0.2, [jt[k] for k in keys], width=0.4, color="#2E86C1", edgecolor="black", linewidth=0.5, label=t["tb_top"])
        ax.bar(xs + 0.2, [jb[k] for k in keys], width=0.4, color="#C0392B", edgecolor="black", linewidth=0.5, label=t["tb_bot"])
        ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1)
        ax.set_xticks(xs); ax.set_xticklabels(keys, rotation=90, fontsize=7, family=ff)
        ax.set_ylim(0, 1.14); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel(t["tb_y"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["tb_t"] + " " + (t["tb_s"] % (bp, t["phi_sym"], bph)), fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        ax.legend(prop={"family": ff, "size": 9}, loc="lower right", ncol=2)
        save_fig(fig, out_dir, "图5-8_头尾行业集合不变性.png" if lang == "zh" else "Fig5-8_TopBottom_Set_Invariance.png")

        # 图 5-9：多情景 SRI 演化轨迹
        fig, ax = plt.subplots(figsize=(9.0, 4.9))
        cmap_v = plt.get_cmap("viridis")
        for k in keys:
            if k == base:
                continue
            p_val = float(k.split("_")[0][1:])
            ax.plot(range(len(q)), sri[k].values, "-", alpha=0.75, linewidth=1.0,
                    color=cmap_v((p_val - P.min()) / (P.max() - P.min() + 1e-12)))
        ax.plot(range(len(q)), sb, "-s", color="black", linewidth=2.4, markersize=4,
                label=t["sri_base"] % (bp, t["phi_sym"], bph))
        ax.set_xticks(range(len(q)))
        ax.set_xticklabels(q, rotation=45, ha="right", fontsize=8, family=ff)
        ax.set_xlabel(t["sri_x"], fontsize=11, fontweight="bold", family=ff)
        ax.set_ylabel(t["sri_y"], fontsize=11, fontweight="bold", family=ff)
        ax.set_title(t["sri_t"] % n + "\n" + (t["sri_s"] % (t["gamma_sym"], gamma_fixed)),
                     fontsize=11, fontweight="bold", family=ff)
        sm = plt.cm.ScalarMappable(cmap=cmap_v, norm=plt.Normalize(P.min(), P.max() + 1e-12))
        cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("p", fontsize=10, family=ff)
        cb.ax.tick_params(labelsize=8)
        style_ax(ax, ff, 8)
        ax.legend(prop={"family": ff, "size": 8}, loc="upper left")
        save_fig(fig, out_dir, "图5-9_多情景SRI演化轨迹.png" if lang == "zh" else "Fig5-9_SRI_Trajectories.png")

        # 图 5-10：单参数扫描 SRI
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
        for ax, side in zip(axes, ["p", "phi"]):
            if side == "p":
                for i, pv in enumerate(P):
                    k = _scen_label(pv, bph)
                    if k in sri.columns:
                        ax.plot(range(len(q)), sri[k].values, "-o", markersize=2.8, linewidth=1.4,
                                color=plt.get_cmap("plasma")(i / max(len(P) - 1, 1)), label="p=%.1f" % pv)
                ax.set_title(t["ss_l"] % (t["phi_sym"], bph), fontsize=11, fontweight="bold", family=ff)
            else:
                for i, phv in enumerate(PH):
                    k = _scen_label(bp, phv)
                    if k in sri.columns:
                        ax.plot(range(len(q)), sri[k].values, "-o", markersize=2.8, linewidth=1.4,
                                color=plt.get_cmap("cividis")(i / max(len(PH) - 1, 1)),
                                label="%s=%.1f" % (t["phi_sym"], phv))
                ax.set_title(t["ss_r"] % (t["phi_sym"], bp), fontsize=11, fontweight="bold", family=ff)
            ax.set_xticks(range(len(q)))
            ax.set_xticklabels(q, rotation=45, ha="right", fontsize=7.5, family=ff)
            ax.set_xlabel(t["sri_x"], fontsize=10, fontweight="bold", family=ff)
            ax.set_ylabel(t["sri_y"], fontsize=10, fontweight="bold", family=ff)
            style_ax(ax, ff, 8)
            ax.legend(prop={"family": ff, "size": 8}, ncol=2)
        save_fig(fig, out_dir, "图5-10_单参数扫描SRI.png" if lang == "zh" else "Fig5-10_SRI_Single_Parameter_Scan.png")

        # 图 5-11：SRI 时序相关性
        fig, ax = plt.subplots(figsize=(11.5, 4.4))
        xs = np.arange(n)
        ax.bar(xs - 0.2, tt["pearson"].values, width=0.4, color="#1F618D", edgecolor="black", linewidth=0.5, label=t["con_1"])
        ax.bar(xs + 0.2, tt["pearson_annual"].values, width=0.4, color="#7FB3D5", edgecolor="black", linewidth=0.5, label=t["con_2"])
        ax.axhline(0.95, color="#C0392B", linestyle="--", linewidth=1.2, label=t["ref"])
        ax.set_xticks(xs); ax.set_xticklabels(tt["scen"], rotation=90, fontsize=7, family=ff)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(t["con_y"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["con_t"], fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        ax.legend(prop={"family": ff, "size": 8}, loc="lower left", ncol=3)
        save_fig(fig, out_dir, "图5-11_SRI时序相关性.png" if lang == "zh" else "Fig5-11_SRI_Concordance.png")

        # 图 5-12：拐点匹配检验
        fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9))
        ax = axes[0]
        for k in tt["scen"]:
            if k != base:
                ax.plot(range(len(q)), sri[k].values, "-", color="#95A5A6", alpha=0.55, linewidth=0.9)
        ax.plot(range(len(q)), sb, "-s", color="black", linewidth=2.4, markersize=4, label=t["tm_base"])
        for i in pk_b:
            ax.axvline(i, color="#1E8449", linestyle="--", linewidth=1.3, label=t["tm_pk"] if i == pk_b[0] else None)
        for i in tr_b:
            ax.axvline(i, color="#D68910", linestyle=":", linewidth=1.3, label=t["tm_tr"] if i == tr_b[0] else None)
        ax.set_xticks(range(len(q)))
        ax.set_xticklabels(q, rotation=45, ha="right", fontsize=8, family=ff)
        ax.set_xlabel(t["tm_x"], fontsize=10, fontweight="bold", family=ff)
        ax.set_ylabel(t["tm_y"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["tm_t1"], fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        ax.legend(prop={"family": ff, "size": 8}, loc="upper left")

        ax = axes[1]
        xs = np.arange(n)
        ax.bar(xs - 0.2, tt["peak_match"].values, width=0.4, color="#1E8449", edgecolor="black", linewidth=0.5, label=t["tm_p2"])
        ax.bar(xs + 0.2, tt["trough_match"].values, width=0.4, color="#D68910", edgecolor="black", linewidth=0.5, label=t["tm_t2b"])
        ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.1, label=t["tm_ref"])
        ax.set_xticks(xs); ax.set_xticklabels(tt["scen"], rotation=90, fontsize=7, family=ff)
        ax.set_ylim(0, 1.16); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(t["tm_sx"] % t["phi_sym"], fontsize=10, fontweight="bold", family=ff)
        ax.set_ylabel(t["tm_y2"], fontsize=10, fontweight="bold", family=ff)
        ax.set_title(t["tm_t2"], fontsize=11, fontweight="bold", family=ff)
        style_ax(ax, ff, 8)
        ax.legend(prop={"family": ff, "size": 8}, loc="lower left", ncol=3)
        save_fig(fig, out_dir, "图5-12_拐点匹配检验.png" if lang == "zh" else "Fig5-12_Turning_Point_Concordance.png")

        # 图 5-13：振幅响应面
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
        for ax, col, name in zip(axes, ["SRI_mean", "BRT"], [t["surf1"], t["surf2"]]):
            M = np.array([[tt.loc[tt["scen"] == _scen_label(pv, phv), col].iloc[0] for phv in PH] for pv in P])
            im = ax.imshow(M, cmap=CMAP_RISK, origin="lower", aspect="auto")
            ax.set_xticks(range(len(PH))); ax.set_xticklabels(["%.1f" % x for x in PH])
            ax.set_yticks(range(len(P))); ax.set_yticklabels(["%.1f" % x for x in P])
            span_m = float(M.max() - M.min())
            thr = float(M.min()) + 0.65 * span_m if span_m > 0 else float(M.max()) + 1.0
            for i in range(len(P)):
                for j in range(len(PH)):
                    ax.text(j, i, "%.4f" % M[i, j], ha="center", va="center", fontsize=7.5,
                            family=ff, color="white" if M[i, j] > thr else "black")
            ax.set_xlabel(t["phi_sym"], fontsize=11, fontweight="bold", family=ff)
            ax.set_ylabel("p", fontsize=11, fontweight="bold", family=ff)
            ax.set_title(name, fontsize=10.5, fontweight="bold", family=ff)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=8)
            style_ax(ax, ff, 8)
        fig.suptitle(t["surf_t"] % (t["phi_sym"], t["gamma_sym"], gamma_fixed), fontsize=12, fontweight="bold", family=ff)
        fig.tight_layout()
        save_fig(fig, out_dir, "图5-13_振幅响应面.png" if lang == "zh" else "Fig5-13_Amplitude_Response_Surface.png")


# ============================ 主流程 ============================
def main() -> None:
    parser = argparse.ArgumentParser(description="V2.1d 第五章标准敏感性分析与双语出图")
    parser.add_argument("--config", default="02_实验配置/v2_1d_chapter5_sensitivity.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--part", default="all", choices=["all", "51", "52"])
    parser.add_argument("--lang", default="both", choices=["both", "zh", "en"])
    parser.add_argument("--inds", default=None, help="可选：逗号分隔行业名用于快速冒烟测试")
    parser.add_argument("--gammas", default=None, help="可选：覆盖 part51_gamma_list")
    parser.add_argument("--out-dir", default="00_最新产出与图表总汇/00_最新_V2.1d_第五章标准敏感性分析")
    parser.add_argument("--from-cache", action="store_true", help="直接从 All31_含金融/cache 读取面板缓存重新出表出图（零仿真）")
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
    base_params = dict(cfg["base_params"])
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]

    all_inds = discover_industries(raw_root)
    if args.inds:
        req = [x.strip().rstrip("I") for x in args.inds.split(",") if x.strip()]
        inds = [x for x in req if x in all_inds]
    else:
        inds = all_inds

    out_root = proj / args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / cfg_path.name).write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    commit = get_git_commit(str(proj))
    print("=" * 72)
    print(f"V2.1d 第五章标准敏感性分析 | commit={commit} | part={args.part} | workers={workers}")
    print(f"行业数={len(inds)} | 季度数={len(quarters)} | 输出目录={out_root}")
    print("=" * 72)

    df_51_all = pd.DataFrame()
    df_52_all = pd.DataFrame()

    if args.part in ("all", "51"):
        if args.from_cache:
            c51 = out_root / "All31_含金融/cache/panel_part51_gamma.csv"
            if not c51.exists():
                raise FileNotFoundError(f"未找到 5.1 缓存文件: {c51}")
            df_51_all = pd.read_csv(c51)
            print(f"[5.1] 从缓存读取 {len(df_51_all)} 条记录，重新出表出图...")
        else:
            gamma_list = [float(x) for x in args.gammas.split(",")] if args.gammas else [float(x) for x in cfg["part51_gamma_list"]]
            print(f"[5.1] 扫描 γ ({len(gamma_list)} 档): {gamma_list[0]}..{gamma_list[-1]}")
            tasks_51 = [(raw_root, ind, q, gamma_list, base_params, strip_mode) for ind in inds for q in quarters]
            if workers > 1 and len(tasks_51) > 4:
                with Pool(workers) as pool:
                    nested = pool.map(_worker_part51, tasks_51)
            else:
                nested = [_worker_part51(t) for t in tasks_51]
            df_51_all = pd.DataFrame([r for chunk in nested for r in chunk])
            print(f"[5.1] 仿真完成，累计 {len(df_51_all)} 条记录，开始出表出图...")
        run_part51_report(df_51_all[~df_51_all["Industry"].isin(excluded)].copy(), out_root / "Main29_不含金融", langs)
        run_part51_report(df_51_all.copy(), out_root / "All31_含金融", langs)

    if args.part in ("all", "52"):
        g_fixed = float(cfg["part52_gamma"])
        p_list = [float(x) for x in cfg["part52_p_list"]]
        phi_list = [float(x) for x in cfg["part52_phi_list"]]
        base_pair = tuple(float(x) for x in cfg["part52_base"])
        if args.from_cache:
            c52 = out_root / "All31_含金融/cache/panel_part52_pphi.csv"
            if not c52.exists():
                raise FileNotFoundError(f"未找到 5.2 缓存文件: {c52}")
            df_52_all = pd.read_csv(c52)
            print(f"[5.2] 从缓存读取 {len(df_52_all)} 条记录，重新出表出图...")
        else:
            print(f"[5.2] 扫描 γ={g_fixed}, p×φ = {len(p_list)}×{len(phi_list)} = {len(p_list)*len(phi_list)} 组...")
            tasks_52 = [(raw_root, ind, q, g_fixed, p_list, phi_list, base_params, strip_mode) for ind in inds for q in quarters]
            if workers > 1 and len(tasks_52) > 4:
                with Pool(workers) as pool:
                    nested = pool.map(_worker_part52, tasks_52)
            else:
                nested = [_worker_part52(t) for t in tasks_52]
            df_52_all = pd.DataFrame([r for chunk in nested for r in chunk])
            print(f"[5.2] 仿真完成，累计 {len(df_52_all)} 条记录，开始结构/趋势检验与双语出图...")
        run_part52_report(df_52_all[~df_52_all["Industry"].isin(excluded)].copy(),
                          out_root / "Main29_不含金融", g_fixed, p_list, phi_list, base_pair, langs)
        run_part52_report(df_52_all.copy(),
                          out_root / "All31_含金融", g_fixed, p_list, phi_list, base_pair, langs)

    if not args.from_cache:
        # 写入 README.md 目录索引（仅在全量运行生成时更新默认模板；--from-cache 保留手工维护版 README）
        readme = f"""# V2.1d 第五章标准敏感性分析汇总（1:1 复刻原第五章方案）

- **基准模型**：`V2.1d`（净资产缓冲、毛利率 V2、稀疏骨干网、全下游按权下传、同步更新、双重早停）
- **复现命令**：`python 01_核心代码/run_chapter5_sensitivity_v2.py --workers 8`
- **运行记录**：`commit={commit}`，总耗时 `{time.time() - t0:.1f}s`
- **双口径目录**：`Main29_不含金融/`（29 个实体主样本）与 `All31_含金融/`（31 全行业对照），每套内均含 `论文定稿6图/`、`中文版/`、`English/`、`表格/`。

## 图表目录（共 14 张图 + 4 张汇总表）
1. **5.1 外部冲击强度 γ 扫描演化（图 5-1 ~ 图 5-5b，不含写死相态名称与底色）**
   - `图5-1_γ扫描演化总览.png`（`λ̄ / T̄conv / η² / BR0 & BRT` 2×2 总览）
   - `图5-2_次生条件穿透率.png`、`图5-3_稳态收敛步长.png`、`图5-4_行业结构区分度.png`
   - `图5-5_初始与期末破产率.png`、`图5-5b_三类损失率随γ演化.png`
   - 汇总表：`table_51_gamma_phases.csv`（含 `Direct_Loss_Ratio / Total_Loss_Ratio / Prop_Added_Loss_Ratio`）
2. **5.2 传导参数 p × φ 敏感性（图 5-6 ~ 图 5-13）**
   - `图5-6_行业位序秩相关矩阵.png`、`图5-7_肯德尔和谐系数检验.png`、`图5-8_头尾行业集合不变性.png`
   - `图5-9_多情景SRI演化轨迹.png`、`图5-10_单参数扫描SRI.png`、`图5-11_SRI时序相关性.png`
   - `图5-12_拐点匹配检验.png`、`图5-13_振幅响应面.png`
   - 汇总表：`table_52_scenarios.csv`、`table_52_kendall_W.csv`、`table_52_sri_concordance.csv`
"""
        (out_root / "README.md").write_text(readme, encoding="utf-8")
    print(f"\n[OK] 全部第五章标准敏感性分析产出已保存至: {out_root} (总耗时 {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
