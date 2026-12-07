# -*- coding: utf-8 -*-
"""
plot_cash_and_diaga.py —— 为 V2.1d 现金缓冲稳健性对照 & 诊断 A 补齐全部图表
================================================================================
读取已跑完的 CSV 结果（零重复仿真），产出：
  1) 00_最新产出与图表总汇/00_最新_V2.1d_现金缓冲稳健性对照/:
     - figs_ma4/ & figs_raw_19q/（调用 plotting.generate_standard_5figs 生成标准五图）
     - Fig_Cash_vs_Equity_Overall_Comparison__V2.1d_Main29_g0.25.png
     - Fig_Cash_Buffer_Secondary_Industries__V2.1d_Main29_g0.25.png
     - Fig_Cash_Buffer_dBR_Heatmap__V2.1d_Main29_g0.25.png
     - Fig_Cash_vs_Equity_SRI_Evolution__V2.1d_Main29_g0.25.png
  2) 00_最新产出与图表总汇/02_20261129_诊断A_冲击与缓冲尺度/:
     - Fig_DiagA_2_Three_Buffers_Scale__V2.1d_Main29_g0.25.png
     - Fig_DiagA_2_Four_Force_Sources__V2.1d_Main29_g0.25.png

用法：
  python 01_核心代码/plot_cash_and_diaga.py
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plotting import generate_standard_5figs

DPI = 300
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "Times New Roman"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = Path(__file__).resolve().parent.parent
OUT_ROOT = PROJ / "00_最新产出与图表总汇"
CASH_DIR = OUT_ROOT / "00_最新_V2.1d_现金缓冲稳健性对照"
EQ_DIR = OUT_ROOT / "06_20261123_V2.1d_全下游按权下传"
DIAGA_DIR = OUT_ROOT / "02_20261129_诊断A_冲击与缓冲尺度"


def plot_cash_overall_comparison(overall_df: pd.DataFrame, out_path: Path) -> None:
    """绘制现金缓冲 vs 权益基线全样本核心指标成对对照图。"""
    cash = overall_df.iloc[0]
    eq = overall_df.iloc[1]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.7, 1.0]})

    # 左图：比率指标 (%)
    metrics = [
        ("初始破产率\nBR0 (%)", "BR0_mean"),
        ("最终破产率\nBRT (%)", "BRT_mean"),
        ("传染增量\ndBR (%)", "dBR_mean"),
        ("传染穿透率\nlambda (%)", "lambda_mean"),
        ("直接损失率\nDirect (%)", "Direct_Loss_Ratio"),
        ("总损失率\nTotal (%)", "Total_Loss_Ratio"),
        ("传播新增损失率\nProp_Added (%)", "Prop_Added_Loss_Ratio"),
    ]
    labels = [m[0] for m in metrics]
    cash_vals = [float(cash[m[1]]) * 100.0 for m in metrics]
    eq_vals = [float(eq[m[1]]) * 100.0 for m in metrics]

    x = np.arange(len(metrics)) * 1.25
    w = 0.40
    ax = axes[0]
    b1 = ax.bar(x - w / 2, eq_vals, width=w, color="#4C78A8", label="V2.1d 权益基线 (C0=所有者权益)")
    b2 = ax.bar(x + w / 2, cash_vals, width=w, color="#E45756", label="V2.1d 现金缓冲 (C0=货币资金)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.6, color="#2C4A6B")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9E2A2B")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("全样本均值 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(a) 破产率与三类损失率成对对照 (29实体行业×539窗)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylim(0, max(max(cash_vals), max(eq_vals)) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)

    # 右图：计数/代数指标
    ax2 = axes[1]
    cnt_metrics = [
        ("ΔBR > 0\n窗口数", int(eq["Windows_dBR_gt0"]), int(cash["Windows_dBR_gt0"])),
        ("次生破产\n总家次", int(eq["Total_Secondary_Firms"]), int(cash["Total_Secondary_Firms"])),
        ("最大传染\n代数", int(eq["Max_Prop_Gen_max"]), int(cash["Max_Prop_Gen_max"])),
    ]
    x2 = np.arange(len(cnt_metrics))
    b3 = ax2.bar(x2 - w / 2, [m[1] for m in cnt_metrics], width=w, color="#4C78A8", label="权益基线")
    b4 = ax2.bar(x2 + w / 2, [m[2] for m in cnt_metrics], width=w, color="#E45756", label="现金缓冲")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=9.5, color="#2C4A6B")
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#9E2A2B")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in cnt_metrics], fontsize=9.5)
    ax2.set_ylabel("计数 / 代数", fontsize=11, fontweight="bold")
    ax2.set_title("(b) 次生违约释放规模与级联深度", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylim(0, max([m[2] for m in cnt_metrics]) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)

    fig.suptitle("V2.1d 现金缓冲 (C0=货币资金) vs 所有者权益基线全样本对照 (γ=0.25, 不含金融)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_cash_secondary_industries(panel_df: pd.DataFrame, ind_df: pd.DataFrame, out_path: Path) -> None:
    """绘制发生次生破产的 9 个实体行业明细图。"""
    sec_sum = panel_df.groupby("Industry", as_index=False)["N_secondary"].sum()
    m = ind_df.merge(sec_sum, on="Industry")
    pos = m[m["Windows_with_dBR_gt0"] > 0].sort_values(["N_secondary", "dBR_mean"], ascending=[True, True]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    y = np.arange(len(pos))

    # 左图：次生破产总家次 + 发生传染窗口数
    ax = axes[0]
    bars = ax.barh(y, pos["N_secondary"], color="#E45756", alpha=0.9, height=0.62, label="次生破产总家次")
    for idx, row in pos.iterrows():
        ax.text(
            row["N_secondary"] + 0.35, idx,
            f"{int(row['N_secondary'])} 家次 ({int(row['Windows_with_dBR_gt0'])}/19 窗)",
            va="center", ha="left", fontsize=9.5, fontweight="bold", color="#333333"
        )
    ax.set_yticks(y)
    ax.set_yticklabels(pos["Industry"], fontsize=10.5, fontweight="bold")
    ax.set_xlabel("次生破产累计家次 (括号内为 ΔBR > 0 窗口数)", fontsize=10.5, fontweight="bold")
    ax.set_title("(a) 9 个发生次生破产的实体行业规模", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, pos["N_secondary"].max() * 1.48)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # 右图：传染穿透率 λ_mean 与传播新增损失率 Prop_Added_Loss_Ratio (%)
    ax2 = axes[1]
    h = 0.35
    b_lam = ax2.barh(y + h / 2, pos["lambda_mean"] * 100.0, height=h, color="#F58518", label="平均穿透率 λ (%)")
    b_loss = ax2.barh(y - h / 2, pos["Prop_Added_Loss_Ratio"] * 100.0, height=h, color="#54A24B", label="传播新增损失率 (%)")
    for bar in b_lam:
        w = bar.get_width()
        ax2.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=8.5, color="#A85506")
    for bar in b_loss:
        w = bar.get_width()
        ax2.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", ha="left", fontsize=8.5, color="#2D6A2E")

    ax2.set_xlabel("19 季度均值 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) 平均穿透率 λ 与传播新增损失率对照", fontsize=11.5, fontweight="bold", pad=10)
    max_r = max((pos["lambda_mean"] * 100.0).max(), (pos["Prop_Added_Loss_Ratio"] * 100.0).max())
    ax2.set_xlim(0, max_r * 1.25)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9.5, frameon=True)

    fig.suptitle("V2.1d 现金缓冲口径下发生次生破产的 9 个实体行业明细 (2021Q1–2025Q3)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_cash_dbr_heatmap(panel_df: pd.DataFrame, ind_df: pd.DataFrame, out_path: Path) -> None:
    """绘制 9 个活跃行业的行业×季度 ΔBR 热力图，标出 24 个正传染窗口。"""
    active_inds = (
        ind_df[ind_df["Windows_with_dBR_gt0"] > 0]
        .sort_values("dBR_mean", ascending=False)["Industry"]
        .tolist()
    )
    sub = panel_df[panel_df["Industry"].isin(active_inds)].copy()
    piv = sub.pivot(index="Industry", columns="Quarter", values="dBR") * 100.0
    piv = piv.reindex(active_inds)
    piv = piv.reindex(sorted(piv.columns), axis=1)

    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    data = piv.values.astype(float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#EEEEEE")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=max(5.0, float(np.nanpercentile(data[data > 0], 95))))

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("传染破产增量 ΔBR (%)", fontsize=10.5, fontweight="bold")

    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels([q.upper() for q in piv.columns], rotation=45, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=10.5, fontweight="bold")

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "/", ha="center", va="center", fontsize=8.5, color="#888888")
            elif v <= 0.0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8, color="#BBBBBB")
            else:
                txt_color = "white" if v >= 4.0 else "#111111"
                ax.text(j, i, f"{v:.2f}%", ha="center", va="center", fontsize=8, fontweight="bold", color=txt_color)

    ax.set_title("V2.1d 现金缓冲口径传染破产增量 ΔBR 行业×季度热力图 (9 个活跃行业, 共 24 个正传染窗)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_cash_vs_eq_sri(sri_cash: pd.DataFrame, out_path: Path) -> None:
    """绘制现金缓冲 vs 权益基线 SRI_raw_19q 与 SRI_ma4_16q 时序对比图。"""
    eq_raw = pd.read_csv(EQ_DIR / "figs_raw_19q" / "sri_index.csv").rename(columns={"SRI": "SRI_raw_eq"})
    eq_ma4 = pd.read_csv(EQ_DIR / "figs_ma4" / "sri_index.csv").rename(columns={"SRI": "SRI_ma4_eq"})
    m = sri_cash.merge(eq_raw, on="Quarter", how="left").merge(eq_ma4, on="Quarter", how="left")
    m = m.sort_values("Quarter").reset_index(drop=True)

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 8.0), sharex=True)
    x = np.arange(len(m))
    q_labels = [q.upper() for q in m["Quarter"]]

    # 上图：SRI_raw_19q
    ax = axes[0]
    r_raw = m[["SRI_raw_19q", "SRI_raw_eq"]].dropna()
    p_raw = r_raw["SRI_raw_19q"].corr(r_raw["SRI_raw_eq"], method="pearson")
    s_raw = r_raw["SRI_raw_19q"].corr(r_raw["SRI_raw_eq"], method="spearman")
    ax.plot(x, m["SRI_raw_eq"], "-o", color="#4C78A8", linewidth=2.0, markersize=6, label="V2.1d 权益基线 (SRI_raw_19q)")
    ax.plot(x, m["SRI_raw_19q"], "--s", color="#E45756", linewidth=2.0, markersize=6, label="V2.1d 现金缓冲 (SRI_raw_19q)")
    ax.set_ylabel("SRI (单季原始值)", fontsize=11, fontweight="bold")
    ax.set_title(f"(a) 单季原始系统性风险指数 SRI_raw_19q (Pearson r = {p_raw:.4f}, Spearman ρ = {s_raw:.4f})", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)

    # 下图：SRI_ma4_16q
    ax2 = axes[1]
    r_ma4 = m[["SRI_ma4_16q", "SRI_ma4_eq"]].dropna()
    p_ma4 = r_ma4["SRI_ma4_16q"].corr(r_ma4["SRI_ma4_eq"], method="pearson")
    s_ma4 = r_ma4["SRI_ma4_16q"].corr(r_ma4["SRI_ma4_eq"], method="spearman")
    ax2.plot(x, m["SRI_ma4_eq"], "-o", color="#4C78A8", linewidth=2.0, markersize=6, label="V2.1d 权益基线 (SRI_ma4_16q)")
    ax2.plot(x, m["SRI_ma4_16q"], "--s", color="#E45756", linewidth=2.0, markersize=6, label="V2.1d 现金缓冲 (SRI_ma4_16q)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_labels, rotation=45, ha="right", fontsize=10)
    ax2.set_xlabel("季度 (2021Q1–2025Q3)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("SRI (MA4 滚动均值)", fontsize=11, fontweight="bold")
    ax2.set_title(f"(b) 4 季度滚动平均系统性风险指数 SRI_ma4_16q (Pearson r = {p_ma4:.4f}, Spearman ρ = {s_ma4:.4f})", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)

    fig.suptitle("V2.1d 现金缓冲 vs 权益基线系统性风险指数 (SRI) 时序对比 (29 实体行业)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_diaga_three_buffers(da2: pd.DataFrame, out_path: Path) -> None:
    """绘制诊断 A 表 A.2：三类缓冲口径 r_i 尺度对比与 r_i >= 1 达标家次对比。"""
    sub = da2.sort_values("r_cash_max", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 9.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # 左图：三类缓冲 r_i 最大值 (对数横轴)
    ax = axes[0]
    ax.scatter(sub["r_eq_max"], y, marker="o", s=45, color="#4C78A8", label="所有者权益 max(r_i) [全样本最大 0.58]", zorder=4)
    ax.scatter(sub["r_cash_max"], y, marker="s", s=45, color="#E45756", label="货币资金 max(r_i) [46 家次 ≥ 1]", zorder=5)
    ax.scatter(sub["r_nwc_max"], y, marker="^", s=50, color="#54A24B", label="正营运资本 NWC max(r_i) [61 家次 ≥ 1]", zorder=3)
    ax.axvline(1.0, color="#B22222", linestyle="--", linewidth=1.6, label="破产临界阈值 r_i = 1")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["Industry"], fontsize=9.5)
    ax.set_xlabel("冲击缓冲比最大值 max(r_i = ΣF_i / C_i(0)) [对数坐标]", fontsize=10.5, fontweight="bold")
    ax.set_title("(a) 各行业受冲击企业最大冲击缓冲比 max(r_i)", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    # 右图：r_i >= 1 达标企业-季度数 (N_cash_ge_1 vs N_nwc_ge_1，权益全为 0)
    ax2 = axes[1]
    h = 0.36
    b1 = ax2.barh(y + h / 2, sub["N_cash_ge_1"], height=h, color="#E45756", label="货币资金 r_i ≥ 1 家次 (合计 46)")
    b2 = ax2.barh(y - h / 2, sub["N_nwc_ge_1"], height=h, color="#54A24B", label="正 NWC r_i ≥ 1 家次 (合计 61)")
    for idx, row in sub.iterrows():
        c_val = int(row["N_cash_ge_1"])
        n_val = int(row["N_nwc_ge_1"])
        if c_val > 0:
            ax2.text(c_val + 0.3, idx + h / 2, str(c_val), va="center", ha="left", fontsize=8.5, color="#9E2A2B", fontweight="bold")
        if n_val > 0:
            ax2.text(n_val + 0.3, idx - h / 2, str(n_val), va="center", ha="left", fontsize=8.5, color="#2D6A2E", fontweight="bold")

    ax2.set_xlabel("触发次生破产阈值 (r_i ≥ 1) 的企业-季度数", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) 各行业 r_i ≥ 1 达标家次 (权益口径全为 0)", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, max(sub["N_cash_ge_1"].max(), sub["N_nwc_ge_1"].max()) * 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=9, frameon=True)

    fig.suptitle("诊断 A 表 A.2：三类缓冲口径下供应链冲击尺度与破产阈值对比 (V2.1d, γ=0.25, 29 实体行业)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_diaga_four_sources(da2: pd.DataFrame, out_path: Path) -> None:
    """绘制诊断 A 表 A.2：29 实体行业累计受力四来源占比堆叠图。"""
    sub = da2.sort_values("Share_Sec_pct", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub))

    s1a = sub["Share_1a_pct"].values
    s1b = sub["Share_1b_pct"].values
    spass = sub["Share_Pass_pct"].values
    ssec = sub["Share_Sec_pct"].values

    fig, ax = plt.subplots(figsize=(12.5, 9.2))
    ax.barh(y, s1a, color="#4C78A8", height=0.72, label="公式 1a：供应商破产→客户 (均 33.02%)")
    ax.barh(y, s1b, left=s1a, color="#F58518", height=0.72, label="公式 1b：客户破产→供应商 (均 35.14%)")
    ax.barh(y, spass, left=s1a + s1b, color="#54A24B", height=0.72, label="健康节点按权下传 (均 23.43%)")
    ax.barh(y, ssec, left=s1a + s1b + spass, color="#E45756", height=0.72, label="二次影响几何衰减 (均 8.41%)")

    for idx in range(len(sub)):
        ax.text(s1a[idx] / 2, idx, f"{s1a[idx]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")
        ax.text(s1a[idx] + s1b[idx] / 2, idx, f"{s1b[idx]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")
        if spass[idx] >= 8.0:
            ax.text(s1a[idx] + s1b[idx] + spass[idx] / 2, idx, f"{spass[idx]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")
        if ssec[idx] >= 6.0:
            ax.text(s1a[idx] + s1b[idx] + spass[idx] + ssec[idx] / 2, idx, f"{ssec[idx]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(sub["Industry"], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("累计社会力占比 (%)", fontsize=11, fontweight="bold")
    ax.set_title("诊断 A 表 A.2：29 实体行业累计受力四来源分解占比 (V2.1d, γ=0.25)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("[1/2] 为 00_最新_V2.1d_现金缓冲稳健性对照 生成标准五图(MA4+19Q)与 4 张专项对照图...")
    panel_paired = pd.read_csv(CASH_DIR / "panel_paired.csv")
    overall_df = pd.read_csv(CASH_DIR / "overall_summary.csv")
    ind_df = pd.read_csv(CASH_DIR / "industry_summary.csv")
    sri_cash = pd.read_csv(CASH_DIR / "sri_index.csv")

    generate_standard_5figs(panel_paired, str(CASH_DIR), note_prefix="V2.1d Cash Buffer (Main29)")
    plot_cash_overall_comparison(overall_df, CASH_DIR / "Fig_Cash_vs_Equity_Overall_Comparison__V2.1d_Main29_g0.25.png")
    plot_cash_secondary_industries(panel_paired, ind_df, CASH_DIR / "Fig_Cash_Buffer_Secondary_Industries__V2.1d_Main29_g0.25.png")
    plot_cash_dbr_heatmap(panel_paired, ind_df, CASH_DIR / "Fig_Cash_Buffer_dBR_Heatmap__V2.1d_Main29_g0.25.png")
    plot_cash_vs_eq_sri(sri_cash, CASH_DIR / "Fig_Cash_vs_Equity_SRI_Evolution__V2.1d_Main29_g0.25.png")

    print("[2/2] 为 02_20261129_诊断A_冲击与缓冲尺度 生成 2 张三类缓冲与四来源图...")
    da2 = pd.read_csv(DIAGA_DIR / "DiagA_2_shock_to_buffer_by_industry.csv")
    plot_diaga_three_buffers(da2, DIAGA_DIR / "Fig_DiagA_2_Three_Buffers_Scale__V2.1d_Main29_g0.25.png")
    plot_diaga_four_sources(da2, DIAGA_DIR / "Fig_DiagA_2_Four_Force_Sources__V2.1d_Main29_g0.25.png")

    print("[DONE] 全部图表生成完毕。")


if __name__ == "__main__":
    main()
