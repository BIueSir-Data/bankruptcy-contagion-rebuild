# -*- coding: utf-8 -*-
"""
plot_ch5_paper_6figs.py —— 严格复刻论文第五章定稿 6 张图（Fig 5-1 ~ Fig 5-6，零重复仿真）
================================================================================
直接读取已计算完成的第五章灵敏度表：
  - {scope}/表格/table_51_gamma_phases.csv  -> Fig 5-1, Fig 5-2, Fig 5-3（2D 折线带数值标注）
  - {scope}/表格/table_52_scenarios.csv     -> Fig 5-4, Fig 5-5, Fig 5-6（3D 响应散点图）

分别输出至 `Main29_不含金融/论文定稿6图/` 与 `All31_含金融/论文定稿6图/`。

用法：
    python 01_核心代码/plot_ch5_paper_6figs.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DPI = 300
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["font.sans-serif"] = ["Times New Roman", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def _format_gamma_label(g: float) -> str:
    return f"{g:g}"


def plot_2d_gamma_series(
    df: pd.DataFrame,
    col: str,
    color: str,
    ylabel: str,
    title: str,
    out_path: Path,
    fmt: str = "{:.4f}",
    int_yticks: bool = False,
) -> None:
    df = df.sort_values("gamma").reset_index(drop=True)
    x_idx = np.arange(len(df))
    y = df[col].values.astype(float)
    labels = [_format_gamma_label(g) for g in df["gamma"].values]

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.plot(
        x_idx, y, "-s",
        color=color, linewidth=2.0, markersize=7,
        markerfacecolor=color, markeredgecolor=color,
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11, family="Times New Roman")
    ax.set_xlabel("Initial Shock Percentile (gamma)", fontsize=13, fontweight="bold", family="Times New Roman")
    ax.set_ylabel(ylabel, fontsize=13, fontweight="bold", family="Times New Roman")
    ax.set_title(title, fontsize=15, fontweight="bold", family="Times New Roman", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)

    y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
    span = y_max - y_min
    if int_yticks:
        if span <= 0:
            base = round(y_min)
            ax.set_ylim(base - 0.3, base + 1.2)
            ax.set_yticks([base, base + 1])
            y_off = 0.05
        else:
            lo = int(np.floor(y_min))
            hi = int(np.ceil(y_max))
            ax.set_ylim(lo - 0.15 * max(span, 1.0), hi + 0.18 * max(span, 1.0))
            ax.set_yticks(list(range(lo, hi + 1)))
            y_off = span * 0.03
    else:
        if span <= 0:
            pad = max(abs(y_min) * 0.1, 0.05)
            ax.set_ylim(y_min - pad, y_max + pad)
            y_off = pad * 0.15
        else:
            ax.set_ylim(y_min - span * 0.08, y_max + span * 0.14)
            y_off = span * 0.025

    for xi, yi in zip(x_idx, y):
        if np.isfinite(yi):
            ax.text(
                xi, yi + y_off, fmt.format(yi),
                ha="center", va="bottom", fontsize=9.5, family="Times New Roman",
            )

    ax.tick_params(labelsize=11)
    for lb in ax.get_yticklabels():
        lb.set_family("Times New Roman")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_3d_p_phi(
    df: pd.DataFrame,
    z_col: str,
    cbar_label: str,
    out_path: Path,
) -> None:
    p_vals = df["p"].values.astype(float)
    phi_vals = df["phi"].values.astype(float)
    z_vals = df[z_col].values.astype(float)

    z_min, z_max = float(np.nanmin(z_vals)), float(np.nanmax(z_vals))
    span = z_max - z_min
    if span < 1e-12:
        pad = max(abs(z_min) * 0.05, 1e-4)
        norm = Normalize(vmin=z_min - pad, vmax=z_max + pad)
    else:
        norm = Normalize(vmin=z_min, vmax=z_max)

    fig = plt.figure(figsize=(9.6, 7.6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        p_vals, phi_vals, z_vals,
        c=z_vals, cmap="coolwarm", norm=norm,
        s=75, edgecolors="black", linewidths=0.8, alpha=0.95, depthshade=False,
    )

    ax.set_xlabel("Secondary Contagion Probability ($p$)", fontsize=11, labelpad=10, family="Times New Roman")
    ax.set_ylabel(r"Inter-period Decay Coefficient ($\phi$)", fontsize=11, labelpad=10, family="Times New Roman")
    ax.set_zlabel("", fontsize=10)
    if span < 1e-12:
        pad = max(abs(z_min) * 0.1, 0.05)
        ax.set_zlim(z_min - pad, z_max + pad)

    p_ticks = sorted(np.unique(p_vals))
    phi_ticks = sorted(np.unique(phi_vals))
    ax.set_xticks(p_ticks)
    ax.set_yticks(phi_ticks)
    ax.invert_yaxis()
    ax.view_init(elev=24, azim=-52)
    ax.tick_params(labelsize=9.5)
    for lb in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        lb.set_family("Times New Roman")

    fig.suptitle("3D Parameter Sensitivity Analysis over (p, phi)", fontsize=14, fontweight="bold", family="Times New Roman", y=0.95)
    cb = fig.colorbar(sc, ax=ax, shrink=0.58, aspect=14, pad=0.08)
    cb.set_label(cbar_label, fontsize=11, family="Times New Roman", labelpad=10)
    cb.ax.tick_params(labelsize=9.5)
    for lb in cb.ax.get_yticklabels():
        lb.set_family("Times New Roman")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render_scope(scope_dir: Path) -> int:
    t51_path = scope_dir / "表格" / "table_51_gamma_phases.csv"
    t52_path = scope_dir / "表格" / "table_52_scenarios.csv"
    if not t51_path.exists() or not t52_path.exists():
        raise FileNotFoundError(f"缺少第五章表格文件: {t51_path} 或 {t52_path}")

    df51 = pd.read_csv(t51_path)
    df52 = pd.read_csv(t52_path)
    out_dir = scope_dir / "论文定稿6图"

    plot_2d_gamma_series(
        df51, "lambda_bar", "#E74C3C",
        "lambda_bar", "Secondary Conditional Penetration Rate",
        out_dir / "Fig5-1_Secondary_Conditional_Penetration_Rate.png",
        fmt="{:.4f}", int_yticks=False,
    )
    plot_2d_gamma_series(
        df51, "tconv_bar", "#F39C12",
        "T_conv", "Steady-state Convergence Steps",
        out_dir / "Fig5-2_Steady_State_Convergence_Steps.png",
        fmt="{:.0f}", int_yticks=True,
    )
    plot_2d_gamma_series(
        df51, "eta2_ind", "#27AE60",
        "eta2_industry", "Industry Discrimination Ratio",
        out_dir / "Fig5-3_Industry_Discrimination_Ratio.png",
        fmt="{:.4f}", int_yticks=False,
    )

    plot_3d_p_phi(
        df52, "lambda_bar",
        r"Secondary Conditional Penetration Rate ($\bar{\lambda}$)",
        out_dir / "Fig5-4_3D_Sensitivity_Lambda.png",
    )
    plot_3d_p_phi(
        df52, "T_conv",
        r"Convergence Steps ($\bar{T}_{conv}$)",
        out_dir / "Fig5-5_3D_Sensitivity_Tconv.png",
    )
    plot_3d_p_phi(
        df52, "eta2",
        r"Industry Discrimination ($\eta^2_{industry}$)",
        out_dir / "Fig5-6_3D_Sensitivity_Eta2.png",
    )
    print(f"[OK] {scope_dir.name}/论文定稿6图 已输出 6 张标准论文图")
    return 6


def main() -> None:
    parser = argparse.ArgumentParser(description="从已算好的第五章敏感性 CSV 渲染论文定稿 6 图（Fig 5-1 ~ Fig 5-6）")
    parser.add_argument(
        "--root",
        default="00_最新产出与图表总汇/00_最新_V2.1d_第五章标准敏感性分析",
        help="第五章敏感性分析根目录（默认 00_最新产出与图表总汇/00_最新_V2.1d_第五章标准敏感性分析）",
    )
    args = parser.parse_args()
    proj = Path(__file__).resolve().parent.parent
    sens_root = proj / args.root

    total = 0
    for scope in ["Main29_不含金融", "All31_含金融"]:
        total += render_scope(sens_root / scope)
    print(f"[DONE] 全部 {total} 张定稿图输出完成！")


if __name__ == "__main__":
    main()
