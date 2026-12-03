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
import yaml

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


def plot_2d_gamma_br0_brt(df: pd.DataFrame, out_path: Path) -> None:
    """绘制同一张 2D 图中的初始破产率 (BR_0) 与期末破产率 (BR_T)。"""
    df = df.sort_values("gamma").reset_index(drop=True)
    x_idx = np.arange(len(df))
    y_br0 = df["br0_mean"].values.astype(float)
    y_brt = df["brt_mean"].values.astype(float)
    labels = [_format_gamma_label(g) for g in df["gamma"].values]

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.plot(
        x_idx, y_br0, "-o",
        color="#2E86C1", linewidth=2.0, markersize=6.5,
        markerfacecolor="#2E86C1", markeredgecolor="#2E86C1",
        label=r"$BR_0$ (Initial)",
    )
    ax.plot(
        x_idx, y_brt, "-s",
        color="#C0392B", linewidth=2.0, markersize=6.0,
        markerfacecolor="#C0392B", markeredgecolor="#C0392B",
        label=r"$BR_T$ (Final)",
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11, family="Times New Roman")
    ax.set_xlabel("Initial Shock Percentile (gamma)", fontsize=13, fontweight="bold", family="Times New Roman")
    ax.set_ylabel("Bankruptcy Rate", fontsize=13, fontweight="bold", family="Times New Roman")
    ax.set_title("Initial vs. Final Bankruptcy Rate (BR0 & BRT)", fontsize=15, fontweight="bold", family="Times New Roman", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)

    y_min = float(min(np.nanmin(y_br0), np.nanmin(y_brt)))
    y_max = float(max(np.nanmax(y_br0), np.nanmax(y_brt)))
    span = y_max - y_min
    ax.set_ylim(y_min - span * 0.08, y_max + span * 0.14)
    y_off = span * 0.025

    for xi, yi in zip(x_idx, y_brt):
        if np.isfinite(yi):
            ax.text(
                xi, yi + y_off, f"{yi:.3f}",
                ha="center", va="bottom", fontsize=9.0, family="Times New Roman",
            )

    ax.legend(loc="upper left", frameon=True, fontsize=11)
    ax.tick_params(labelsize=11)
    for lb in ax.get_yticklabels():
        lb.set_family("Times New Roman")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_2d_gamma_lambda_log(df: pd.DataFrame, out_path: Path) -> None:
    """绘制次生条件穿透率 (lambda_bar) 的对数坐标图（零值区间作明确注释）。"""
    df = df.sort_values("gamma").reset_index(drop=True)
    x_idx = np.arange(len(df))
    y = df["lambda_bar"].values.astype(float)
    labels = [_format_gamma_label(g) for g in df["gamma"].values]

    pos_mask = np.isfinite(y) & (y > 0)
    zero_gammas = [_format_gamma_label(g) for g, m in zip(df["gamma"].values, pos_mask) if not m]

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    if np.any(pos_mask):
        ax.plot(
            x_idx[pos_mask], y[pos_mask], "-s",
            color="#E74C3C", linewidth=2.0, markersize=7,
            markerfacecolor="#E74C3C", markeredgecolor="#E74C3C",
        )
        ax.set_yscale("log")
        ymin = float(np.nanmin(y[pos_mask]))
        ymax = float(np.nanmax(y[pos_mask]))
        ax.set_ylim(ymin * 0.4, ymax * 3.2)
        for xi, yi in zip(x_idx[pos_mask], y[pos_mask]):
            txt = f"{yi:.4f}" if yi >= 1e-4 else f"{yi:.1e}"
            ax.text(
                xi, yi * 1.22, txt,
                ha="center", va="bottom", fontsize=9.0, family="Times New Roman",
            )

    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11, family="Times New Roman")
    ax.set_xlabel("Initial Shock Percentile (gamma)", fontsize=13, fontweight="bold", family="Times New Roman")
    ax.set_ylabel(r"Secondary Conditional Penetration Rate ($\bar{\lambda}$, log scale)", fontsize=12.5, fontweight="bold", family="Times New Roman")
    ax.set_title("Secondary Conditional Penetration Rate (Log Scale)", fontsize=15, fontweight="bold", family="Times New Roman", pad=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)

    if zero_gammas:
        note = f"Note: gamma = {', '.join(zero_gammas)} have lambda_bar = 0 (not shown on log axis)"
        ax.text(
            0.02, 0.95, note, transform=ax.transAxes,
            ha="left", va="top", fontsize=9.5, family="Times New Roman",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )

    ax.tick_params(labelsize=11)
    for lb in ax.get_yticklabels():
        lb.set_family("Times New Roman")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_2d_gamma_three_loss_ratios(df: pd.DataFrame, out_path: Path) -> None:
    """绘制三类净资产损失率双联图：直接损失率 vs 总损失率（上）与传播新增损失率（下）。"""
    df = df.sort_values("gamma").reset_index(drop=True)
    x_idx = np.arange(len(df))
    y_dir = df["Direct_Loss_Ratio"].values.astype(float)
    y_tot = df["Total_Loss_Ratio"].values.astype(float)
    y_prop = df["Prop_Added_Loss_Ratio"].values.astype(float)
    labels = [_format_gamma_label(g) for g in df["gamma"].values]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 8.6), sharex=True)

    ax1.plot(
        x_idx, y_dir, "-o",
        color="#2E86C1", linewidth=2.0, markersize=6.0,
        markerfacecolor="#2E86C1", markeredgecolor="#2E86C1",
        label="Direct Loss Ratio (prop off)",
    )
    ax1.plot(
        x_idx, y_tot, "-s",
        color="#C0392B", linewidth=2.0, markersize=6.0,
        markerfacecolor="#C0392B", markeredgecolor="#C0392B",
        label="Total Loss Ratio (prop on)",
    )
    y1_min = float(min(np.nanmin(y_dir), np.nanmin(y_tot)))
    y1_max = float(max(np.nanmax(y_dir), np.nanmax(y_tot)))
    span1 = max(y1_max - y1_min, 1e-4)
    ax1.set_ylim(y1_min - span1 * 0.08, y1_max + span1 * 0.16)
    for xi, yi in zip(x_idx, y_tot):
        if np.isfinite(yi):
            ax1.text(xi, yi + span1 * 0.025, f"{yi:.3f}", ha="center", va="bottom", fontsize=9.0, family="Times New Roman")
    ax1.set_ylabel("Equity Loss Ratio", fontsize=12.5, fontweight="bold", family="Times New Roman")
    ax1.set_title("(a) Direct Loss Ratio vs. Total Loss Ratio", fontsize=13.5, fontweight="bold", family="Times New Roman", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=10.5)

    ax2.plot(
        x_idx, y_prop, "-^",
        color="#27AE60", linewidth=2.0, markersize=6.5,
        markerfacecolor="#27AE60", markeredgecolor="#27AE60",
        label="Prop-Added Loss Ratio (Total - Direct)",
    )
    y2_min, y2_max = float(np.nanmin(y_prop)), float(np.nanmax(y_prop))
    span2 = max(y2_max - y2_min, 1e-4)
    ax2.set_ylim(y2_min - span2 * 0.10, y2_max + span2 * 0.18)
    for xi, yi in zip(x_idx, y_prop):
        if np.isfinite(yi):
            ax2.text(xi, yi + span2 * 0.03, f"{yi:.4f}", ha="center", va="bottom", fontsize=9.0, family="Times New Roman")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=11, family="Times New Roman")
    ax2.set_xlabel("Initial Shock Percentile (gamma)", fontsize=13, fontweight="bold", family="Times New Roman")
    ax2.set_ylabel("Prop-Added Loss Ratio", fontsize=12.5, fontweight="bold", family="Times New Roman")
    ax2.set_title("(b) Propagation-Added Loss Ratio (Total - Direct)", fontsize=13.5, fontweight="bold", family="Times New Roman", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, fontsize=10.5)

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=11)
        for lb in ax.get_yticklabels():
            lb.set_family("Times New Roman")

    fig.suptitle("Three Equity Loss Ratios across External Shock Intensity (gamma)", fontsize=15, fontweight="bold", family="Times New Roman", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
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


def _load_meta_params(sens_root: Path, proj: Path) -> dict:
    """读取第五章敏感性分析配置文件，获取模型版本与固定参数。"""
    cfg_candidates = [
        sens_root / "v2_1d_chapter5_sensitivity.yaml",
        proj / "02_实验配置/v2_1d_chapter5_sensitivity.yaml",
    ]
    cfg_path = next((p for p in cfg_candidates if p.exists()), None)
    if cfg_path is None:
        raise FileNotFoundError(f"未找到配置文件: {cfg_candidates}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = cfg.get("base_params", {})
    version_tag = str(cfg.get("version_tag", "V2.1d")).split("_")[0]
    return {
        "model_tag": version_tag,
        "p0": float(base["p0"]),
        "phi": float(base["phi"]),
        "part52_gamma": float(cfg["part52_gamma"]),
    }


def _scope_short_tag(scope_name: str) -> str:
    return scope_name.split("_")[0]


def render_scope(scope_dir: Path, meta: dict) -> int:
    t51_path = scope_dir / "表格" / "table_51_gamma_phases.csv"
    t52_path = scope_dir / "表格" / "table_52_scenarios.csv"
    if not t51_path.exists() or not t52_path.exists():
        raise FileNotFoundError(f"缺少第五章表格文件: {t51_path} 或 {t52_path}")

    df51 = pd.read_csv(t51_path)
    df52 = pd.read_csv(t52_path)
    out_dir = scope_dir / "论文定稿6图"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("Fig5-*.png"):
        old_png.unlink()

    scope_tag = _scope_short_tag(scope_dir.name)
    model_tag = meta["model_tag"]

    g_min, g_max = float(df51["gamma"].min()), float(df51["gamma"].max())
    tag_51 = f"{model_tag}_{scope_tag}_gamma{g_min:.2f}-{g_max:.2f}_p{meta['p0']:g}_phi{meta['phi']:g}"

    p_min, p_max = float(df52["p"].min()), float(df52["p"].max())
    phi_min, phi_max = float(df52["phi"].min()), float(df52["phi"].max())
    tag_52 = (
        f"{model_tag}_{scope_tag}_gamma{meta['part52_gamma']:g}_"
        f"p{p_min:g}-{p_max:g}_phi{phi_min:g}-{phi_max:g}"
    )

    plot_2d_gamma_series(
        df51, "lambda_bar", "#E74C3C",
        "lambda_bar", "Secondary Conditional Penetration Rate",
        out_dir / f"Fig5-1_Secondary_Conditional_Penetration_Rate__{tag_51}.png",
        fmt="{:.4f}", int_yticks=False,
    )
    plot_2d_gamma_lambda_log(
        df51,
        out_dir / f"Fig5-1b_Secondary_Conditional_Penetration_Rate_LogScale__{tag_51}.png",
    )
    plot_2d_gamma_series(
        df51, "tconv_bar", "#F39C12",
        "T_conv", "Steady-state Convergence Steps",
        out_dir / f"Fig5-2_Steady_State_Convergence_Steps__{tag_51}.png",
        fmt="{:.0f}", int_yticks=True,
    )
    plot_2d_gamma_series(
        df51, "eta2_ind", "#27AE60",
        "eta2_industry", "Industry Discrimination Ratio",
        out_dir / f"Fig5-3_Industry_Discrimination_Ratio__{tag_51}.png",
        fmt="{:.4f}", int_yticks=False,
    )

    plot_3d_p_phi(
        df52, "lambda_bar",
        r"Secondary Conditional Penetration Rate ($\bar{\lambda}$)",
        out_dir / f"Fig5-4_3D_Sensitivity_Lambda__{tag_52}.png",
    )
    plot_3d_p_phi(
        df52, "T_conv",
        r"Convergence Steps ($\bar{T}_{conv}$)",
        out_dir / f"Fig5-5_3D_Sensitivity_Tconv__{tag_52}.png",
    )
    plot_3d_p_phi(
        df52, "eta2",
        r"Industry Discrimination ($\eta^2_{industry}$)",
        out_dir / f"Fig5-6_3D_Sensitivity_Eta2__{tag_52}.png",
    )

    plot_2d_gamma_br0_brt(
        df51,
        out_dir / f"Fig5-7_Initial_and_Final_Bankruptcy_Rate__{tag_51}.png",
    )
    plot_2d_gamma_series(
        df51, "dBR_mean", "#8E44AD",
        "dBR (BRT - BR0)", "Secondary Bankruptcy Rate (dBR = BRT - BR0)",
        out_dir / f"Fig5-8_Secondary_Bankruptcy_Rate_dBR__{tag_51}.png",
        fmt="{:.4f}", int_yticks=False,
    )
    plot_2d_gamma_three_loss_ratios(
        df51,
        out_dir / f"Fig5-9_Three_Loss_Ratios__{tag_51}.png",
    )
    print(f"[OK] {scope_dir.name}/论文定稿6图 已输出 10 张标准论文图 ({tag_51} | {tag_52})")
    return 10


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
    meta = _load_meta_params(sens_root, proj)

    total = 0
    for scope in ["Main29_不含金融", "All31_含金融"]:
        total += render_scope(sens_root / scope, meta)
    print(f"[DONE] 全部 {total} 张定稿图输出完成！")


if __name__ == "__main__":
    main()
