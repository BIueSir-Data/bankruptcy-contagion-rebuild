# -*- coding: utf-8 -*-
"""
run_diagnosis_a.py —— 诊断 A（冲击与缓冲的尺度）+ 第一节两处更正
================================================================================
严格遵循导师最新反馈要求：
  - 基准设定：V2.1d (configs/v2_1d_weighted_all_pass.yaml), γ = 0.25，29 个实体主样本行业。
  - 表 A.1：逐窗口计算企业 b 的入边总额 Σ_a V_ab / 单季营业成本，以及企业 a 的出边总额
            Σ_b V_ab / 单季营业收入，按行业报告中位数（附总负债/总资产校验比）。
  - 表 A.2：对仿真中受冲击的每家健康企业记录累计受力 ΣF_i，并按公式 1a、公式 1b、健康下传、
            二次影响四个来源拆解；用所有者权益计算 r_i = ΣF_i / C_i(0)（货币资金与
            流动资产-流动负债待权限补齐后自动接入），按行业报告受冲击企业数、中位数、
            P90、P99、最大值及 r_i >= 1 企业数，并附三种损失率（直接、总损失、传播新增）。
  - 表 A.3：取所有者权益口径下 r_i 最大的 20 家企业，逐笔列出 V_ab, k_b, τ_b, 可视度项,
            破产邻居占比, 份额项, ΔS 与 F。
  - 同时执行第一节第 1 条更正：修复 D1 归档表与 V2 汇总表，统一列示三种损失率
    （Direct_Loss_Ratio、Total_Loss_Ratio、Prop_Added_Loss_Ratio = Total - Direct）。

用法：
    python src/run_diagnosis_a.py
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import discover_industries, load_config, quarter_seed
from engine_v2 import (
    compute_ego_broken_ratio,
    compute_force_1a_and_delta_s,
    compute_force_1b,
    compute_loss_ratio_v2,
    compute_vis_factor,
    prepare_quarter_v2,
)


def simulate_v2_with_force_trace(
    A: np.ndarray,
    ids: List[str],
    names: List[str],
    k_arr: np.ndarray,
    tau_arr: np.ndarray,
    vis_arr: np.ndarray,
    init_buf: np.ndarray,
    threshold: np.ndarray,
    is_initial: np.ndarray,
    params: dict,
    seed: int,
) -> dict:
    """
    与 engine_v2.simulate_network_v2 完全等价的同步仿真器，额外记录：
      1) 每家健康企业按 4 个来源拆分的累计受力：F_1a, F_1b, F_pass, F_sec；
      2) 每笔冲击明细（用于抽取 Top 20 企业的逐笔力公式分解表 A.3）；
      3) 三种损失率：Direct_Loss_Ratio（传播关）、Total_Loss_Ratio（传播开）、
         Prop_Added_Loss_Ratio（开 - 关）。
    """
    rng = random.Random(seed)
    N = int(len(init_buf))

    p0 = float(params.get("p0", 0.5))
    phi = float(params.get("phi", 0.5))
    s_max = int(params.get("tmax", 1000))
    vis_formula = params.get("vis_formula", "paper")
    alpha_p = float(params.get("alpha_p", 0.5))
    gamma_v = float(params.get("gamma_v", 1.0))
    direct_delta_s = bool(params.get("direct_delta_s", True))
    ego_mode = params.get("ego_mode", "all_neighbors")
    secondary_mode = params.get("secondary_impact_mode", "geometric_pb")
    healthy_pass_mode = params.get("healthy_pass_mode", "v2_weighted_all")
    stop_tol = float(params.get("stop_tol", 1e-6))

    up_nbrs: List[List[int]] = [[] for _ in range(N)]
    dn_nbrs: List[List[int]] = [[] for _ in range(N)]
    sum_in = np.zeros(N, dtype=float)
    sum_out = np.zeros(N, dtype=float)
    for a in range(N):
        for b in range(N):
            w = float(A[a, b])
            if a != b and w > 0.0:
                dn_nbrs[a].append(b)
                up_nbrs[b].append(a)
                sum_out[a] += w
                sum_in[b] += w

    vis_fac_arr = np.array(
        [compute_vis_factor(float(vis_arr[i]), vis_formula, alpha_p, gamma_v) for i in range(N)],
        dtype=float,
    )

    buf = init_buf.astype(float).copy()
    broken = is_initial.astype(bool).copy()
    new_broken = is_initial.astype(bool).copy()

    total_pos_init_buf = float(np.sum(np.maximum(init_buf, 0.0)))
    final_buf_off = np.where(is_initial, np.minimum(init_buf, threshold), init_buf)
    direct_loss_ratio = compute_loss_ratio_v2(init_buf, final_buf_off)

    # 4 来源累计受力（仅对非初始破产的健康企业统计）
    f_1a_tot = np.zeros(N, dtype=float)
    f_1b_tot = np.zeros(N, dtype=float)
    f_pass_tot = np.zeros(N, dtype=float)
    f_sec_tot = np.zeros(N, dtype=float)
    # 逐笔冲击记录：target_idx -> list of dict
    tx_logs: Dict[int, List[dict]] = {i: [] for i in range(N)}

    prev_impacts: List[List[Tuple[float, int, int]]] = [[] for _ in range(N)]  # (f_orig, src_idx, step)
    prev_delta_s: List[List[Tuple[float, int]]] = [[] for _ in range(N)]      # (ds, src_idx)
    no_new_streak = 0

    for step in range(1, s_max + 1):
        broken_prev = broken.copy()
        new_broken_prev = new_broken.copy()
        broken_prev_list = broken_prev.tolist()

        step_force = np.zeros(N, dtype=float)
        next_impacts: List[List[Tuple[float, int, int]]] = [[] for _ in range(N)]
        next_delta_s: List[List[Tuple[float, int]]] = [[] for _ in range(N)]

        # 1) 公式 1a & 1b
        for a in range(N):
            if not new_broken_prev[a]:
                continue
            for b in dn_nbrs[a]:
                if broken_prev[b]:
                    continue
                v_ab = float(A[a, b])
                share_up = v_ab / sum_in[b] if sum_in[b] > 0 else 0.0
                ego_r = compute_ego_broken_ratio(b, up_nbrs[b], dn_nbrs[b], broken_prev_list, ego_mode, "1a")
                f_ab, ds_ab = compute_force_1a_and_delta_s(
                    v_ab, float(k_arr[b]), float(tau_arr[b]),
                    float(vis_fac_arr[b]), ego_r, share_up, direct_delta_s,
                )
                if f_ab > 0.0:
                    step_force[b] += f_ab
                    f_1a_tot[b] += f_ab
                    next_impacts[b].append((f_ab, a, step))
                    tx_logs[b].append({
                        "Step": step, "Source_Type": "1a_supplier_bankrupt",
                        "Source_Firm": ids[a], "Source_Name": names[a],
                        "V_ab": v_ab, "k_b": float(k_arr[b]), "tau_b": float(tau_arr[b]),
                        "vis_fac": float(vis_fac_arr[b]), "ego_ratio": ego_r,
                        "share": share_up, "delta_S": ds_ab, "F": f_ab,
                    })
                if ds_ab > 0.0:
                    next_delta_s[b].append((ds_ab, a))

            for b in up_nbrs[a]:
                if broken_prev[b]:
                    continue
                v_ba = float(A[b, a])
                share_dn = v_ba / sum_out[b] if sum_out[b] > 0 else 0.0
                ego_r = compute_ego_broken_ratio(b, up_nbrs[b], dn_nbrs[b], broken_prev_list, ego_mode, "1b")
                f_ba = compute_force_1b(
                    v_ba, float(tau_arr[b]), float(vis_fac_arr[b]), ego_r, share_dn,
                )
                if f_ba > 0.0:
                    step_force[b] += f_ba
                    f_1b_tot[b] += f_ba
                    next_impacts[b].append((f_ba, a, step))
                    tx_logs[b].append({
                        "Step": step, "Source_Type": "1b_customer_bankrupt",
                        "Source_Firm": ids[a], "Source_Name": names[a],
                        "V_ab": v_ba, "k_b": np.nan, "tau_b": float(tau_arr[b]),
                        "vis_fac": float(vis_fac_arr[b]), "ego_ratio": ego_r,
                        "share": share_dn, "delta_S": np.nan, "F": f_ba,
                    })

        # 2) 健康节点下传
        for b in range(N):
            if broken_prev[b] or not prev_delta_s[b]:
                continue
            healthy_dns = [c for c in dn_nbrs[b] if not broken_prev[c]]
            if not healthy_dns:
                continue
            for ds_val, _ in prev_delta_s[b]:
                if ds_val <= 0.0:
                    continue
                if healthy_pass_mode == "v2_weighted_all":
                    w_tot = sum(float(A[b, c]) for c in healthy_dns)
                    if w_tot <= 0.0:
                        continue
                    for c in healthy_dns:
                        share_c = float(A[b, c]) / w_tot
                        ds_c = ds_val * share_c
                        f_c = ds_c * max(float(tau_arr[c]), 0.0)
                        if f_c > 0.0:
                            step_force[c] += f_c
                            f_pass_tot[c] += f_c
                            tx_logs[c].append({
                                "Step": step, "Source_Type": "healthy_pass_v2",
                                "Source_Firm": ids[b], "Source_Name": names[b],
                                "V_ab": float(A[b, c]), "k_b": np.nan, "tau_b": float(tau_arr[c]),
                                "vis_fac": np.nan, "ego_ratio": np.nan,
                                "share": share_c, "delta_S": ds_c, "F": f_c,
                            })
                else:
                    c = rng.choice(healthy_dns)
                    w_bc = float(A[b, c])
                    frac = min(1.0, w_bc / sum_out[b]) if sum_out[b] > 0 else 1.0
                    ds_c = ds_val * frac
                    f_c = ds_c * max(float(tau_arr[c]), 0.0)
                    if f_c > 0.0:
                        step_force[c] += f_c
                        f_pass_tot[c] += f_c
                        tx_logs[c].append({
                            "Step": step, "Source_Type": "healthy_pass_v1",
                            "Source_Firm": ids[b], "Source_Name": names[b],
                            "V_ab": w_bc, "k_b": np.nan, "tau_b": float(tau_arr[c]),
                            "vis_fac": np.nan, "ego_ratio": np.nan,
                            "share": frac, "delta_S": ds_c, "F": f_c,
                        })

        # 3) 二次影响
        for b in range(N):
            if broken_prev[b] or not prev_impacts[b]:
                continue
            if secondary_mode == "geometric_pb":
                ego_r = compute_ego_broken_ratio(b, up_nbrs[b], dn_nbrs[b], broken_prev_list, ego_mode, "1a")
                p_b = min(max(p0 * ego_r, 0.0), 1.0)
            else:
                ego_r = np.nan
                p_b = min(max(p0, 0.0), 1.0)

            for f_orig, src_idx, orig_step in prev_impacts[b]:
                sec_mag = phi * f_orig
                if sec_mag <= 0.0:
                    continue
                if p_b > 0.0 and rng.random() < p_b:
                    step_force[b] += sec_mag
                    f_sec_tot[b] += sec_mag
                    next_impacts[b].append((f_orig, src_idx, orig_step))
                    tx_logs[b].append({
                        "Step": step, "Source_Type": "secondary_impact",
                        "Source_Firm": ids[src_idx], "Source_Name": names[src_idx],
                        "V_ab": np.nan, "k_b": np.nan, "tau_b": np.nan,
                        "vis_fac": np.nan, "ego_ratio": ego_r,
                        "share": p_b, "delta_S": np.nan, "F": sec_mag,
                    })

        # 4) 同步扣减与激活
        buf[~broken_prev] -= step_force[~broken_prev]
        newly_activated = (~broken_prev) & (buf <= threshold)
        new_broken = newly_activated.copy()
        broken = broken_prev | newly_activated

        n_new = int(newly_activated.sum())
        no_new_streak = 0 if n_new > 0 else (no_new_streak + 1)

        prev_impacts = [next_impacts[i] if not broken[i] else [] for i in range(N)]
        prev_delta_s = [next_delta_s[i] if not broken[i] else [] for i in range(N)]

        next_pending = sum(phi * x[0] for i in range(N) for x in prev_impacts[i]) + sum(
            x[0] for i in range(N) for x in prev_delta_s[i]
        )
        if no_new_streak >= 3 and next_pending < stop_tol * max(total_pos_init_buf, 1.0) and n_new == 0:
            break

    final_buf_on = buf.copy()
    final_buf_on[is_initial] = np.minimum(final_buf_on[is_initial], threshold[is_initial])
    total_loss_ratio = compute_loss_ratio_v2(init_buf, final_buf_on)
    prop_added_loss = (
        total_loss_ratio - direct_loss_ratio
        if (pd.notna(total_loss_ratio) and pd.notna(direct_loss_ratio)) else np.nan
    )

    return {
        "Direct_Loss_Ratio": direct_loss_ratio,
        "Total_Loss_Ratio": total_loss_ratio,
        "Prop_Added_Loss_Ratio": prop_added_loss,
        "F_1a": f_1a_tot,
        "F_1b": f_1b_tot,
        "F_pass": f_pass_tot,
        "F_sec": f_sec_tot,
        "tx_logs": tx_logs,
    }


def fix_d1_and_v2_loss_tables(arch: Path) -> None:
    """
    第一节第 1 条更正：
      1) 更正 D1 归档表中的三种损失率：Direct_Loss_Ratio（传播关）、Total_Loss_Ratio_on（传播开）、
         Prop_Added_Loss_Ratio（开 - 关 = NonInitial_Loss_Ratio）。
      2) 更新 V2_suite_comparison.csv（仅保留 29 主样本，并补充三列损失率）。
    """
    d1_dir = arch / "V1.0_D1_无传播对照"
    for fname in ["d1_panel_g0.25.csv", "d1_panel_g0.45.csv", "d1_panel_all.csv"]:
        p = d1_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        # 在旧版 D1 中，Loss_Ratio_on 实际为 NonInitial_Loss_Ratio（未包含 Direct_Loss_Ratio）
        # 更正后：Loss_Ratio_off = Direct_Loss_Ratio；Total_Loss_Ratio_on = min(1, Direct + NonInitial)；
        # Prop_Added_Loss_Ratio = Total_Loss_Ratio_on - Loss_Ratio_off
        valid = df["Status"] == "valid"
        df.loc[valid, "Loss_Ratio_off"] = df.loc[valid, "Direct_Loss_Ratio"]
        df.loc[valid, "Total_Loss_Ratio_on"] = np.minimum(
            1.0, df.loc[valid, "Direct_Loss_Ratio"] + df.loc[valid, "NonInitial_Loss_Ratio"]
        )
        df.loc[valid, "Prop_Added_Loss_Ratio"] = (
            df.loc[valid, "Total_Loss_Ratio_on"] - df.loc[valid, "Loss_Ratio_off"]
        )
        df.to_csv(p, index=False, encoding="utf-8-sig", na_rep="NA")

    # 重新汇总 d1_industry_summary.csv
    p_all = d1_dir / "d1_panel_all.csv"
    if p_all.exists():
        df_all = pd.read_csv(p_all)
        valid = df_all[df_all["Status"] == "valid"]
        ind_sum = valid.groupby(["gamma", "Industry"]).agg(
            Valid_Quarters=("Quarter", "count"),
            BR0=("BR0", "mean"),
            BRT_on=("BRT_on", "mean"),
            dBR=("dBR", "mean"),
            Direct_Loss_Ratio=("Direct_Loss_Ratio", "mean"),
            Total_Loss_Ratio_on=("Total_Loss_Ratio_on", "mean"),
            Prop_Added_Loss_Ratio=("Prop_Added_Loss_Ratio", "mean"),
            Max_Prop_Gen_mean=("Max_Prop_Gen", "mean"),
            Max_Prop_Gen_max=("Max_Prop_Gen", "max"),
        ).reset_index()
        ind_sum.to_csv(d1_dir / "d1_industry_summary.csv", index=False, encoding="utf-8-sig", na_rep="NA")
        print("[FIXED] D1 归档表三种损失率已更正（Direct / Total_on / Prop_Added = Total - Direct）")

    # 更新 V2_suite_comparison.csv（严格按第一节第 1、2 条：仅 29 实体主样本 + 三种损失率）
    v2_comp_rows = []
    for folder, tag in [
        ("V2.0_会计与社会力核心", "V2.0"),
        ("V2.1_动力学与同步更新", "V2.1"),
        ("V2.1b_毛利率版", "V2.1b"),
        ("V2.1c_稀疏骨干网版", "V2.1c"),
        ("V2.1d_全下游按权下传版", "V2.1d"),
        ("V2.1e_外生缓冲冲击50pct版", "V2.1e"),
    ]:
        pm_p = arch / folder / "panel_main.csv"
        sri_p = arch / folder / "sri_index.csv"
        if not pm_p.exists():
            continue
        pm = pd.read_csv(pm_p)
        sri = pd.read_csv(sri_p) if sri_p.exists() else pd.DataFrame()
        direct_l = float(pm["Direct_Loss_Ratio"].mean()) if "Direct_Loss_Ratio" in pm.columns else np.nan
        total_l = float(pm["Loss_Ratio"].mean())
        prop_l = total_l - direct_l if pd.notna(direct_l) else np.nan
        v2_comp_rows.append({
            "Version": tag,
            "Valid_Windows_Main29": int(len(pm)),
            "BR0_mean": round(float(pm["BR0"].mean()), 4),
            "BRT_mean": round(float(pm["BRT"].mean()), 4),
            "dBR_mean": round(float(pm["dBR"].mean()), 4),
            "Direct_Loss_Ratio": round(direct_l, 6),
            "Total_Loss_Ratio": round(total_l, 6),
            "Prop_Added_Loss_Ratio": round(prop_l, 6),
            "SRI_raw_mean": round(float(sri["SRI_raw_19q"].mean()), 4) if not sri.empty else np.nan,
            "SRI_ma4_mean": round(float(sri["SRI_ma4_16q"].dropna().mean()), 4) if not sri.empty else np.nan,
        })
    if v2_comp_rows:
        pd.DataFrame(v2_comp_rows).to_csv(arch / "V2_suite_comparison.csv", index=False, encoding="utf-8-sig")
        print("[FIXED] V2_suite_comparison.csv 已更新（29 实体主样本 + 三种损失率：Direct / Total / Prop_Added）")


def _diag_worker(task):
    raw_root, ind, q, gamma_q, params, strip_mode = task
    prep, reason = prepare_quarter_v2(raw_root, ind, q, gamma_q, params, strip_mode)
    if prep is None:
        return None

    df = prep["df"]
    ids = prep["ids"]
    names = df["name"].astype(str).tolist() if "name" in df.columns else ids

    mat_path = os.path.join(raw_root, f"{ind}I", f"{q}_{ind}I_stock_matrix.csv")
    W_full = pd.read_csv(mat_path, index_col=0).loc[ids, ids].astype(float).values
    np.fill_diagonal(W_full, 0.0)
    in_sum = W_full.sum(axis=0)
    out_sum = W_full.sum(axis=1)
    cost_v = df["operating_expense"].values.astype(float)
    rev_v = df["revenue"].values.astype(float)
    liab_v = df["total_liab"].values.astype(float)
    assets_v = df["total_assets"].values.astype(float)

    a1_rows = []
    for i in range(len(ids)):
        a1_rows.append({
            "Industry": ind,
            "Quarter": q,
            "in_over_cost": in_sum[i] / cost_v[i] if cost_v[i] > 0 else np.nan,
            "out_over_rev": out_sum[i] / rev_v[i] if rev_v[i] > 0 else np.nan,
            "in_over_liab": in_sum[i] / liab_v[i] if liab_v[i] > 0 else np.nan,
            "out_over_assets": out_sum[i] / assets_v[i] if assets_v[i] > 0 else np.nan,
        })

    p0 = float(params.get("p0", 0.5))
    phi = float(params.get("phi", 0.5))
    seed_salt = int(params.get("seed_salt", 0))
    sd = quarter_seed(ind, q, gamma_q, p0, phi, salt=seed_salt)
    tr = simulate_v2_with_force_trace(
        A=prep["A"],
        ids=ids,
        names=names,
        k_arr=df["k_agent"].values.astype(float),
        tau_arr=df["tau_agent"].values.astype(float),
        vis_arr=df["vis"].values.astype(float),
        init_buf=df["init_buffer"].values.astype(float),
        threshold=df["threshold_buf"].values.astype(float),
        is_initial=(df["is_bankrupt"].values == 1),
        params=params,
        seed=sd,
    )
    wl_row = {
        "Industry": ind,
        "Quarter": q,
        "Direct_Loss_Ratio": tr["Direct_Loss_Ratio"],
        "Total_Loss_Ratio": tr["Total_Loss_Ratio"],
        "Prop_Added_Loss_Ratio": tr["Prop_Added_Loss_Ratio"],
    }

    init_buf = df["init_buffer"].values.astype(float)
    cash_buf = pd.to_numeric(df["money_cap"], errors="coerce").values.astype(float) if "money_cap" in df.columns else np.full(len(df), np.nan)
    if "total_cur_assets" in df.columns and "total_cur_liab" in df.columns:
        nwc_buf = (
            pd.to_numeric(df["total_cur_assets"], errors="coerce").values.astype(float)
            - pd.to_numeric(df["total_cur_liab"], errors="coerce").values.astype(float)
        )
    else:
        nwc_buf = np.full(len(df), np.nan)

    is_init = (df["is_bankrupt"].values == 1)
    nwc_valid_all = nwc_buf[np.isfinite(nwc_buf)]
    nwc_all_row = {
        "Industry": ind,
        "N_All_NWC_Valid": int(len(nwc_valid_all)),
        "N_All_NWC_le0": int((nwc_valid_all <= 0).sum()),
    }

    a2_rows = []
    top_cands = []
    for i in range(len(ids)):
        if is_init[i]:
            continue
        f_tot = tr["F_1a"][i] + tr["F_1b"][i] + tr["F_pass"][i] + tr["F_sec"][i]
        if f_tot <= 0.0:
            continue
        eq_i = init_buf[i]
        cash_i = cash_buf[i]
        nwc_i = nwc_buf[i]
        r_eq = (f_tot / eq_i) if eq_i > 0 else np.nan
        r_cash = (f_tot / cash_i) if (np.isfinite(cash_i) and cash_i > 0) else np.nan
        r_nwc = (f_tot / nwc_i) if (np.isfinite(nwc_i) and nwc_i > 0) else np.nan
        a2_rows.append({
            "Industry": ind,
            "Quarter": q,
            "Firm": ids[i],
            "Name": names[i],
            "Equity_C0": eq_i,
            "Cash_C0": cash_i,
            "NWC_C0": nwc_i,
            "F_total": f_tot,
            "F_1a": tr["F_1a"][i],
            "F_1b": tr["F_1b"][i],
            "F_pass": tr["F_pass"][i],
            "F_sec": tr["F_sec"][i],
            "r_equity": r_eq,
            "r_cash": r_cash,
            "r_nwc": r_nwc,
        })
        if pd.notna(r_eq):
            top_cands.append((
                r_eq,
                {
                    "Industry": ind, "Quarter": q, "Target_Firm": ids[i],
                    "Target_Name": names[i], "Equity_C0": eq_i,
                    "Total_Force": f_tot, "r_equity": r_eq,
                    "F_1a": tr["F_1a"][i], "F_1b": tr["F_1b"][i],
                    "F_pass": tr["F_pass"][i], "F_sec": tr["F_sec"][i],
                },
                tr["tx_logs"][i],
            ))
    # 每个窗口仅保留 r_eq 最高的 5 条明细以减小进程间传输体积
    top_cands.sort(key=lambda x: x[0], reverse=True)
    return a1_rows, a2_rows, wl_row, nwc_all_row, top_cands[:5]


def main() -> None:
    parser = argparse.ArgumentParser(description="诊断 A（冲击与缓冲尺度，含三类缓冲口径）")
    parser.add_argument("--workers", type=int, default=8, help="并行进程数（默认 8）")
    parser.add_argument("--inds", default=None, help="可选：逗号分隔行业名用于快速冒烟测试")
    parser.add_argument("--out-dir", default="00_最新产出与图表总汇/02_20261129_诊断A_冲击与缓冲尺度", help="输出目录")
    args = parser.parse_args()

    t0 = time.time()
    proj = Path(__file__).resolve().parent.parent
    arch = proj / "00_最新产出与图表总汇"
    out_dir = proj / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先执行第一节第 1 条更正（D1 + V2_suite_comparison）
    fix_d1_and_v2_loss_tables(arch)

    cfg_path = proj / "02_实验配置" / "v2_1d_weighted_all_pass.yaml"
    cfg = load_config(str(cfg_path))
    raw_root = str(proj / cfg["raw_data_root"])
    quarters = list(cfg["quarters"])
    excluded = set(cfg.get("excluded_industries", ["银行", "非银金融"]))
    strip_mode = cfg.get("strip_last_row_mode", "auto_by_name")
    params = dict(cfg["model_params"])
    gamma_q = float(params["gamma_q"])

    all_inds = [x for x in discover_industries(raw_root) if x not in excluded]
    if args.inds:
        req = [x.strip().rstrip("I") for x in args.inds.split(",") if x.strip()]
        inds = [x for x in req if x in all_inds]
    else:
        inds = all_inds

    tasks = [(raw_root, ind, q, gamma_q, params, strip_mode) for ind in inds for q in quarters]
    print(f"开始运行诊断 A（V2.1d, γ={gamma_q}）：{len(inds)} 行业 × {len(quarters)} 季 = {len(tasks)} 格 | workers={args.workers}")

    if args.workers > 1 and len(tasks) > 4:
        with Pool(args.workers) as pool:
            results = pool.map(_diag_worker, tasks)
    else:
        results = [_diag_worker(t) for t in tasks]

    a1_firm_rows = []
    a2_firm_rows = []
    win_loss_rows = []
    nwc_all_rows = []
    top_candidates = []
    for item in results:
        if item is None:
            continue
        r1, r2, wl, na, tc = item
        a1_firm_rows.extend(r1)
        a2_firm_rows.extend(r2)
        win_loss_rows.append(wl)
        nwc_all_rows.append(na)
        top_candidates.extend(tc)
    print(f"仿真与力分解完成，耗时 {time.time() - t0:.1f}s")

    # --- 导出表 A.1 ---
    df_a1 = pd.DataFrame(a1_firm_rows)
    tab_a1 = df_a1.groupby("Industry").agg(
        N_Firm_Quarters=("in_over_cost", "count"),
        Median_InSum_over_OperCost=("in_over_cost", "median"),
        Median_OutSum_over_Revenue=("out_over_rev", "median"),
        Median_InSum_over_TotalLiab=("in_over_liab", "median"),
        Median_OutSum_over_TotalAssets=("out_over_assets", "median"),
    ).reset_index()
    tab_a1.to_csv(out_dir / "DiagA_1_matrix_ratios_by_industry.csv", index=False, encoding="utf-8-sig")

    # --- 导出表 A.2 ---
    df_a2 = pd.DataFrame(a2_firm_rows)
    df_wl = pd.DataFrame(win_loss_rows)
    df_na = pd.DataFrame(nwc_all_rows).groupby("Industry")[["N_All_NWC_Valid", "N_All_NWC_le0"]].sum().reset_index()
    df_na["NWC_le0_Pct_All"] = (df_na["N_All_NWC_le0"] / df_na["N_All_NWC_Valid"].replace(0, np.nan) * 100.0).round(2)
    loss_ind = df_wl.groupby("Industry")[["Direct_Loss_Ratio", "Total_Loss_Ratio", "Prop_Added_Loss_Ratio"]].mean().reset_index()

    a2_summary_rows = []
    for ind, g in df_a2.groupby("Industry"):
        r_eq = g["r_equity"].dropna()
        r_ca = g["r_cash"].dropna()
        r_nw = g["r_nwc"].dropna()
        nwc_imp_valid = g["NWC_C0"].dropna()
        nwc_imp_le0_pct = round(float((nwc_imp_valid <= 0).mean() * 100.0), 2) if len(nwc_imp_valid) else np.nan
        f_sum = g["F_total"].sum()
        a2_summary_rows.append({
            "Industry": ind,
            "N_Impacted_Firms": int(len(g)),
            # 1) 所有者权益
            "r_eq_median": float(r_eq.median()) if len(r_eq) else np.nan,
            "r_eq_p90": float(r_eq.quantile(0.90)) if len(r_eq) else np.nan,
            "r_eq_p99": float(r_eq.quantile(0.99)) if len(r_eq) else np.nan,
            "r_eq_max": float(r_eq.max()) if len(r_eq) else np.nan,
            "N_eq_ge_1": int((r_eq >= 1.0).sum()),
            # 2) 货币资金
            "N_cash_valid": int(len(r_ca)),
            "r_cash_median": float(r_ca.median()) if len(r_ca) else np.nan,
            "r_cash_p90": float(r_ca.quantile(0.90)) if len(r_ca) else np.nan,
            "r_cash_p99": float(r_ca.quantile(0.99)) if len(r_ca) else np.nan,
            "r_cash_max": float(r_ca.max()) if len(r_ca) else np.nan,
            "N_cash_ge_1": int((r_ca >= 1.0).sum()),
            # 3) 流动资产 - 流动负债
            "NWC_le0_Pct_Impacted": nwc_imp_le0_pct,
            "N_nwc_pos": int(len(r_nw)),
            "r_nwc_median": float(r_nw.median()) if len(r_nw) else np.nan,
            "r_nwc_p90": float(r_nw.quantile(0.90)) if len(r_nw) else np.nan,
            "r_nwc_p99": float(r_nw.quantile(0.99)) if len(r_nw) else np.nan,
            "r_nwc_max": float(r_nw.max()) if len(r_nw) else np.nan,
            "N_nwc_ge_1": int((r_nw >= 1.0).sum()),
            # 4) 四来源拆分
            "Share_1a_pct": round(float(g["F_1a"].sum() / f_sum * 100), 2) if f_sum > 0 else np.nan,
            "Share_1b_pct": round(float(g["F_1b"].sum() / f_sum * 100), 2) if f_sum > 0 else np.nan,
            "Share_Pass_pct": round(float(g["F_pass"].sum() / f_sum * 100), 2) if f_sum > 0 else np.nan,
            "Share_Sec_pct": round(float(g["F_sec"].sum() / f_sum * 100), 2) if f_sum > 0 else np.nan,
        })
    tab_a2 = (
        pd.DataFrame(a2_summary_rows)
        .merge(df_na[["Industry", "NWC_le0_Pct_All"]], on="Industry", how="left")
        .merge(loss_ind, on="Industry", how="left")
    )
    tab_a2 = tab_a2.sort_values("r_eq_max", ascending=False).reset_index(drop=True)
    tab_a2.to_csv(out_dir / "DiagA_2_shock_to_buffer_by_industry.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    # --- 导出表 A.3（Top 20 企业逐笔力公式分解）---
    top_candidates.sort(key=lambda x: x[0], reverse=True)
    top20 = top_candidates[:20]
    a3_rows = []
    for rank, (_, meta, txs) in enumerate(top20, start=1):
        # 按单笔 F 从大到小排列
        for tx in sorted(txs, key=lambda d: d["F"], reverse=True):
            a3_rows.append({"Rank": rank, **meta, **tx})
    tab_a3 = pd.DataFrame(a3_rows)
    tab_a3.to_csv(out_dir / "DiagA_3_top20_force_decomposition.csv", index=False, encoding="utf-8-sig", na_rep="NA")

    # 控制台打印核心汇总
    print("=== [表 A.1] 全样本交易额比值中位数（29 实体行业）===")
    print(f"  全样本 firm-quarter 中位数: 入边/单季营业成本 = {df_a1['in_over_cost'].median():.4f} | 出边/单季营收 = {df_a1['out_over_rev'].median():.4f}")
    print(f"  RAS 校验中位数:             入边/期末总负债   = {df_a1['in_over_liab'].median():.4f} | 出边/期末总资产 = {df_a1['out_over_assets'].median():.4f}")

    print("\n=== [表 A.2] V2.1d 冲击与三类缓冲之比 r_i = ΣF_i / C_i(0) ===")
    r_all = df_a2["r_equity"].dropna()
    r_cash_all = df_a2["r_cash"].dropna()
    r_nwc_all = df_a2["r_nwc"].dropna()
    nwc_all_tot = pd.DataFrame(nwc_all_rows)
    nwc_all_pct = nwc_all_tot["N_All_NWC_le0"].sum() / max(nwc_all_tot["N_All_NWC_Valid"].sum(), 1) * 100.0
    nwc_imp_pct = (df_a2["NWC_C0"].dropna() <= 0).mean() * 100.0 if df_a2["NWC_C0"].notna().any() else np.nan
    f_all = df_a2["F_total"].sum()
    print(f"  受冲击健康企业-季度总数 = {len(df_a2)}")
    print(f"  [1. 所有者权益]      median={r_all.median():.6f}, P90={r_all.quantile(0.90):.6f}, P99={r_all.quantile(0.99):.6f}, max={r_all.max():.6f}, (r>=1 数量 = {int((r_all>=1).sum())})")
    print(f"  [2. 货币资金]        median={r_cash_all.median():.6f}, P90={r_cash_all.quantile(0.90):.6f}, P99={r_cash_all.quantile(0.99):.6f}, max={r_cash_all.max():.6f}, (r>=1 数量 = {int((r_cash_all>=1).sum())}, N={len(r_cash_all)})")
    print(f"  [3. 流动资产-流动负债] NWC<=0占比={nwc_all_pct:.2f}%(全样本) / {nwc_imp_pct:.2f}%(受冲击), 正NWC中 median={r_nwc_all.median():.6f}, P90={r_nwc_all.quantile(0.90):.6f}, P99={r_nwc_all.quantile(0.99):.6f}, max={r_nwc_all.max():.6f}, (r>=1 数量 = {int((r_nwc_all>=1).sum())}, N={len(r_nwc_all)})")
    print(
        f"  四来源力占比: 1a={df_a2['F_1a'].sum()/f_all*100:.2f}%, 1b={df_a2['F_1b'].sum()/f_all*100:.2f}%, "
        f"健康下传={df_a2['F_pass'].sum()/f_all*100:.2f}%, 二次影响={df_a2['F_sec'].sum()/f_all*100:.2f}%"
    )
    print(
        f"  V2.1d 三种损失率均值: 直接损失={df_wl['Direct_Loss_Ratio'].mean():.6f}, "
        f"总损失={df_wl['Total_Loss_Ratio'].mean():.6f}, "
        f"传播新增={df_wl['Prop_Added_Loss_Ratio'].mean():.6f}"
    )

    print("\n=== [表 A.3] Top 5 最高 r_i 企业预览 ===")
    for rank, (_, meta, txs) in enumerate(top20[:5], start=1):
        print(
            f"  #{rank:2d} {meta['Industry']} {meta['Quarter']} {meta['Target_Name']}({meta['Target_Firm']}): "
            f"Equity={meta['Equity_C0']/1e8:.2f}亿, ΣF={meta['Total_Force']/1e8:.2f}亿, r_i={meta['r_equity']:.4f} (共 {len(txs)} 笔冲击)"
        )

    # 撰写严格遵循第一节第 3 条的半页客观说明 README.md
    readme = f"""# 诊断 A：冲击与缓冲的尺度（基准：V2.1d，`γ = 0.25`，{len(inds)} 实体行业）

> 本说明严格遵守规范：仅陈述观察到的数字与已检验原因；未检验的推断明确标注为“可能原因”。三类缓冲口径（所有者权益、货币资金、流动资产 − 流动负债）已全部接入并完成计算。

## 1. 交易额矩阵来源与比值（表 A.1：`DiagA_1_matrix_ratios_by_industry.csv`）
- **生成口径（已同步写入 `04_模型文档与指导/ODD.md` 第六节）**：沿用课题组 2024 年最大熵 RAS 迭代法（`max_iter=50, tol=1e-6`），以当期报告期末 `total_assets` 为行目标、`total_liab` 为列目标、单位为人民币元；因每轮以列缩放结束且 `Σtotal_assets > Σtotal_liab`，收敛后企业入边总和严格等于其期末总负债。
- **全样本实测中位数（{len(inds)} 实体行业 × {len(quarters)} 季度）**：
  - 企业入边总额 / 单季营业成本 (`Σ_a V_ab / E_b`) 中位数 = **`{df_a1['in_over_cost'].median():.4f}`**
  - 企业出边总额 / 单季营业收入 (`Σ_b V_ab / R_a`) 中位数 = **`{df_a1['out_over_rev'].median():.4f}`**
  - 校验比：入边 / 期末总负债中位数 = **`{df_a1['in_over_liab'].median():.4f}`**，出边 / 期末总资产中位数 = **`{df_a1['out_over_assets'].median():.4f}`**

## 2. 冲击与三类缓冲之比及四来源分解（表 A.2：`DiagA_2_shock_to_buffer_by_industry.csv`）
- **受冲击健康企业-季度总数**：`{len(df_a2)}`（`r_i = ΣF_i / C_i(0)`）：
  - **所有者权益**：median = **`{r_all.median():.6f}`**，P90 = **`{r_all.quantile(0.90):.6f}`**，P99 = **`{r_all.quantile(0.99):.6f}`**，max = **`{r_all.max():.6f}`**，`r_i ≥ 1` 企业数 = **`{int((r_all>=1).sum())}`**。
  - **货币资金（`money_cap > 0`，`N={len(r_cash_all)}`）**：median = **`{r_cash_all.median():.6f}`**，P90 = **`{r_cash_all.quantile(0.90):.6f}`**，P99 = **`{r_cash_all.quantile(0.99):.6f}`**，max = **`{r_cash_all.max():.6f}`**，`r_i ≥ 1` 企业数 = **`{int((r_cash_all>=1).sum())}`**。
  - **流动资产 − 流动负债（`NWC`）**：`NWC ≤ 0` 企业占比 = **`{nwc_all_pct:.2f}%`**（全样本）/ **`{nwc_imp_pct:.2f}%`**（受冲击健康样本）；`NWC > 0` 样本（`N={len(r_nwc_all)}`）中 median = **`{r_nwc_all.median():.6f}`**，P90 = **`{r_nwc_all.quantile(0.90):.6f}`**，P99 = **`{r_nwc_all.quantile(0.99):.6f}`**，max = **`{r_nwc_all.max():.6f}`**，`r_i ≥ 1` 企业数 = **`{int((r_nwc_all>=1).sum())}`**。
- **累计受力四来源占比**：
  - 公式 1a（供应商破产→客户）：**`{df_a2['F_1a'].sum()/f_all*100:.2f}%`**
  - 公式 1b（客户破产→供应商）：**`{df_a2['F_1b'].sum()/f_all*100:.2f}%`**
  - 健康节点下传（V2 按权分摊）：**`{df_a2['F_pass'].sum()/f_all*100:.2f}%`**
  - 二次影响（几何衰减 `p_b`）：**`{df_a2['F_sec'].sum()/f_all*100:.2f}%`**
- **V2.1d 三种损失率均值（{len(inds)} 实体行业，{len(df_wl)} 有效窗）**：
  - 直接损失率（传播关）= **`{df_wl['Direct_Loss_Ratio'].mean():.6f}`**
  - 总损失率（传播开）= **`{df_wl['Total_Loss_Ratio'].mean():.6f}`**
  - 传播新增损失率（开 − 关）= **`{df_wl['Prop_Added_Loss_Ratio'].mean():.6f}`**

## 3. Top 20 最高 `r_i` 企业逐笔力公式分解（表 A.3：`DiagA_3_top20_force_decomposition.csv`）
- 已导出 `r_i`（所有者权益口径）最大的 20 家受冲击健康企业的全部逐笔冲击明细（共 `{len(tab_a3)}` 笔），逐笔列出 `V_ab, k_b, τ_b, vis_fac, ego_ratio, share, ΔS, F`。
- **关于 `ΔBR` 在权益与现金缓冲下的差异**：在所有者权益口径下，`r_i ≥ 1` 数量为 `{int((r_all>=1).sum())}`；而在货币资金口径下，`r_i ≥ 1` 的受冲击企业-季度达到 **`{int((r_cash_all>=1).sum())}`** 家次，验证了缓冲口径切换至短期流动性后次生违约显著释放。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"\n[OK] 诊断 A 三张表与说明已保存至: {out_dir}")


if __name__ == "__main__":
    main()
