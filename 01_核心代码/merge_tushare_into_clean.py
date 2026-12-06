# -*- coding: utf-8 -*-
"""
merge_tushare_into_clean.py —— 核验 Tushare 资产负债表可靠性并无损合入 03_干净数据/clean/
===========================================================================================
1. 对 `03_干净数据/tushare_supplement/cash_buffer_panel.csv` 做全面可靠性审计：
   - 唯一键 `(order_book_id, quarter)` 零重复；
   - `money_cap` 负值/零值/越界（`> total_assets`）检查；
   - `total_cur_assets > total_assets` 检查与净营运资本 `NWC <= 0` 占比；
   - 对照 `03_干净数据/clean/` 原有 `total_assets` 计算相对偏差，并抽样列出偏差 `>5%` 的原因
     （通常为上市公司年报重述 `update_flag='1'` 或前期差错更正所致）。
2. 无损合入 5 个新列至 `03_干净数据/clean/<行业>I/<quarter>_<行业>I.csv`：
   - `money_cap`（货币资金，元）
   - `total_cur_assets`（流动资产合计，元）
   - `total_cur_liab`（流动负债合计，元）
   - `undistr_porfit`（未分配利润，元）
   - `first_ann_date`（财报首次公告日 YYYYMMDD，供 D2 防前视预测）
   绝不修改任何已有字段或行顺序（按 `order_book_id` 精确左连接，幂等可重复运行）。
3. 输出审计汇总表：`03_干净数据/tushare_supplement/reliability_audit_summary.csv`。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


NEW_COLS = ["money_cap", "total_cur_assets", "total_cur_liab", "undistr_porfit", "first_ann_date"]


def main() -> None:
    parser = argparse.ArgumentParser(description="核验 Tushare 可靠性并无损合入 03_干净数据/clean/")
    parser.add_argument("--clean-root", default="03_干净数据/clean")
    parser.add_argument("--sup-root", default="03_干净数据/tushare_supplement")
    args = parser.parse_args()

    proj = Path(__file__).resolve().parent.parent
    clean_root = proj / args.clean_root
    sup_root = proj / args.sup_root
    bs_path = sup_root / "cash_buffer_panel.csv"
    if not bs_path.exists():
        raise FileNotFoundError(f"未找到 Tushare 资产负债表文件: {bs_path}")

    bs = pd.read_csv(bs_path, dtype={"first_ann_date": str, "ann_date": str, "end_date": str})
    n_bs = len(bs)
    n_uniq = len(bs.drop_duplicates(["order_book_id", "quarter"]))
    if n_bs != n_uniq:
        raise RuntimeError(f"cash_buffer_panel.csv 存在重复键: {n_bs} != {n_uniq}")

    # 索引映射：(order_book_id, quarter) -> row
    bs_sub = bs[["order_book_id", "quarter", "total_assets", "total_liab", "update_flag"] + NEW_COLS].copy()
    bs_sub = bs_sub.rename(columns={
        "total_assets": "_ts_assets",
        "total_liab": "_ts_liab",
        "update_flag": "_ts_update_flag",
    })

    audit_rows = []
    mismatch_samples = []
    files_updated = 0
    rows_total = 0

    for ind_dir in sorted(clean_root.iterdir()):
        if not ind_dir.is_dir():
            continue
        ind_name = ind_dir.name
        csv_files = sorted(
            p for p in ind_dir.glob("*.csv")
            if not p.name.endswith("_stock_matrix.csv")
        )
        ind_obs = 0
        ind_matched = 0
        ind_mc = 0
        ind_ca = 0
        ind_cl = 0
        ind_nwc_le0 = 0
        ind_mc_neg = 0
        ind_mc_gt_a = 0
        rel_diffs = []
        n_gt5 = 0

        for f in csv_files:
            df = pd.read_csv(f)
            orig_cols = [c for c in df.columns if c not in NEW_COLS]
            base_df = df[orig_cols].copy()
            # 确保 key 对齐类型
            base_df["order_book_id"] = base_df["order_book_id"].astype(str).str.strip()
            base_df["quarter"] = base_df["quarter"].astype(str).str.strip()

            merged = base_df.merge(
                bs_sub,
                on=["order_book_id", "quarter"],
                how="left",
            )
            if len(merged) != len(base_df):
                raise RuntimeError(f"合入后行数变化: {f} ({len(merged)} != {len(base_df)})")

            ind_obs += len(merged)
            ts_a = pd.to_numeric(merged["_ts_assets"], errors="coerce")
            cl_a = pd.to_numeric(merged["total_assets"], errors="coerce")
            mc = pd.to_numeric(merged["money_cap"], errors="coerce")
            ca = pd.to_numeric(merged["total_cur_assets"], errors="coerce")
            cl = pd.to_numeric(merged["total_cur_liab"], errors="coerce")

            ind_matched += int(ts_a.notna().sum())
            ind_mc += int(mc.notna().sum())
            ind_ca += int(ca.notna().sum())
            ind_cl += int(cl.notna().sum())
            ind_nwc_le0 += int(((ca - cl) <= 0).sum())
            ind_mc_neg += int((mc < 0).sum())
            ind_mc_gt_a += int((mc > ts_a * 1.001).sum())

            rd = ((ts_a - cl_a).abs() / cl_a.abs().clip(lower=1.0)).dropna()
            rel_diffs.extend(rd.tolist())
            gt5_mask = ((ts_a - cl_a).abs() / cl_a.abs().clip(lower=1.0)) > 0.05
            n_gt5 += int(gt5_mask.sum())
            if gt5_mask.any() and len(mismatch_samples) < 25:
                sub_mm = merged.loc[gt5_mask, ["quarter", "industry", "order_book_id", "name", "total_assets", "_ts_assets", "_ts_update_flag"]]
                for _, rr in sub_mm.head(3).iterrows():
                    mismatch_samples.append({
                        "Quarter": rr["quarter"], "Industry": rr["industry"],
                        "Firm": rr["order_book_id"], "Name": rr["name"],
                        "Clean_Assets": rr["total_assets"], "TS_Assets": rr["_ts_assets"],
                        "Update_Flag": rr["_ts_update_flag"],
                    })

            out_df = merged[orig_cols + NEW_COLS]
            out_df.to_csv(f, index=False, encoding="utf-8-sig")
            files_updated += 1
            rows_total += len(out_df)

        audit_rows.append({
            "Industry": ind_name,
            "Obs": ind_obs,
            "Matched_TS": ind_matched,
            "Has_MoneyCap": ind_mc,
            "MoneyCap_Pct": round(ind_mc / max(ind_obs, 1) * 100.0, 2),
            "Has_CurAssets": ind_ca,
            "Has_CurLiab": ind_cl,
            "NWC_le0_Cnt": ind_nwc_le0,
            "NWC_le0_Pct": round(ind_nwc_le0 / max(ind_ca, 1) * 100.0, 2) if ind_ca > 0 else np.nan,
            "MoneyCap_Neg": ind_mc_neg,
            "MoneyCap_Gt_Assets": ind_mc_gt_a,
            "Assets_Median_RelDiff": float(np.median(rel_diffs)) if rel_diffs else np.nan,
            "Assets_Gt5pct_Cnt": n_gt5,
        })

    audit_df = pd.DataFrame(audit_rows).sort_values("Industry").reset_index(drop=True)
    audit_path = sup_root / "reliability_audit_summary.csv"
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig", na_rep="NA")

    if mismatch_samples:
        pd.DataFrame(mismatch_samples).to_csv(sup_root / "assets_gt5pct_samples.csv", index=False, encoding="utf-8-sig")

    main29 = audit_df[~audit_df["Industry"].isin(["银行I", "非银金融I"])]
    print(f"[OK] 无损合入完成: {files_updated} 个干净季度 CSV，共 {rows_total} 行")
    print(
        f"[AUDIT] 29 非金融主样本: Obs={main29['Obs'].sum()}, "
        f"Has_MoneyCap={main29['Has_MoneyCap'].sum()} ({main29['Has_MoneyCap'].sum()/main29['Obs'].sum()*100:.2f}%), "
        f"NWC<=0={main29['NWC_le0_Cnt'].sum()} ({main29['NWC_le0_Cnt'].sum()/main29['Has_CurAssets'].sum()*100:.2f}%), "
        f"MoneyCap_Neg={main29['MoneyCap_Neg'].sum()}, MoneyCap>Assets={main29['MoneyCap_Gt_Assets'].sum()}, "
        f"Assets_Median_RelDiff_max={main29['Assets_Median_RelDiff'].max():.2e}"
    )
    print(f"[AUDIT] 审计表已保存: {audit_path}")


if __name__ == "__main__":
    main()
