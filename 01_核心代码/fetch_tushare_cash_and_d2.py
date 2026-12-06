# -*- coding: utf-8 -*-
"""
fetch_tushare_cash_and_d2.py —— 拉取 Tushare 资产负债表子项（现金缓冲）与 D2 外部验证基础数据
============================================================================================
功能说明：
1. 严格遵循导师补充指导第 3 节（现金缓冲）与 D2（外部困境事件验证）的数据需求：
   - 资产负债表科目：`money_cap`（货币资金）、`total_cur_assets`（流动资产）、
     `total_cur_liab`（流动负债）、`total_assets`、`total_liab`、`total_hldr_eqy_exc_min_int`、
     `ann_date`、`f_ann_date`、`report_type`、`update_flag`。
   - 可选 `--include-d2`：同步拉取 `stock_basic`、`namechange`（ST/*ST 更名历史）与季末 `daily_basic`（市值）。
2. 双模式支持：
   - `--mode vip`  （推荐，适合 5,000 / 15,000 积分账户）：调用 `balancesheet_vip(period=...)`，
     19 个季度仅需 19 次请求，几秒内拿全全市场合并报表。
   - `--mode basic`（兼容 120 积分基础账户）：按 `03_干净数据/clean/` 中的股票列表逐只调用
     `balancesheet(ts_code=...)`，内置限速（`--sleep`）、指数退避重试与断点续传缓存。
3. 严格去重与防前视规则：
   - 仅保留合并报表（`report_type == "1"`）；
   - 先按 `(ts_code, end_date)` 提取 `first_ann_date = min(ann_date)`（供 D2 防前视预测）；
   - 再按 `update_flag` 降序（更正后 `'1'` 优先于 `'0'`）、`f_ann_date` 降序、`ann_date` 降序去重。
4. 自动与 `03_干净数据/clean/` 全量 31 行业-季度面板做代码与总资产口径核验，输出：
   - `03_干净数据/tushare_supplement/cash_buffer_panel.csv`
   - `03_干净数据/tushare_supplement/coverage_report.csv`

安全约束：
- Token 仅从环境变量 `TUSHARE_TOKEN` 或 `--token` 参数读取，绝不硬编码在代码中。

用法示例（PowerShell）：
  $env:TUSHARE_TOKEN="你的token"
  # 15000 积分一日体验账户（推荐：一次拉完现金缓冲 + D2 所需 ST/市值数据）
  python 01_核心代码/fetch_tushare_cash_and_d2.py --mode vip --include-d2

  # 120 积分普通账户（仅拉现金缓冲所需 3 个科目，约需 20~35 分钟，支持断点续传）
  python 01_核心代码/fetch_tushare_cash_and_d2.py --mode basic --sleep 0.35
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


QUARTERS: List[str] = [
    "2021q1", "2021q2", "2021q3", "2021q4",
    "2022q1", "2022q2", "2022q3", "2022q4",
    "2023q1", "2023q2", "2023q3", "2023q4",
    "2024q1", "2024q2", "2024q3", "2024q4",
    "2025q1", "2025q2", "2025q3",
]

QUARTER_TO_ENDDATE: Dict[str, str] = {
    f"{y}q{q}": f"{y}{m}"
    for y in range(2021, 2026)
    for q, m in [(1, "0331"), (2, "0630"), (3, "0930"), (4, "1231")]
    if not (y == 2025 and q == 4)
}
ENDDATE_TO_QUARTER: Dict[str, str] = {v: k for k, v in QUARTER_TO_ENDDATE.items()}

BS_FIELDS = (
    "ts_code,ann_date,f_ann_date,end_date,report_type,comp_type,update_flag,"
    "money_cap,total_cur_assets,total_cur_liab,total_assets,total_liab,total_hldr_eqy_exc_min_int"
)


def obid_to_tscode(obid: str) -> str:
    """将 000012.XSHE / 600585.XSHG 转为 Tushare ts_code (000012.SZ / 600585.SH)。"""
    code, _, exch = str(obid).strip().partition(".")
    exch_u = exch.upper()
    if exch_u == "XSHE":
        return f"{code}.SZ"
    if exch_u == "XSHG":
        return f"{code}.SH"
    if exch_u in ("BSE", "XBEJ", "BJ"):
        return f"{code}.BJ"
    return str(obid).strip()


def tscode_to_obid(ts_code: str) -> str:
    """将 Tushare ts_code (000012.SZ / 600585.SH) 转为 order_book_id (000012.XSHE / 600585.XSHG)。"""
    code, _, exch = str(ts_code).strip().partition(".")
    exch_u = exch.upper()
    if exch_u == "SZ":
        return f"{code}.XSHE"
    if exch_u == "SH":
        return f"{code}.XSHG"
    if exch_u == "BJ":
        return f"{code}.BJ"
    return str(ts_code).strip()


def _call_with_retry(fn: Callable, max_retries: int = 5, base_wait: float = 2.0, **kwargs) -> pd.DataFrame:
    """带指数退避限速保护的 API 调用封装。"""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            df = fn(**kwargs)
            return df if df is not None else pd.DataFrame()
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            # 积分/限流错误适当等待更久
            wait = base_wait * (2 ** attempt)
            if "每分钟" in msg or "频次" in msg or "limit" in msg.lower():
                wait = max(wait, 15.0 * (attempt + 1))
            print(f"[WARN] 调用失败 ({attempt + 1}/{max_retries}): {msg} -> {wait:.1f}s 后重试")
            time.sleep(wait)
    raise RuntimeError(f"连续 {max_retries} 次调用失败，最后错误: {last_err}")


def load_clean_panel_index(clean_root: Path) -> Tuple[pd.DataFrame, List[str]]:
    """扫描 03_干净数据/clean/ 全量 31 行业-季度面板，得到需对齐的企业-季度清单。"""
    rows = []
    for ind_dir in sorted(clean_root.iterdir()):
        if not ind_dir.is_dir():
            continue
        for q in QUARTERS:
            f = ind_dir / f"{q}_{ind_dir.name}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f, usecols=["quarter", "industry", "order_book_id", "name", "total_assets", "total_liab"])
            rows.append(df)
    if not rows:
        raise FileNotFoundError(f"在 {clean_root} 未扫描到任何干净季度数据文件")
    panel = pd.concat(rows, ignore_index=True)
    panel["ts_code"] = panel["order_book_id"].map(obid_to_tscode)
    ts_codes = sorted(panel["ts_code"].dropna().unique().tolist())
    return panel, ts_codes


def fetch_balancesheet_vip(pro, sleep_sec: float) -> pd.DataFrame:
    """VIP 模式：按报告期一次性拉取全市场合并资产负债表（19 次请求）。"""
    parts = []
    for q in QUARTERS:
        period = QUARTER_TO_ENDDATE[q]
        print(f"[VIP] 拉取 balancesheet_vip period={period} ({q}) ...")
        # 优先传 report_type='1' 仅拉合并报表
        df = _call_with_retry(
            pro.balancesheet_vip,
            period=period,
            report_type="1",
            fields=BS_FIELDS,
        )
        print(f"      -> 获得 {len(df)} 行")
        if not df.empty:
            parts.append(df)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fetch_balancesheet_basic(
    pro,
    ts_codes: List[str],
    ckpt_dir: Path,
    sleep_sec: float,
    save_every: int = 100,
) -> pd.DataFrame:
    """基础 120 积分模式：按 ts_code 逐只拉取并持久化断点缓存。"""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_parts_dir = ckpt_dir / "basic_chunks"
    raw_parts_dir.mkdir(parents=True, exist_ok=True)
    done_file = ckpt_dir / "done_ts_codes.txt"

    done_set = set()
    if done_file.exists():
        done_set = {x.strip() for x in done_file.read_text(encoding="utf-8").splitlines() if x.strip()}

    todo = [c for c in ts_codes if c not in done_set]
    print(f"[BASIC] 目标股票 {len(ts_codes)} 只，已完成 {len(done_set)} 只，待拉取 {len(todo)} 只（sleep={sleep_sec}s）")

    buf: List[pd.DataFrame] = []
    newly_done: List[str] = []
    chunk_idx = len(list(raw_parts_dir.glob("chunk_*.csv")))

    def _flush() -> None:
        nonlocal chunk_idx, buf, newly_done
        if buf:
            out_chunk = raw_parts_dir / f"chunk_{chunk_idx:04d}.csv"
            pd.concat(buf, ignore_index=True).to_csv(out_chunk, index=False, encoding="utf-8-sig")
            chunk_idx += 1
            buf = []
        if newly_done:
            with open(done_file, "a", encoding="utf-8") as f:
                for code in newly_done:
                    f.write(code + "\n")
            newly_done = []

    for i, code in enumerate(todo, 1):
        df = _call_with_retry(
            pro.balancesheet,
            ts_code=code,
            start_date="20210101",
            end_date="20251031",
            report_type="1",
            fields=BS_FIELDS,
        )
        if not df.empty:
            buf.append(df)
        newly_done.append(code)
        if i % 25 == 0 or i == len(todo):
            print(f"      进度: {i}/{len(todo)} ({i / len(todo) * 100:.1f}%)")
        if len(newly_done) >= save_every or i == len(todo):
            _flush()
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    all_chunks = sorted(raw_parts_dir.glob("chunk_*.csv"))
    return pd.concat([pd.read_csv(p, dtype={"end_date": str, "ann_date": str, "f_ann_date": str, "report_type": str, "update_flag": str}) for p in all_chunks], ignore_index=True) if all_chunks else pd.DataFrame()


def clean_and_dedup_balancesheet(raw_df: pd.DataFrame) -> pd.DataFrame:
    """过滤合并报表、计算首次公告日 first_ann_date、按更新标记去重。"""
    if raw_df.empty:
        return raw_df
    df = raw_df.copy()
    for col in ["ts_code", "end_date", "ann_date", "f_ann_date", "report_type", "update_flag"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace({"nan": "", "None": ""})
        else:
            df[col] = ""

    # 仅保留 2021Q1-2025Q3 季末合并报表
    df["end_date"] = df["end_date"].str.slice(0, 8)
    df = df[df["end_date"].isin(ENDDATE_TO_QUARTER.keys())].copy()
    if "report_type" in df.columns and (df["report_type"] != "").any():
        df = df[df["report_type"].isin(["1", "1.0"])].copy()

    # 记录每份财报的最早公告日期（供 D2 防前视偏差使用）
    valid_ann = df["ann_date"].where(df["ann_date"].str.len() == 8, "99999999")
    df["_ann_for_min"] = valid_ann
    first_ann = (
        df.groupby(["ts_code", "end_date"], as_index=False)["_ann_for_min"]
        .min()
        .rename(columns={"_ann_for_min": "first_ann_date"})
    )
    first_ann["first_ann_date"] = first_ann["first_ann_date"].replace("99999999", "")

    # 按 update_flag ('1' 优先于 '0')、f_ann_date、ann_date 降序取最新更正版
    df["_upd_rank"] = df["update_flag"].isin(["1", "1.0"]).astype(int)
    df = df.sort_values(
        by=["ts_code", "end_date", "_upd_rank", "f_ann_date", "ann_date"],
        ascending=[True, True, False, False, False],
    )
    dedup = df.drop_duplicates(subset=["ts_code", "end_date"], keep="first").copy()
    dedup = dedup.drop(columns=["_ann_for_min", "_upd_rank"], errors="ignore")
    dedup = dedup.merge(first_ann, on=["ts_code", "end_date"], how="left")

    dedup["quarter"] = dedup["end_date"].map(ENDDATE_TO_QUARTER)
    dedup["order_book_id"] = dedup["ts_code"].map(tscode_to_obid)

    num_cols = [
        "money_cap", "total_cur_assets", "total_cur_liab",
        "total_assets", "total_liab", "total_hldr_eqy_exc_min_int",
    ]
    for c in num_cols:
        if c in dedup.columns:
            dedup[c] = pd.to_numeric(dedup[c], errors="coerce")

    keep_cols = [
        "order_book_id", "ts_code", "quarter", "end_date",
        "first_ann_date", "ann_date", "f_ann_date", "update_flag",
        "money_cap", "total_cur_assets", "total_cur_liab",
        "total_assets", "total_liab", "total_hldr_eqy_exc_min_int",
    ]
    return dedup[[c for c in keep_cols if c in dedup.columns]].sort_values(["quarter", "order_book_id"]).reset_index(drop=True)


def verify_and_save_coverage(panel_idx: pd.DataFrame, bs_clean: pd.DataFrame, out_dir: Path) -> None:
    """对齐 03_干净数据/clean/ 全样本并输出分行业覆盖率及总资产口径交叉核验表。"""
    merged = panel_idx.merge(
        bs_clean,
        on=["order_book_id", "quarter"],
        how="left",
        suffixes=("_clean", "_ts"),
    )
    # 总资产相对偏差核验（排查口径或单位不一致）
    denom = merged["total_assets_clean"].abs().clip(lower=1.0)
    merged["assets_rel_diff"] = (merged["total_assets_ts"] - merged["total_assets_clean"]).abs() / denom
    merged["has_money_cap"] = merged["money_cap"].notna()
    merged["has_cur_assets"] = merged["total_cur_assets"].notna()
    merged["has_cur_liab"] = merged["total_cur_liab"].notna()

    cov_rows = []
    for ind, grp in merged.groupby("industry"):
        cov_rows.append({
            "Industry": ind,
            "Clean_Obs": int(len(grp)),
            "Matched_TS_Obs": int(grp["total_assets_ts"].notna().sum()),
            "Has_MoneyCap": int(grp["has_money_cap"].sum()),
            "MoneyCap_Cov_Pct": round(float(grp["has_money_cap"].mean() * 100.0), 2),
            "Has_CurAssets": int(grp["has_cur_assets"].sum()),
            "Has_CurLiab": int(grp["has_cur_liab"].sum()),
            "Assets_Median_RelDiff": float(grp["assets_rel_diff"].median()) if grp["assets_rel_diff"].notna().any() else np.nan,
            "Assets_Gt5pct_Mismatch": int((grp["assets_rel_diff"] > 0.05).sum()),
        })
    cov_df = pd.DataFrame(cov_rows).sort_values("Industry").reset_index(drop=True)
    cov_df.to_csv(out_dir / "coverage_report.csv", index=False, encoding="utf-8-sig")

    tot_obs = len(merged)
    mc_obs = int(merged["has_money_cap"].sum())
    print(f"[CHECK] 全样本对齐覆盖率: money_cap {mc_obs}/{tot_obs} ({mc_obs / max(tot_obs, 1) * 100:.2f}%)")
    print(f"[CHECK] 覆盖率明细已保存: {out_dir / 'coverage_report.csv'}")


def fetch_d2_extras(pro, ts_codes: List[str], out_dir: Path, sleep_sec: float) -> None:
    """拉取 D2 外部验证所需的股票列表、ST/*ST 更名记录及季末市值。"""
    print("[D2] 1/3 拉取 stock_basic (含在市/退市/暂停上市) ...")
    sb_parts = []
    for status in ("L", "D", "P"):
        df_s = _call_with_retry(
            pro.stock_basic,
            list_status=status,
            fields="ts_code,symbol,name,area,industry,market,list_status,list_date,delist_date,is_hs",
        )
        if not df_s.empty:
            sb_parts.append(df_s)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    if sb_parts:
        sb = pd.concat(sb_parts, ignore_index=True).drop_duplicates("ts_code")
        sb.to_csv(out_dir / "stock_basic.csv", index=False, encoding="utf-8-sig")
        print(f"      -> stock_basic.csv ({len(sb)} 行)")

    print("[D2] 2/3 拉取 namechange (ST / *ST 更名历史) ...")
    # 按样本股票分段批量或单期全量拉取：namechange 支持 ts_code 或 start_date/end_date
    nc_parts = []
    batch_size = 50
    for start in range(0, len(ts_codes), batch_size):
        batch = ",".join(ts_codes[start:start + batch_size])
        df_n = _call_with_retry(
            pro.namechange,
            ts_code=batch,
            fields="ts_code,name,start_date,end_date,ann_date,change_reason",
        )
        if not df_n.empty:
            nc_parts.append(df_n)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    if nc_parts:
        nc = pd.concat(nc_parts, ignore_index=True).drop_duplicates()
        nc["order_book_id"] = nc["ts_code"].map(tscode_to_obid)
        nc.to_csv(out_dir / "namechange_st.csv", index=False, encoding="utf-8-sig")
        print(f"      -> namechange_st.csv ({len(nc)} 行)")

    print("[D2] 3/3 拉取各季度末最后一个交易日 daily_basic (总市值/流通市值，供 Altman Z 使用) ...")
    cal = _call_with_retry(pro.trade_cal, exchange="SSE", start_date="20210101", end_date="20251015", is_open="1")
    open_days = sorted(cal["cal_date"].astype(str).tolist()) if not cal.empty else []
    db_parts = []
    for q in QUARTERS:
        end_d = QUARTER_TO_ENDDATE[q]
        cand = [d for d in open_days if d <= end_d]
        if not cand:
            continue
        tdate = cand[-1]
        df_d = _call_with_retry(
            pro.daily_basic,
            trade_date=tdate,
            fields="ts_code,trade_date,close,pe_ttm,pb,total_mv,circ_mv",
        )
        if not df_d.empty:
            df_d["quarter"] = q
            db_parts.append(df_d)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    if db_parts:
        db = pd.concat(db_parts, ignore_index=True)
        db["order_book_id"] = db["ts_code"].map(tscode_to_obid)
        db.to_csv(out_dir / "daily_basic_qend.csv", index=False, encoding="utf-8-sig")
        print(f"      -> daily_basic_qend.csv ({len(db)} 行)")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Tushare 拉取现金缓冲（货币资金/流动资产/流动负债）与 D2 验证数据")
    parser.add_argument("--token", default=None, help="Tushare token（不传则自动读取环境变量 TUSHARE_TOKEN）")
    parser.add_argument("--http-url", default=None, help="可选中转接口地址（不传则读取环境变量 TUSHARE_HTTP_URL）")
    parser.add_argument("--mode", default="vip", choices=["vip", "basic"],
                        help="vip=balancesheet_vip 按季度全市场拉取(19次, 需5000+积分); basic=按股票逐只限速拉取(120积分可用)")
    parser.add_argument("--sleep", type=float, default=None,
                        help="每次请求间隔秒数（默认 vip=0.15s，basic=0.35s）")
    parser.add_argument("--include-d2", action="store_true",
                        help="同步拉取 D2 外部验证所需的 stock_basic / namechange / 季末 daily_basic（建议在 VIP 模式下开启）")
    parser.add_argument("--clean-root", default="03_干净数据/clean")
    parser.add_argument("--out-dir", default="03_干净数据/tushare_supplement")
    args = parser.parse_args()

    token = args.token or os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        print("[ERROR] 未检测到 Tushare Token。请先在 PowerShell 设置：$env:TUSHARE_TOKEN=\"你的token\"，或传入 --token。", file=sys.stderr)
        sys.exit(2)

    try:
        import tushare as ts
    except ImportError:
        print("[ERROR] 当前 Python 环境未安装 tushare，请先执行：pip install tushare", file=sys.stderr)
        sys.exit(2)

    proj = Path(__file__).resolve().parent.parent
    clean_root = proj / args.clean_root
    out_dir = proj / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sleep_sec = args.sleep if args.sleep is not None else (0.15 if args.mode == "vip" else 0.35)

    print(f"[INIT] 扫描干净样本索引: {clean_root}")
    panel_idx, ts_codes = load_clean_panel_index(clean_root)
    print(f"[INIT] 共 {len(ts_codes)} 只唯一 A 股标的，{len(panel_idx)} 条行业-季度观测")

    pro = ts.pro_api(token)
    http_url = args.http_url or os.environ.get("TUSHARE_HTTP_URL", "").strip()
    if http_url:
        pro._DataApi__http_url = http_url
        print(f"[INIT] 已配置中转地址: {http_url}")

    t0 = time.time()
    if args.mode == "vip":
        raw_bs = fetch_balancesheet_vip(pro, sleep_sec=sleep_sec)
    else:
        raw_bs = fetch_balancesheet_basic(pro, ts_codes=ts_codes, ckpt_dir=out_dir / "_ckpt", sleep_sec=sleep_sec)

    bs_clean = clean_and_dedup_balancesheet(raw_bs)
    out_bs = out_dir / "cash_buffer_panel.csv"
    bs_clean.to_csv(out_bs, index=False, encoding="utf-8-sig")
    print(f"[OK] 去重后资产负债表已保存: {out_bs} ({len(bs_clean)} 行，耗时 {time.time() - t0:.1f}s)")

    verify_and_save_coverage(panel_idx, bs_clean, out_dir)

    if args.include_d2:
        fetch_d2_extras(pro, ts_codes=ts_codes, out_dir=out_dir, sleep_sec=sleep_sec)

    print("[DONE] 数据拉取与核验全部完成。")


if __name__ == "__main__":
    main()
