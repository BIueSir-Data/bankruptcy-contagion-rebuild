# -*- coding: utf-8 -*-
"""
fetch_tushare_full_bundle.py —— Tushare 15000 积分中转全量取数脚本（直连 HTTP + 分页 + 分阶段）
======================================================================================================
针对中转接口 `http://tus.sxdata.top/tu_share/` 的关键加固：
  1. **修复 Tushare SDK 静默 0 行缺陷**：直接通过 `requests.post` 请求并调用 `res.raise_for_status()`，
     任何 HTTP 4xx/5xx 或历史已知有数据期次返回 0 行均显式抛错并触发 60s 退避重试，绝不静默丢季度；
  2. **自动分页防 9000 行截断**：对 `balancesheet_vip` / `income_vip` / `cashflow_vip` / `fina_indicator_vip`
     自动传入 `limit=9000, offset=...` 循环翻页直至完整拉取（并对已知被截断 `>=8900` 行的旧缓存自动重拉）；
  3. **严格流控合规**：两次请求最小间隔 `--sleep` 秒（默认 1.2s，约 50 次/分 <= 100 次/分上限），
     单次失败等待 `--retry-wait` 秒（默认 60s）重试，最多 `--max-retries` 次（默认 4 次）；
  4. **分阶段优先执行（`--stages core / extra / all`）**：
     - `core` ：(1) `balancesheet_vip` -> `cash_buffer_panel.csv` + `coverage_report.csv`；
                (2) D2 基础 (`trade_cal`, `stock_basic`, `namechange_st`, `daily_basic_qend`, 可选 `st` / `fina_audit`)；
                (3) 申万 2021 分类与历史成分股 (`sw2021_classify`, `sw2021_members_history`)；
                (4) 宏观与市场指数 (`macro_*`, `market_indices_daily`)。
     - `extra`：(5) `fina_indicator_vip`, `cashflow_vip`, `income_vip`。

安全规范：Token 与中转地址仅从环境变量（`TUSHARE_TOKEN` / `TUSHARE_HTTP_URL`）或 CLI 参数读取，绝不写入代码。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


DEFAULT_OFFICIAL_URL = "http://api.waditu.com/dataapi"

CLEAN_QUARTERS: List[str] = [
    f"{y}q{q}"
    for y in range(2021, 2026)
    for q in range(1, 5)
    if not (y == 2025 and q == 4)
]

ALL_PERIODS: List[str] = ["20201231"] + [
    f"{y}{m}"
    for y in range(2021, 2026)
    for m in ("0331", "0630", "0930", "1231")
]  # 21 periods: 2020Q4 .. 2025Q4

PERIOD_TO_QUARTER: Dict[str, str] = {"20201231": "2020q4"}
for _y in range(2021, 2026):
    for _q, _m in [(1, "0331"), (2, "0630"), (3, "0930"), (4, "1231")]:
        PERIOD_TO_QUARTER[f"{_y}{_m}"] = f"{_y}q{_q}"

BS_FIELDS = (
    "ts_code,ann_date,f_ann_date,end_date,report_type,comp_type,update_flag,"
    "money_cap,trad_asset,notes_receiv,accounts_receiv,receiv_financing,prepayment,"
    "inventories,total_cur_assets,total_nca,total_assets,"
    "st_borr,notes_payable,acct_payable,contract_liab,non_cur_liab_due_1y,total_cur_liab,"
    "lt_borr,bond_payable,total_ncl,total_liab,"
    "undistr_porfit,surplus_rese,total_hldr_eqy_exc_min_int,total_hldr_eqy_inc_min_int"
)

INC_FIELDS = (
    "ts_code,ann_date,f_ann_date,end_date,report_type,comp_type,update_flag,"
    "revenue,total_revenue,oper_cost,total_cogs,operate_profit,total_profit,"
    "ebit,n_income,n_income_attr_p,fin_exp,int_exp,rd_exp"
)

CF_FIELDS = (
    "ts_code,ann_date,f_ann_date,end_date,report_type,comp_type,update_flag,"
    "n_cashflow_act,n_cashflow_inv_act,n_cash_flows_fnc_act,c_cash_equ_end_period,free_cashflow"
)

FINA_IND_FIELDS = (
    "ts_code,ann_date,end_date,update_flag,"
    "current_ratio,quick_ratio,cash_ratio,debt_to_assets,"
    "roe,roa,ebit,ebitda,grossprofit_margin,netprofit_margin,"
    "working_capital,net_debt,interestdebt,ocfps"
)


def obid_to_tscode(obid: str) -> str:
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
    code, _, exch = str(ts_code).strip().partition(".")
    exch_u = exch.upper()
    if exch_u == "SZ":
        return f"{code}.XSHE"
    if exch_u == "SH":
        return f"{code}.XSHG"
    if exch_u == "BJ":
        return f"{code}.BJ"
    return str(ts_code).strip()


class RateLimitedRelayClient:
    """直连 Tushare HTTP JSON 接口客户端（带节流、60s 重试、0 行校验与自动分页）。"""

    def __init__(
        self,
        token: str,
        http_url: str,
        min_interval: float = 1.2,
        retry_wait: float = 60.0,
        max_retries: int = 4,
        timeout: int = 120,
    ):
        self.token = token
        self.http_url = (http_url or DEFAULT_OFFICIAL_URL).strip()
        self.min_interval = float(min_interval)
        self.retry_wait = float(retry_wait)
        self.max_retries = int(max_retries)
        self.timeout = int(timeout)
        self._last_ts = 0.0
        self.call_count = 0

    def _post_once(self, api_name: str, fields: str = "", **params: Any) -> pd.DataFrame:
        elapsed = time.time() - self._last_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_ts = time.time()
        self.call_count += 1

        payload = {
            "api_name": api_name,
            "token": self.token,
            "params": {k: v for k, v in params.items() if v is not None},
            "fields": fields,
        }
        res = requests.post(self.http_url, json=payload, timeout=self.timeout)
        res.raise_for_status()
        result = res.json()
        if int(result.get("code", -1)) != 0:
            raise RuntimeError(f"API[{api_name}] 返回错误 code={result.get('code')}: {result.get('msg')}")
        data = result.get("data") or {}
        cols = data.get("fields") or []
        items = data.get("items") or []
        return pd.DataFrame(items, columns=cols)

    def query(
        self,
        api_name: str,
        fields: str = "",
        expect_nonempty: bool = False,
        paginate: bool = False,
        page_limit: int = 9000,
        **params: Any,
    ) -> pd.DataFrame:
        def _run_with_retry(kw: Dict[str, Any], must_nonempty: bool) -> pd.DataFrame:
            last_err: Optional[Exception] = None
            for attempt in range(self.max_retries + 1):
                try:
                    df = self._post_once(api_name, fields=fields, **kw)
                    if must_nonempty and df.empty:
                        raise RuntimeError(f"API[{api_name}] 返回 0 行（预期非空）params={kw}")
                    return df
                except Exception as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        wait_s = min(self.retry_wait * (attempt + 1), 180.0) if "429" in str(exc) or "速度过快" in str(exc) else self.retry_wait
                        print(
                            f"[WARN] {api_name} 第 {attempt + 1}/{self.max_retries} 次失败: {exc} "
                            f"-> 等待 {wait_s:.0f}s 重试..."
                        )
                        time.sleep(wait_s)
                        self._last_ts = time.time()
                    else:
                        raise RuntimeError(f"API[{api_name}] 连续 {self.max_retries + 1} 次失败: {last_err}") from last_err
            return pd.DataFrame()

        if not paginate:
            return _run_with_retry(dict(params), expect_nonempty)

        pages: List[pd.DataFrame] = []
        offset = 0
        prev_sig: Optional[Tuple[int, str]] = None
        while True:
            kw = dict(params)
            kw["limit"] = page_limit
            kw["offset"] = offset
            chunk = _run_with_retry(kw, expect_nonempty and offset == 0)
            if chunk.empty:
                break
            sig = (len(chunk), "|".join(str(x) for x in chunk.iloc[0].tolist()[:4]))
            if prev_sig is not None and sig == prev_sig:
                print(f"[INFO] {api_name} 检测到重复分页首页（接口不支持 offset），停止翻页")
                break
            prev_sig = sig
            pages.append(chunk)
            if len(chunk) < page_limit:
                break
            offset += len(chunk)
            print(f"      -> {api_name} 触发分页继续拉取 offset={offset} (本页 {len(chunk)} 行)")
            if offset >= 90000:
                break
        return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()


def _dedup_fin_statement(raw_df: pd.DataFrame, numeric_cols: List[str], filter_report_type: bool = True) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df
    df = raw_df.copy()
    for col in ["ts_code", "end_date", "ann_date", "f_ann_date", "report_type", "update_flag"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace({"nan": "", "None": ""})
        else:
            df[col] = ""

    df["end_date"] = df["end_date"].str.slice(0, 8)
    df = df[df["end_date"].isin(PERIOD_TO_QUARTER.keys())].copy()
    if filter_report_type and (df["report_type"] != "").any():
        df = df[df["report_type"].isin(["1", "1.0"])].copy()

    valid_ann = df["ann_date"].where(df["ann_date"].str.len() == 8, "99999999")
    df["_ann_min"] = valid_ann
    first_ann = (
        df.groupby(["ts_code", "end_date"], as_index=False)["_ann_min"]
        .min()
        .rename(columns={"_ann_min": "first_ann_date"})
    )
    first_ann["first_ann_date"] = first_ann["first_ann_date"].replace("99999999", "")

    df["_upd_rank"] = df["update_flag"].isin(["1", "1.0"]).astype(int)
    df = df.sort_values(
        by=["ts_code", "end_date", "_upd_rank", "f_ann_date", "ann_date"],
        ascending=[True, True, False, False, False],
    )
    dedup = df.drop_duplicates(subset=["ts_code", "end_date"], keep="first").copy()
    dedup = dedup.drop(columns=["_ann_min", "_upd_rank"], errors="ignore")
    dedup = dedup.merge(first_ann, on=["ts_code", "end_date"], how="left")
    dedup["quarter"] = dedup["end_date"].map(PERIOD_TO_QUARTER)
    dedup["order_book_id"] = dedup["ts_code"].map(tscode_to_obid)

    for c in numeric_cols:
        if c in dedup.columns:
            dedup[c] = pd.to_numeric(dedup[c], errors="coerce")

    head = ["order_book_id", "ts_code", "quarter", "end_date", "first_ann_date", "ann_date"]
    if "f_ann_date" in dedup.columns and (dedup["f_ann_date"] != "").any():
        head.append("f_ann_date")
    for extra in ["report_type", "comp_type", "update_flag"]:
        if extra in dedup.columns and (dedup[extra] != "").any():
            head.append(extra)
    rest = [c for c in numeric_cols if c in dedup.columns]
    return dedup[head + rest].sort_values(["quarter", "order_book_id"]).reset_index(drop=True)


def load_clean_panel_index(clean_root: Path) -> pd.DataFrame:
    rows = []
    for ind_dir in sorted(clean_root.iterdir()):
        if not ind_dir.is_dir():
            continue
        for q in CLEAN_QUARTERS:
            f = ind_dir / f"{q}_{ind_dir.name}.csv"
            if f.exists():
                rows.append(pd.read_csv(f, usecols=["quarter", "industry", "order_book_id", "name", "total_assets", "total_liab"]))
    if not rows:
        raise FileNotFoundError(f"在 {clean_root} 未找到干净季度文件")
    panel = pd.concat(rows, ignore_index=True)
    panel["ts_code"] = panel["order_book_id"].map(obid_to_tscode)
    return panel


def verify_and_save_coverage(panel_idx: pd.DataFrame, bs_clean: pd.DataFrame, out_dir: Path) -> None:
    merged = panel_idx.merge(
        bs_clean,
        on=["order_book_id", "quarter"],
        how="left",
        suffixes=("_clean", "_ts"),
    )
    denom = merged["total_assets_clean"].abs().clip(lower=1.0)
    merged["assets_rel_diff"] = (merged["total_assets_ts"] - merged["total_assets_clean"]).abs() / denom

    cov_rows = []
    for ind, grp in merged.groupby("industry"):
        cov_rows.append({
            "Industry": ind,
            "Clean_Obs": int(len(grp)),
            "Matched_TS_Obs": int(grp["total_assets_ts"].notna().sum()),
            "Has_MoneyCap": int(grp["money_cap"].notna().sum()),
            "MoneyCap_Cov_Pct": round(float(grp["money_cap"].notna().mean() * 100.0), 2),
            "Has_CurAssets": int(grp["total_cur_assets"].notna().sum()),
            "Has_CurLiab": int(grp["total_cur_liab"].notna().sum()),
            "Assets_Median_RelDiff": float(grp["assets_rel_diff"].median()) if grp["assets_rel_diff"].notna().any() else np.nan,
            "Assets_Gt5pct_Mismatch": int((grp["assets_rel_diff"] > 0.05).sum()),
        })
    cov_df = pd.DataFrame(cov_rows).sort_values("Industry").reset_index(drop=True)
    cov_df.to_csv(out_dir / "coverage_report.csv", index=False, encoding="utf-8-sig")

    nonfin = merged[~merged["industry"].isin(["银行I", "非银金融I"])]
    print(
        f"[CHECK] 31行业对齐: money_cap {merged['money_cap'].notna().sum()}/{len(merged)} "
        f"({merged['money_cap'].notna().mean() * 100:.2f}%) | "
        f"29非金融主样本: money_cap {nonfin['money_cap'].notna().sum()}/{len(nonfin)} "
        f"({nonfin['money_cap'].notna().mean() * 100:.2f}%)"
    )


def _should_skip(path: Path, force: bool) -> bool:
    return (not force) and path.exists() and path.stat().st_size > 100


def fetch_vip_statement_module(
    client: RateLimitedRelayClient,
    api_name: str,
    fields: str,
    numeric_cols: List[str],
    out_path: Path,
    filter_report_type: bool = True,
    page_limit: int = 1500,
    force: bool = False,
) -> pd.DataFrame:
    if _should_skip(out_path, force):
        df = pd.read_csv(out_path, dtype={"end_date": str, "ann_date": str, "first_ann_date": str})
        print(f"[SKIP] {api_name} 已存在: {out_path.name} ({len(df)} 行)")
        return df

    parts_dir = out_path.parent / "_parts" / api_name
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts: List[pd.DataFrame] = []
    for p in ALL_PERIODS:
        p_cache = parts_dir / f"{p}.csv"
        use_cache = False
        if _should_skip(p_cache, force):
            df_c = pd.read_csv(
                p_cache,
                dtype={"end_date": str, "ann_date": str, "f_ann_date": str, "report_type": str, "update_flag": str},
            )
            if len(df_c) > 0 and not (8900 <= len(df_c) <= 9050):
                df = df_c
                use_cache = True
                print(f"[{api_name}] period={p} (复用缓存) -> {len(df)} 行")
            else:
                print(f"[{api_name}] period={p} 旧缓存行数为 {len(df_c)}（疑9000行截断或空），分页重拉...")

        if not use_cache:
            kw: Dict[str, Any] = {"period": p}
            if filter_report_type:
                kw["report_type"] = "1"
            # 20201231..20250930 为已知完整历史季报，要求非空；20251231 年报非必需，异常不阻断
            must_nonempty = (p <= "20250930")
            try:
                df = client.query(
                    api_name,
                    fields=fields,
                    expect_nonempty=must_nonempty,
                    paginate=True,
                    page_limit=page_limit,
                    **kw,
                )
            except Exception as exc:
                if p == "20251231":
                    print(f"[WARN] {api_name} period=20251231 非核心期次拉取跳过: {exc}")
                    df = pd.DataFrame()
                else:
                    raise
            print(f"[{api_name}] period={p} -> {len(df)} 行")
            if not df.empty:
                df.to_csv(p_cache, index=False, encoding="utf-8-sig")

        if not df.empty:
            parts.append(df)

    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    clean = _dedup_fin_statement(raw, numeric_cols=numeric_cols, filter_report_type=filter_report_type)
    clean.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[OK] {api_name} 已保存: {out_path.name} ({len(clean)} 行)")
    return clean


def fetch_d2_base(client: RateLimitedRelayClient, out_dir: Path, force: bool = False) -> None:
    # 1. trade_cal
    cal_path = out_dir / "trade_cal.csv"
    if _should_skip(cal_path, force):
        cal = pd.read_csv(cal_path, dtype={"cal_date": str})
        print(f"[SKIP] trade_cal.csv 已存在 ({len(cal)} 行)")
    else:
        cal = client.query(
            "trade_cal", expect_nonempty=True,
            exchange="SSE", start_date="20200101", end_date="20261231",
        )
        cal.to_csv(cal_path, index=False, encoding="utf-8-sig")
        print(f"[OK] trade_cal.csv ({len(cal)} 行)")

    # 2. stock_basic (L/D/P)
    sb_path = out_dir / "stock_basic.csv"
    if not _should_skip(sb_path, force):
        parts = []
        for st in ("L", "D", "P"):
            df_s = client.query(
                "stock_basic",
                fields="ts_code,symbol,name,area,industry,market,list_status,list_date,delist_date,is_hs",
                expect_nonempty=(st in ("L", "D")),
                paginate=True,
                list_status=st,
            )
            print(f"[stock_basic] status={st} -> {len(df_s)} 行")
            if not df_s.empty:
                parts.append(df_s)
        sb = pd.concat(parts, ignore_index=True).drop_duplicates("ts_code") if parts else pd.DataFrame()
        sb.to_csv(sb_path, index=False, encoding="utf-8-sig")
        print(f"[OK] stock_basic.csv ({len(sb)} 行)")
    else:
        print("[SKIP] stock_basic.csv 已存在")

    # 3. namechange (按年 2018-2026)
    nc_path = out_dir / "namechange_st.csv"
    if not _should_skip(nc_path, force):
        parts = []
        for yr in range(2018, 2027):
            df_n = client.query(
                "namechange",
                fields="ts_code,name,start_date,end_date,ann_date,change_reason",
                expect_nonempty=(yr <= 2025),
                paginate=True,
                start_date=f"{yr}0101",
                end_date=f"{yr}1231",
            )
            print(f"[namechange] {yr} -> {len(df_n)} 行")
            if not df_n.empty:
                parts.append(df_n)
        nc = pd.concat(parts, ignore_index=True).drop_duplicates() if parts else pd.DataFrame()
        if not nc.empty:
            nc["order_book_id"] = nc["ts_code"].map(tscode_to_obid)
        nc.to_csv(nc_path, index=False, encoding="utf-8-sig")
        print(f"[OK] namechange_st.csv ({len(nc)} 行)")
    else:
        print("[SKIP] namechange_st.csv 已存在")

    # 4. daily_basic（季末及 4 月底年报时点市值）
    db_path = out_dir / "daily_basic_qend.csv"
    if not _should_skip(db_path, force):
        open_days = sorted(cal.loc[cal["is_open"].astype(str).isin(["1", "1.0"]), "cal_date"].astype(str).tolist())
        target_dates: List[Tuple[str, str]] = []
        for p in ALL_PERIODS:
            if p > "20251231":
                continue
            q_name = PERIOD_TO_QUARTER[p]
            cand = [d for d in open_days if d <= p]
            if cand:
                target_dates.append((q_name, cand[-1]))
        for yr in range(2021, 2026):
            ann_end = f"{yr}0430"
            cand = [d for d in open_days if d <= ann_end]
            if cand:
                target_dates.append((f"{yr}_apr30", cand[-1]))

        db_parts_dir = out_dir / "_parts" / "daily_basic"
        db_parts_dir.mkdir(parents=True, exist_ok=True)
        parts = []
        for tag, tdate in target_dates:
            p_cache = db_parts_dir / f"{tag}.csv"
            if _should_skip(p_cache, force):
                df_d = pd.read_csv(p_cache, dtype={"trade_date": str})
                print(f"[daily_basic] {tag} ({tdate}) (缓存) -> {len(df_d)} 行")
            else:
                df_d = client.query(
                    "daily_basic",
                    fields="ts_code,trade_date,close,turnover_rate,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,total_share,float_share,total_mv,circ_mv",
                    expect_nonempty=True,
                    paginate=True,
                    page_limit=3000,
                    trade_date=tdate,
                )
                print(f"[daily_basic] {tag} ({tdate}) -> {len(df_d)} 行")
                if not df_d.empty:
                    df_d["snapshot_tag"] = tag
                    df_d.to_csv(p_cache, index=False, encoding="utf-8-sig")
            if not df_d.empty:
                parts.append(df_d)
        db = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if not db.empty:
            db["order_book_id"] = db["ts_code"].map(tscode_to_obid)
        db.to_csv(db_path, index=False, encoding="utf-8-sig")
        print(f"[OK] daily_basic_qend.csv ({len(db)} 行)")
    else:
        print("[SKIP] daily_basic_qend.csv 已存在")

    # 5. 可选 D2 增强探测：st 与 fina_audit（非致命）
    st_path = out_dir / "st_latest_snapshot.csv"
    if not _should_skip(st_path, force):
        try:
            open_days = sorted(cal.loc[cal["is_open"].astype(str).isin(["1", "1.0"]), "cal_date"].astype(str).tolist())
            today_str = time.strftime("%Y%m%d")
            past_open = [d for d in open_days if d <= today_str]
            for d in reversed(past_open[-5:]):
                df_st = client.query("st", expect_nonempty=False, trade_date=d)
                if not df_st.empty:
                    df_st.to_csv(st_path, index=False, encoding="utf-8-sig")
                    print(f"[OK] st_latest_snapshot.csv ({d}, {len(df_st)} 行)")
                    break
        except Exception as exc:
            print(f"[INFO] st 探测跳过（非致命）: {exc}")

    audit_path = out_dir / "fina_audit_annual.csv"
    if not _should_skip(audit_path, force):
        try:
            a_parts = []
            for yr in range(2020, 2026):
                df_a = client.query("fina_audit", expect_nonempty=False, paginate=True, period=f"{yr}1231")
                print(f"[fina_audit] {yr}1231 -> {len(df_a)} 行")
                if not df_a.empty:
                    a_parts.append(df_a)
            if a_parts:
                au = pd.concat(a_parts, ignore_index=True).drop_duplicates()
                au["order_book_id"] = au["ts_code"].map(tscode_to_obid)
                au.to_csv(audit_path, index=False, encoding="utf-8-sig")
                print(f"[OK] fina_audit_annual.csv ({len(au)} 行)")
        except Exception as exc:
            print(f"[INFO] fina_audit 探测跳过（非致命）: {exc}")


def fetch_sw2021(client: RateLimitedRelayClient, out_dir: Path, force: bool = False) -> None:
    cls_path = out_dir / "sw2021_classify.csv"
    if not _should_skip(cls_path, force):
        c_parts = []
        for lvl in ("L1", "L2", "L3"):
            df_c = client.query("index_classify", expect_nonempty=True, level=lvl, src="SW2021")
            print(f"[index_classify] SW2021 {lvl} -> {len(df_c)} 行")
            if not df_c.empty:
                c_parts.append(df_c)
        cls_df = pd.concat(c_parts, ignore_index=True) if c_parts else pd.DataFrame()
        cls_df.to_csv(cls_path, index=False, encoding="utf-8-sig")
        print(f"[OK] sw2021_classify.csv ({len(cls_df)} 行)")
    else:
        cls_df = pd.read_csv(cls_path)
        print(f"[SKIP] sw2021_classify.csv 已存在 ({len(cls_df)} 行)")

    mem_path = out_dir / "sw2021_members_history.csv"
    if not _should_skip(mem_path, force) and not cls_df.empty:
        l1_codes = cls_df.loc[cls_df["level"] == "L1", "index_code"].dropna().unique().tolist()
        sw_parts_dir = out_dir / "_parts" / "sw2021"
        sw_parts_dir.mkdir(parents=True, exist_ok=True)
        m_parts = []
        for idx_code in l1_codes:
            for is_new in ("Y", "N"):
                p_cache = sw_parts_dir / f"{idx_code}_{is_new}.csv"
                if _should_skip(p_cache, force):
                    df_m = pd.read_csv(p_cache)
                else:
                    df_m = client.query("index_member_all", expect_nonempty=False, paginate=True, l1_code=idx_code, is_new=is_new)
                    if not df_m.empty:
                        df_m.to_csv(p_cache, index=False, encoding="utf-8-sig")
                if not df_m.empty:
                    m_parts.append(df_m)
            print(f"[index_member_all] {idx_code} 完成")
        mem_df = pd.concat(m_parts, ignore_index=True).drop_duplicates() if m_parts else pd.DataFrame()
        if not mem_df.empty and "ts_code" in mem_df.columns:
            mem_df["order_book_id"] = mem_df["ts_code"].map(tscode_to_obid)
        mem_df.to_csv(mem_path, index=False, encoding="utf-8-sig")
        print(f"[OK] sw2021_members_history.csv ({len(mem_df)} 行)")
    elif _should_skip(mem_path, force):
        print("[SKIP] sw2021_members_history.csv 已存在")


def fetch_macro_and_market(client: RateLimitedRelayClient, out_dir: Path, force: bool = False) -> None:
    macro_specs = [
        ("macro_cn_gdp.csv", "cn_gdp", {"start_q": "2020Q1", "end_q": "2026Q2"}),
        ("macro_cn_cpi.csv", "cn_cpi", {"start_m": "202001", "end_m": "202606"}),
        ("macro_cn_ppi.csv", "cn_ppi", {"start_m": "202001", "end_m": "202606"}),
        ("macro_cn_pmi.csv", "cn_pmi", {"start_m": "202001", "end_m": "202606"}),
        ("macro_cn_m.csv", "cn_m", {"start_m": "202001", "end_m": "202606"}),
    ]
    for fname, api_name, kw in macro_specs:
        p = out_dir / fname
        if _should_skip(p, force):
            print(f"[SKIP] {fname} 已存在")
            continue
        try:
            df = client.query(api_name, expect_nonempty=True, **kw)
            df.to_csv(p, index=False, encoding="utf-8-sig")
            print(f"[OK] {fname} ({len(df)} 行)")
        except Exception as exc:
            print(f"[WARN] {fname} 拉取失败（跳过）: {exc}")

    shibor_path = out_dir / "macro_shibor.csv"
    if not _should_skip(shibor_path, force):
        try:
            s_parts = []
            for s_d, e_d in [("20200101", "20211231"), ("20220101", "20231231"), ("20240101", "20260630")]:
                df_sh = client.query("shibor", expect_nonempty=True, start_date=s_d, end_date=e_d)
                if not df_sh.empty:
                    s_parts.append(df_sh)
            sh_df = pd.concat(s_parts, ignore_index=True).drop_duplicates("date").sort_values("date") if s_parts else pd.DataFrame()
            sh_df.to_csv(shibor_path, index=False, encoding="utf-8-sig")
            print(f"[OK] macro_shibor.csv ({len(sh_df)} 行)")
        except Exception as exc:
            print(f"[WARN] macro_shibor.csv 拉取失败（跳过）: {exc}")
    else:
        print("[SKIP] macro_shibor.csv 已存在")

    idx_path = out_dir / "market_indices_daily.csv"
    if not _should_skip(idx_path, force):
        i_parts = []
        for idx_code in ("000300.SH", "000905.SH", "000001.SH"):
            df_i = client.query("index_daily", expect_nonempty=True, paginate=True, ts_code=idx_code, start_date="20200101", end_date="20260630")
            print(f"[index_daily] {idx_code} -> {len(df_i)} 行")
            if not df_i.empty:
                i_parts.append(df_i)
        idx_df = pd.concat(i_parts, ignore_index=True) if i_parts else pd.DataFrame()
        idx_df.to_csv(idx_path, index=False, encoding="utf-8-sig")
        print(f"[OK] market_indices_daily.csv ({len(idx_df)} 行)")
    else:
        print("[SKIP] market_indices_daily.csv 已存在")


def main() -> None:
    parser = argparse.ArgumentParser(description="15000 积分中转模式全量取数脚本（直连 HTTP + 分页 + 分阶段）")
    parser.add_argument("--token", default=None, help="Tushare Token（默认读取 TUSHARE_TOKEN）")
    parser.add_argument("--http-url", default=None, help="中转地址（默认读取 TUSHARE_HTTP_URL）")
    parser.add_argument("--stages", default="all", choices=["core", "extra", "all"],
                        help="core=现金缓冲+D2+SW2021+宏观; extra=财务指标+现金流+利润表; all=全部")
    parser.add_argument("--sleep", type=float, default=1.2, help="请求最小间隔秒数（默认 1.2s，约 50 次/分 <= 100 上限）")
    parser.add_argument("--retry-wait", type=float, default=60.0, help="单次失败等待重试秒数（默认 60s）")
    parser.add_argument("--max-retries", type=int, default=4, help="单次失败最大重试次数（默认 4）")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP 请求超时秒数（默认 120s）")
    parser.add_argument("--page-limit", type=int, default=1500, help="VIP 接口单页行数上限（默认 1500，避免中转端 60s 504）")
    parser.add_argument("--test-conn", action="store_true", help="仅测试 1 次 trade_cal 连通性")
    parser.add_argument("--force", action="store_true", help="强制重拉覆盖已有输出")
    parser.add_argument("--clean-root", default="03_干净数据/clean")
    parser.add_argument("--out-dir", default="03_干净数据/tushare_supplement")
    args = parser.parse_args()

    token = (args.token or os.environ.get("TUSHARE_TOKEN", "")).strip()
    if not token:
        print("[ERROR] 未检测到 Token，请设置环境变量 TUSHARE_TOKEN 或传入 --token", file=sys.stderr)
        sys.exit(2)

    http_url = (args.http_url or os.environ.get("TUSHARE_HTTP_URL", "")).strip() or DEFAULT_OFFICIAL_URL
    client = RateLimitedRelayClient(
        token=token,
        http_url=http_url,
        min_interval=args.sleep,
        retry_wait=args.retry_wait,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )
    print(f"[INIT] 接口地址: {client.http_url} | timeout={args.timeout}s | sleep={args.sleep}s | retry={args.retry_wait}s")

    if args.test_conn:
        df_test = client.query("trade_cal", expect_nonempty=True, exchange="SSE", start_date="20260101", end_date="20260115")
        print(f"[TEST_OK] trade_cal 连通成功 ({len(df_test)} 行)")
        print(df_test.head(5).to_string())
        return

    proj = Path(__file__).resolve().parent.parent
    clean_root = proj / args.clean_root
    out_dir = proj / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=" * 72)
    print(f"Tushare 全量取数 | stages={args.stages} | force={args.force}")
    print("=" * 72)

    if args.stages in ("core", "all"):
        panel_idx = load_clean_panel_index(clean_root)
        print(f"[INIT] 本地干净面板索引: {len(panel_idx)} 条观测，{panel_idx['ts_code'].nunique()} 只唯一股票")

        bs_num_cols = [
            "money_cap", "trad_asset", "notes_receiv", "accounts_receiv", "receiv_financing", "prepayment",
            "inventories", "total_cur_assets", "total_nca", "total_assets",
            "st_borr", "notes_payable", "acct_payable", "contract_liab", "non_cur_liab_due_1y", "total_cur_liab",
            "lt_borr", "bond_payable", "total_ncl", "total_liab",
            "undistr_porfit", "surplus_rese", "total_hldr_eqy_exc_min_int", "total_hldr_eqy_inc_min_int",
        ]
        bs_clean = fetch_vip_statement_module(
            client, "balancesheet_vip", BS_FIELDS, bs_num_cols,
            out_dir / "cash_buffer_panel.csv", filter_report_type=True,
            page_limit=args.page_limit, force=args.force,
        )
        verify_and_save_coverage(panel_idx, bs_clean, out_dir)
        fetch_d2_base(client, out_dir, force=args.force)
        fetch_sw2021(client, out_dir, force=args.force)
        fetch_macro_and_market(client, out_dir, force=args.force)

    if args.stages in ("extra", "all"):
        fi_num_cols = [
            "current_ratio", "quick_ratio", "cash_ratio", "debt_to_assets",
            "roe", "roa", "ebit", "ebitda", "grossprofit_margin", "netprofit_margin",
            "working_capital", "net_debt", "interestdebt", "ocfps",
        ]
        fetch_vip_statement_module(
            client, "fina_indicator_vip", FINA_IND_FIELDS, fi_num_cols,
            out_dir / "fina_indicator_panel.csv", filter_report_type=False,
            page_limit=args.page_limit, force=args.force,
        )

        cf_num_cols = ["n_cashflow_act", "n_cashflow_inv_act", "n_cash_flows_fnc_act", "c_cash_equ_end_period", "free_cashflow"]
        fetch_vip_statement_module(
            client, "cashflow_vip", CF_FIELDS, cf_num_cols,
            out_dir / "cashflow_panel.csv", filter_report_type=True,
            page_limit=args.page_limit, force=args.force,
        )

        inc_num_cols = [
            "revenue", "total_revenue", "oper_cost", "total_cogs", "operate_profit",
            "total_profit", "ebit", "n_income", "n_income_attr_p", "fin_exp", "int_exp", "rd_exp",
        ]
        fetch_vip_statement_module(
            client, "income_vip", INC_FIELDS, inc_num_cols,
            out_dir / "income_panel.csv", filter_report_type=True,
            page_limit=args.page_limit, force=args.force,
        )

    print("=" * 72)
    print(f"[DONE] 阶段 [{args.stages}] 完毕！累计请求 {client.call_count} 次，耗时 {time.time() - t0:.1f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
