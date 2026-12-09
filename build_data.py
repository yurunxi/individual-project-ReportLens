"""
年报棱镜 ReportLens — 真实数据快照构建脚本
数据源：Tushare Pro（公开免费接口）
产出：data/*.csv —— 随仓库上传，Streamlit 部署端离线读取，不泄露 token

流程：
1. 多行业样本股池 + 沪深300 市场指数行情
2. 年报实际披露日作为事件日
3. 市场模型估计 AR / CAR + t 检验
4. 财务指标 -> 结构化年报摘要文本（供文本解读与 AI 模块使用）
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def read_token():
    for p in (ROOT / ".env", ROOT.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("TUSHARE_TOKEN"):
                    return line.split("=", 1)[1].strip().strip('"\'')
    raise RuntimeError("未找到 TUSHARE_TOKEN，请把 .env 放到项目目录")


ts.set_token(read_token())
pro = ts.pro_api()

# 覆盖 11 个行业的样本股（含用户开题报告中的 600500.SH 中化国际）
POOL = [
    "600500.SH",  # 中化国际 · 化工
    "600519.SH",  # 贵州茅台 · 食品饮料
    "000858.SZ",  # 五粮液   · 食品饮料
    "600036.SH",  # 招商银行 · 银行
    "601318.SH",  # 中国平安 · 非银金融
    "600276.SH",  # 恒瑞医药 · 医药生物
    "000333.SZ",  # 美的集团 · 家用电器
    "300750.SZ",  # 宁德时代 · 电力设备
    "000002.SZ",  # 万科A    · 房地产
    "600104.SH",  # 上汽集团 · 汽车
    "600570.SH",  # 恒生电子 · 计算机
]
INDEX = "000300.SH"          # 沪深300 作为市场组合
START, END = "20190101", "20250630"
YEARS = [2020, 2021, 2022, 2023, 2024]   # 年报报告期
EST_LO, EST_HI = -120, -11    # 估计窗
EVT_LO, EVT_HI = -5, 5        # 事件窗
PLOT_LO, PLOT_HI = -10, 10    # 画图窗口


def safe(fn, **kw):
    for attempt in range(3):
        try:
            df = fn(**kw)
            if df is not None:
                return df
        except Exception as exc:  # noqa: BLE001
            print(f"  重试 {attempt + 1} {fn.__name__}: {str(exc)[:80]}")
            time.sleep(2)
    return pd.DataFrame()


def folded_return(df):
    """收益率：优先用 pct_chg，否则由 close 计算"""
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], format="%Y%m%d")
    if "pct_chg" in out.columns:
        out["ret"] = out["pct_chg"].astype(float) / 100.0
    else:
        out["ret"] = out["close"].astype(float).pct_change()
    return out.sort_values("trade_date").reset_index(drop=True)


print("=" * 60)
print("年报棱镜 ReportLens · 真实数据快照构建")
print("=" * 60)

# ---------- 1. 股票池行业映射 ----------
print("[1/5] 拉取股票池行业信息 ...")
basic = safe(pro.stock_basic, exchange="", list_status="L", fields="ts_code,name,industry")
if basic.empty:
    basic = pd.DataFrame({"ts_code": POOL, "name": POOL, "industry": "未分类"})
universe = basic[basic.ts_code.isin(POOL)].copy()
print(f"  样本股 {len(universe)} 只，行业 {universe.industry.nunique()} 个")

# ---------- 2. 沪深300 市场行情 ----------
print("[2/5] 拉取沪深300 行情 ...")
mkt = folded_return(safe(pro.index_daily, ts_code=INDEX, start_date=START, end_date=END))
mkt["mkt_ret"] = mkt["ret"]
mkt_dates = mkt[["trade_date", "mkt_ret"]].copy()
print(f"  市场交易日 {len(mkt)} 天：{mkt.trade_date.min().date()} ~ {mkt.trade_date.max().date()}")

# 交易日序号映射（按市场日历）
cal = {d: i for i, d in enumerate(mkt.trade_date.tolist())}


def nearest_trading_day(date_str):
    """事件日若非交易日，顺延到下一交易日"""
    dt = pd.to_datetime(date_str, format="%Y%m%d")
    for d in mkt.trade_date:
        if d >= dt:
            return d
    return None


# ---------- 3. 逐股票拉行情 + 事件研究 ----------
print("[3/5] 逐股票拉行情并计算 AR/CAR ...")
event_rows, path_rows, text_rows = [], [], []

for code in POOL:
    info = universe[universe.ts_code.eq(code)]
    name = info.name.iloc[0] if len(info) else code
    industry = info.industry.iloc[0] if len(info) else "未分类"
    print(f"  - {code} {name} [{industry}]")

    px = folded_return(safe(pro.daily, ts_code=code, start_date=START, end_date=END))
    if px.empty:
        print("    行情为空，跳过")
        continue
    px = px.merge(mkt_dates, on="trade_date", how="inner")
    px["ti"] = px["trade_date"].map(cal)

    # 年报披露事件
    disc = safe(pro.disclosure_date, ts_code=code)
    if disc.empty:
        print("    无披露日，跳过")
        continue
    disc = disc[disc.end_date.astype(str).str[4:8].eq("1231")].copy()
    disc["year"] = disc.end_date.astype(str).str[:4].astype(int)
    disc = disc[disc.year.isin(YEARS)].copy()
    disc["event_date"] = disc["actual_date"].where(
        disc["actual_date"].astype(str).str.len() == 8, disc["ann_date"]
    )

    # 财务指标（年报文本解读用）
    fina = safe(pro.fina_indicator, ts_code=code, start_date=f"{min(YEARS)-1}0101", end_date="20250630")

    for _, ev in disc.iterrows():
        t0 = nearest_trading_day(ev.event_date)
        if t0 is None or t0 not in cal:
            continue
        i0 = cal[t0]
        win = px[(px.ti >= i0 + EST_LO) & (px.ti <= i0 + PLOT_HI)].copy()
        est = win[(win.ti >= i0 + EST_LO) & (win.ti <= i0 + EST_HI)]
        if len(est) < 60:
            continue

        # 市场模型 OLS: r_i = alpha + beta * r_m
        X = np.column_stack([np.ones(len(est)), est.mkt_ret.values])
        y = est.ret.values
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        alpha, beta = coef
        resid = y - X @ coef
        sigma = np.sqrt((resid ** 2).sum() / max(len(est) - 2, 1))

        win["rel"] = win.ti - i0
        win["expected"] = alpha + beta * win.mkt_ret
        win["ar"] = win.ret - win.expected
        win["car"] = win.groupby("ti")["ar"].transform("cumsum")

        evt = win[win.rel.between(EVT_LO, EVT_HI)]
        if len(evt) < (EVT_HI - EVT_LO + 1) // 2:
            continue
        car = evt.ar.sum()
        n = len(evt)
        t_stat = car / (sigma * np.sqrt(n)) if sigma > 0 else np.nan
        p_val = 2 * stats.t.sf(abs(t_stat), df=max(len(est) - 2, 1)) if np.isfinite(t_stat) else np.nan

        event_rows.append({
            "ts_code": code, "name": name, "industry": industry,
            "year": int(ev.year), "ann_date": str(ev.ann_date),
            "event_date": str(ev.event_date), "t0": t0.strftime("%Y%m%d"),
            "alpha": alpha, "beta": beta, "r2": 1 - (resid ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12),
            "sigma": sigma, "n_est": len(est), "n_evt": n,
            "car": car, "t_stat": t_stat, "p_value": p_val,
            "car_win1": evt[evt.rel.between(-1, 1)].ar.sum(),
            "car_post5": evt[evt.rel.between(0, 5)].ar.sum(),
        })

        seg = win[win.rel.between(PLOT_LO, PLOT_HI)][["rel", "ar", "car"]]
        for _, r in seg.iterrows():
            path_rows.append({"ts_code": code, "year": int(ev.year), "rel": int(r.rel),
                              "ar": r.ar, "car": r.car})

    # 年报摘要文本（真实财务指标转写）
    if not fina.empty:
        fina = fina[fina.end_date.astype(str).str[4:8].eq("1231")].copy()
        fina["year"] = fina.end_date.astype(str).str[:4].astype(int)
        fina = fina[fina.year.isin(YEARS)]
        for _, f in fina.iterrows():
            parts = []
            def add(label, key, unit="", pct=False):
                v = f.get(key)
                if pd.notna(v):
                    val = f"{float(v):,.2f}{unit}"
                    parts.append(f"{label}{val}" + ("，同比增长" if pct else ""))
            add("每股收益", "eps", "元")
            add("净资产收益率", "roe", "%")
            add("销售毛利率", "grossprofit_margin", "%")
            add("营业总收入", "total_revenue", "元")
            text = "；".join(parts) + "。" if parts else "本年度关键财务指标披露不完整。"
            text_rows.append({
                "ts_code": code, "name": name, "industry": industry,
                "year": int(f.year), "text": text,
                "roe": f.get("roe"), "eps": f.get("eps"),
                "grossprofit_margin": f.get("grossprofit_margin"),
                "netprofit_margin": f.get("netprofit_margin"),
                "debt_to_assets": f.get("debt_to_assets"),
            })

    time.sleep(0.4)

events = pd.DataFrame(event_rows)
paths = pd.DataFrame(path_rows)
texts = pd.DataFrame(text_rows)

print(f"\n[4/5] 产出汇总：事件 {len(events)} 条，CAR 路径 {len(paths)} 行，年报文本 {len(texts)} 条")

# ---------- 5. 落盘 ----------
events.to_csv(DATA / "events.csv", index=False, encoding="utf-8-sig")
paths.to_csv(DATA / "car_paths.csv", index=False, encoding="utf-8-sig")
texts.to_csv(DATA / "annual_texts.csv", index=False, encoding="utf-8-sig")
universe.to_csv(DATA / "universe.csv", index=False, encoding="utf-8-sig")
mkt_dates.to_csv(DATA / "market.csv", index=False, encoding="utf-8-sig")

# 行业汇总（多行业异质性）
if len(events):
    ind = (events.groupby("industry")
           .agg(n=("car", "size"), mean_car=("car", "mean"),
                median_car=("car", "median"), pos_rate=("car", lambda s: (s > 0).mean()),
                mean_beta=("beta", "mean"))
           .reset_index().sort_values("mean_car", ascending=False))
    ind.to_csv(DATA / "industry_summary.csv", index=False, encoding="utf-8-sig")

print("[5/5] 数据快照已写入 data/")
print("\n事件样例：")
print(events[["ts_code", "name", "industry", "year", "event_date", "car", "p_value"]].head(8).to_string(index=False))
print("\n行业汇总：")
print(ind.to_string(index=False) if len(events) else "（无事件）")
