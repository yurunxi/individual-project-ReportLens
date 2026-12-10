"""
年报棱镜 ReportLens — 增量更新脚本（追踪新披露的年报）

用途：
    自动检测 tushare 里「已披露但快照里还没有」的年报，增量补进 data/*.csv。
    例如 2025 年报（报告期 20251231）在 2026 年 4 月披露，运行本脚本即可补入；
    以后每年新年报披露后，重新运行即可持续追踪，无需手工改代码。

运行：
    python update_data.py

特点：
    - 只读快照公司列表，不重新拉全市场，速度快；
    - 行情结束日期自动取「今天」，因此任何年份的新年报都能覆盖；
    - 幂等：已存在的 (ts_code, year) 会跳过，重复运行不会重复追加；
    - 需要本地 .env 里的 TUSHARE_TOKEN（有行情权限的账号）。
"""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TODAY = datetime.now().strftime("%Y%m%d")


def read_token():
    for p in (ROOT / ".env", ROOT.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("TUSHARE_TOKEN"):
                    return line.split("=", 1)[1].strip().strip('"\'')
    raise RuntimeError("未找到 TUSHARE_TOKEN，请把 .env 放到项目目录")


ts.set_token(read_token())
pro = ts.pro_api()

INDEX = "000300.SH"
START = "20190101"
END = TODAY                      # 动态：覆盖到今天，任何新披露年报都能算
EST_LO, EST_HI = -120, -11
EVT_LO, EVT_HI = -5, 5
PLOT_LO, PLOT_HI = -10, 10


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
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], format="%Y%m%d")
    if "pct_chg" in out.columns:
        out["ret"] = out["pct_chg"].astype(float) / 100.0
    else:
        out["ret"] = out["close"].astype(float).pct_change()
    return out.sort_values("trade_date").reset_index(drop=True)


print("=" * 64)
print(f"年报棱镜 ReportLens · 增量更新（行情截至 {TODAY}）")
print("=" * 64)

# ---------- 1. 读现有快照 ----------
ev_old = pd.read_csv(DATA / "events.csv", encoding="utf-8-sig")
pa_old = pd.read_csv(DATA / "car_paths.csv", encoding="utf-8-sig")
tx_old = pd.read_csv(DATA / "annual_texts.csv", encoding="utf-8-sig")
uni = pd.read_csv(DATA / "universe.csv", encoding="utf-8-sig")
existing = set(zip(ev_old.ts_code.astype(str), ev_old.year.astype(int)))
codes = uni.ts_code.astype(str).tolist()
print(f"[1/5] 现有快照：{len(ev_old)} 事件 / {len(codes)} 家公司 / 年份 {sorted(ev_old.year.unique().tolist())}")

# ---------- 2. 市场行情（一次性拉到今天） ----------
print("[2/5] 拉取沪深300 行情 ...")
mkt = folded_return(safe(pro.index_daily, ts_code=INDEX, start_date=START, end_date=END))
mkt["mkt_ret"] = mkt["ret"]
mkt_dates = mkt[["trade_date", "mkt_ret"]].copy()
cal = {d: i for i, d in enumerate(mkt.trade_date.tolist())}


def nearest_trading_day(date_str):
    dt = pd.to_datetime(date_str, format="%Y%m%d")
    for d in mkt.trade_date:
        if d >= dt:
            return d
    return None


# ---------- 3. 逐公司发现并计算新年报 ----------
print("[3/5] 扫描新披露年报 ...")
event_rows, path_rows, text_rows = [], [], []
added = 0

for code in codes:
    info = uni[uni.ts_code.astype(str) == code]
    name = info.name.iloc[0] if len(info) else code
    industry = info.industry.iloc[0] if len(info) else "未分类"

    disc = safe(pro.disclosure_date, ts_code=code)
    if disc.empty:
        continue
    disc = disc[disc.end_date.astype(str).str[4:8].eq("1231")].copy()
    disc["year"] = disc.end_date.astype(str).str[:4].astype(int)
    disc["event_date"] = disc["actual_date"].where(
        disc["actual_date"].astype(str).str.len() == 8, disc["ann_date"]
    )
    # 只保留已实际披露、且快照里没有的年份
    disc = disc[
        (disc.year >= 2020)
        & (disc.event_date.astype(str).str.len() == 8)
        & (disc.event_date.astype(str) <= TODAY)
    ]
    todo = disc[[(code, int(y)) not in existing for y in disc.year]]
    if todo.empty:
        continue

    px = folded_return(safe(pro.daily, ts_code=code, start_date=START, end_date=END))
    if px.empty:
        print(f"  {code} {name}：行情为空，跳过新年份 {sorted(todo.year.unique().tolist())}")
        continue
    px = px.merge(mkt_dates, on="trade_date", how="inner")
    px["ti"] = px["trade_date"].map(cal)

    fina = safe(pro.fina_indicator, ts_code=code, start_date=f"{min(todo.year)-1}0101", end_date=END)

    for _, ev in todo.iterrows():
        t0 = nearest_trading_day(ev.event_date)
        if t0 is None or t0 not in cal:
            continue
        i0 = cal[t0]
        win = px[(px.ti >= i0 + EST_LO) & (px.ti <= i0 + PLOT_HI)].copy()
        est = win[(win.ti >= i0 + EST_LO) & (win.ti <= i0 + EST_HI)]
        if len(est) < 60:
            print(f"  {code} {name} {int(ev.year)}：估计窗不足({len(est)}天)，跳过")
            continue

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
            "alpha": alpha, "beta": beta,
            "r2": 1 - (resid ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12),
            "sigma": sigma, "n_est": len(est), "n_evt": n,
            "car": car, "t_stat": t_stat, "p_value": p_val,
            "car_win1": evt[evt.rel.between(-1, 1)].ar.sum(),
            "car_post5": evt[evt.rel.between(0, 5)].ar.sum(),
        })
        seg = win[win.rel.between(PLOT_LO, PLOT_HI)][["rel", "ar", "car"]]
        for _, r in seg.iterrows():
            path_rows.append({"ts_code": code, "year": int(ev.year), "rel": int(r.rel),
                              "ar": r.ar, "car": r.car})
        added += 1
        print(f"  ✓ {code} {name} {int(ev.year)}年报 披露日{ev.event_date} CAR={car:+.2%}")

    # 新年份的财务摘要文本
    if not fina.empty:
        fina = fina[fina.end_date.astype(str).str[4:8].eq("1231")].copy()
        fina["year"] = fina.end_date.astype(str).str[:4].astype(int)
        new_years = set(todo.year.astype(int).tolist())
        fina = fina[fina.year.isin(new_years)]
        for _, f in fina.iterrows():
            parts = []
            def add(label, key, unit=""):
                v = f.get(key)
                if pd.notna(v):
                    parts.append(f"{label}{float(v):,.2f}{unit}")
            add("每股收益", "eps", "元")
            add("净资产收益率", "roe", "%")
            add("销售毛利率", "grossprofit_margin", "%")
            add("营业总收入", "total_revenue", "元")
            text_rows.append({
                "ts_code": code, "name": name, "industry": industry, "year": int(f.year),
                "text": "；".join(parts) + "。" if parts else "本年度关键财务指标披露不完整。",
                "roe": f.get("roe"), "eps": f.get("eps"),
                "grossprofit_margin": f.get("grossprofit_margin"),
                "netprofit_margin": f.get("netprofit_margin"),
                "debt_to_assets": f.get("debt_to_assets"),
            })
    time.sleep(0.4)

# ---------- 4. 合并去重 ----------
print("[4/5] 合并快照 ...")
events = pd.concat([ev_old, pd.DataFrame(event_rows)], ignore_index=True) if event_rows else ev_old
paths = pd.concat([pa_old, pd.DataFrame(path_rows)], ignore_index=True) if path_rows else pa_old
texts = pd.concat([tx_old, pd.DataFrame(text_rows)], ignore_index=True) if text_rows else tx_old
events = events.drop_duplicates(["ts_code", "year"], keep="last")
texts = texts.drop_duplicates(["ts_code", "year"], keep="last")
paths = paths.drop_duplicates(["ts_code", "year", "rel"], keep="last")

# ---------- 5. 落盘 + 行业汇总 ----------
print("[5/5] 写入 data/ ...")
events.to_csv(DATA / "events.csv", index=False, encoding="utf-8-sig")
paths.to_csv(DATA / "car_paths.csv", index=False, encoding="utf-8-sig")
texts.to_csv(DATA / "annual_texts.csv", index=False, encoding="utf-8-sig")
uni.to_csv(DATA / "universe.csv", index=False, encoding="utf-8-sig")
mkt_dates.to_csv(DATA / "market.csv", index=False, encoding="utf-8-sig")

ind = (events.groupby("industry")
       .agg(n=("car", "size"), mean_car=("car", "mean"),
            median_car=("car", "median"), pos_rate=("car", lambda s: (s > 0).mean()),
            mean_beta=("beta", "mean"))
       .reset_index().sort_values("mean_car", ascending=False))
ind.to_csv(DATA / "industry_summary.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 64)
print(f"完成：新增 {added} 个年报事件")
print(f"快照现有：{len(events)} 事件 / {events.ts_code.nunique()} 家公司 / 年份 {sorted(events.year.unique().tolist())}")
print(f"行业数：{len(ind)}")
