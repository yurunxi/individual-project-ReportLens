"""
年报棱镜 ReportLens — 动态数据模块（混合模式）

策略：
1. 先查 data/ 下的真实快照（events.csv / annual_texts.csv / car_paths.csv），命中即用，快且稳；
2. 未命中则实时调 Tushare Pro 拉取：公司信息 → 年报财务指标 → 披露日 → 个股行情 + 沪深300 → 事件研究；
3. token 来源优先级：Streamlit Secrets → 本地 .env → 环境变量（部署端只读 Secrets，不进代码库）。

对外主入口：
- search_company(query)  -> 按公司名/代码搜索候选
- analyze(ts_code, year) -> 返回统一结构 dict（含指标、事件研究、CAR 路径、年报摘要文本）
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INDEX = "000300.SH"
EST_LO, EST_HI = -120, -11     # 估计窗
EVT_LO, EVT_HI = -5, 5         # 事件窗
PLOT_LO, PLOT_HI = -10, 10     # 绘图窗口

# 进程内缓存，减少重复请求与读盘
_CACHE = {}
_BASIC = None
_PRO = None


# ---------------------------------------------------------------- 连接
def get_token():
    """token 优先级：Secrets → .env → 环境变量"""
    try:
        import streamlit as st  # 延迟导入，非 Streamlit 环境不影响
        tok = st.secrets.get("TUSHARE_TOKEN", "")
        if tok:
            return str(tok).strip()
    except Exception:  # noqa: BLE001
        pass
    for p in (ROOT / ".env", ROOT.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("TUSHARE_TOKEN"):
                    return line.split("=", 1)[1].strip().strip('"\'')
    return os.getenv("TUSHARE_TOKEN", "")


def get_pro():
    global _PRO
    if _PRO is None:
        import tushare as ts
        tok = get_token()
        if not tok:
            raise RuntimeError("未配置 TUSHARE_TOKEN（Secrets 或 .env）")
        ts.set_token(tok)
        _PRO = ts.pro_api()
    return _PRO


def _safe(fn, label="接口", **kw):
    """带重试的接口调用：空表或异常都重试，保留最后一次错误供诊断。
    返回 (df, err_msg)。"""
    last_err = ""
    for attempt in range(3):
        try:
            df = fn(**kw)
            if df is not None and len(df) > 0:
                return df, ""
            last_err = f"{label}返回空数据"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {str(exc)[:120]}"
        if attempt < 2:
            time.sleep(1.0 * (attempt + 1))
    return pd.DataFrame(), last_err


# ---------------------------------------------------------------- 搜索
def load_basic():
    """全国 A 股基础信息：优先读随仓库上传的本地名单（离线可用、秒级），
    本地名单缺失时才回退实时调 tushare。模块级缓存。"""
    global _BASIC
    if _BASIC is None:
        local = DATA / "stock_list.csv"
        if local.exists():
            try:
                _BASIC = pd.read_csv(local, dtype=str)
            except Exception:  # noqa: BLE001
                _BASIC = None
        if _BASIC is None or _BASIC.empty:
            _BASIC, _ = _safe(get_pro().stock_basic, label="股票列表",
                              exchange="", list_status="L", fields="ts_code,name,industry")
    return _BASIC


def _norm_code(q):
    """把用户输入的代码归一化成可匹配的形式（去空格、大写、补后缀）。"""
    s = str(q).strip().upper().replace(" ", "")
    digits = "".join(ch for ch in s if ch.isdigit())
    return s, digits


def search_company(query, limit=8):
    """按公司名或代码模糊搜索，返回 [{ts_code,name,industry}]。
    支持：中文名片段、完整/部分代码（002594、002594.SZ）。"""
    q = (query or "").strip()
    if not q:
        return []
    b = load_basic()
    if b is None or b.empty:
        return []
    s, digits = _norm_code(q)
    code_col = b["ts_code"].astype(str).str.upper()
    name_col = b["name"].astype(str)
    if len(digits) >= 4:
        # 代码优先：只按数字部分匹配，命中最靠前的优先
        hit = b[code_col.str.contains(digits, na=False)]
        if hit.empty:
            hit = b[name_col.str.contains(q, na=False)]
    else:
        hit = b[name_col.str.contains(q, na=False) | code_col.str.contains(s, na=False)]
    cols = [c for c in ["ts_code", "name", "industry"] if c in hit.columns]
    return hit.head(limit)[cols].to_dict("records")


# ---------------------------------------------------------------- 快照
def _snapshot_df(name):
    key = "snap_" + name
    if key not in _CACHE:
        try:
            _CACHE[key] = pd.read_csv(DATA / f"{name}.csv")
        except Exception:  # noqa: BLE001
            _CACHE[key] = pd.DataFrame()
    return _CACHE[key]


def _from_snapshot(ts_code, year):
    ev = _snapshot_df("events")
    tx = _snapshot_df("annual_texts")
    pa = _snapshot_df("car_paths")
    if ev.empty:
        return None
    e = ev[(ev.ts_code == ts_code) & (ev.year == year)]
    if not len(e):
        return None
    e = e.iloc[0]
    t = tx[(tx.ts_code == ts_code) & (tx.year == year)]
    t = t.iloc[0] if len(t) else {}
    p = pa[(pa.ts_code == ts_code) & (pa.year == year)][["rel", "ar", "car"]].copy()
    return {
        "source": "snapshot",
        "ts_code": ts_code,
        "name": e.get("name", ts_code),
        "industry": e.get("industry", "未分类"),
        "year": int(year),
        "event_date": str(e.get("event_date", "")),
        "ann_date": str(e.get("ann_date", "")),
        "roe": t.get("roe", np.nan),
        "eps": t.get("eps", np.nan),
        "grossprofit_margin": t.get("grossprofit_margin", np.nan),
        "netprofit_margin": t.get("netprofit_margin", np.nan),
        "debt_to_assets": t.get("debt_to_assets", np.nan),
        "alpha": e.get("alpha", np.nan),
        "beta": e.get("beta", np.nan),
        "r2": e.get("r2", np.nan),
        "n_est": int(e.get("n_est", 0)),
        "car": e.get("car", np.nan),
        "t_stat": e.get("t_stat", np.nan),
        "p_value": e.get("p_value", np.nan),
        "paths": p,
        "text": t.get("text", ""),
    }


# ---------------------------------------------------------------- 摘要文本
def build_text(fina_row):
    """真实财务指标 → 可读年报摘要。"""
    parts = []

    def add(label, key, unit=""):
        v = fina_row.get(key) if isinstance(fina_row, dict) else fina_row.get(key)
        if v is not None and pd.notna(v):
            parts.append(f"{label}{float(v):,.2f}{unit}")

    add("每股收益", "eps", "元")
    add("净资产收益率", "roe", "%")
    add("销售毛利率", "grossprofit_margin", "%")
    add("销售净利率", "netprofit_margin", "%")
    add("资产负债率", "debt_to_assets", "%")
    return "；".join(parts) + "。" if parts else "本年度关键财务指标披露不完整。"


def _folded(df):
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], format="%Y%m%d")
    if "pct_chg" in out.columns:
        out["ret"] = out["pct_chg"].astype(float) / 100.0
    else:
        out["ret"] = out["close"].astype(float).pct_change()
    return out.sort_values("trade_date").reset_index(drop=True)


# ---------------------------------------------------------------- 实时
def _from_live(ts_code, year):
    pro = get_pro()
    basic = load_basic()
    info = basic[basic.ts_code == ts_code] if basic is not None else pd.DataFrame()
    name = info.name.iloc[0] if len(info) else ts_code
    industry = info.industry.iloc[0] if len(info) else "未分类"

    # 披露日：disclosure_date 的 period 参数不生效，返回全部历史，需自己按报告期筛
    disc, _ = _safe(pro.disclosure_date, label="披露日期", ts_code=ts_code)
    event_date, ann_date = "", ""
    if not disc.empty and "end_date" in disc.columns:
        d2 = disc[disc.end_date.astype(str).str[4:8].eq("1231")].copy()
        d2 = d2[d2.end_date.astype(str).str[:4].eq(str(year))]
        if len(d2):
            r = d2.iloc[0]
            ann_date = str(r.get("ann_date", "") or "")
            ad = str(r.get("actual_date", "") or "")
            event_date = ad if len(ad) == 8 else ann_date

    # 财务指标（取最新修订）
    fina, _ = _safe(pro.fina_indicator, label="财务指标", ts_code=ts_code, period=f"{year}1231")
    if fina.empty:
        fina, _ = _safe(pro.fina_indicator, label="财务指标", ts_code=ts_code,
                        start_date=f"{year}1231", end_date=f"{year}1231")
    frow = {}
    if not fina.empty:
        if "ann_date" in fina.columns:
            fina = fina.sort_values("ann_date")
        frow = fina.iloc[-1].to_dict()

    # 行情 + 市场指数
    start = f"{year}0101"
    end = f"{min(int(year) + 2, 2026)}0630"
    px, px_err = _safe(pro.daily, label=f"个股行情({ts_code})", ts_code=ts_code,
                       start_date=start, end_date=end)
    mkt, mkt_err = _safe(pro.index_daily, label=f"市场指数({INDEX})", ts_code=INDEX,
                         start_date=start, end_date=end)
    if px.empty or mkt.empty:
        detail = "; ".join(x for x in [px_err, mkt_err] if x)
        raise RuntimeError(
            f"行情或指数数据为空，无法做事件研究。原因：{detail or '接口无返回'}。"
            "若为 token 频率限制，请稍后再试或换用快照内的公司。"
        )

    px = _folded(px)
    mkt = _folded(mkt)
    mkt["mkt_ret"] = mkt["ret"]
    cal_dates = mkt.trade_date.tolist()
    cal = {d: i for i, d in enumerate(cal_dates)}

    # 事件日 → 最近交易日（顺延）
    if not event_date:
        event_date = str(px.trade_date.max().date()).replace("-", "")
    dt = pd.to_datetime(event_date, format="%Y%m%d", errors="coerce")
    t0 = next((d for d in cal_dates if d >= dt), None) if pd.notna(dt) else None
    if t0 is None:
        raise RuntimeError("找不到事件日对应的交易日")

    px = px.merge(mkt[["trade_date", "mkt_ret"]], on="trade_date", how="inner")
    px["ti"] = px["trade_date"].map(cal)
    i0 = cal[t0]

    win = px[(px.ti >= i0 + EST_LO) & (px.ti <= i0 + PLOT_HI)].copy()
    est = win[(win.ti >= i0 + EST_LO) & (win.ti <= i0 + EST_HI)]
    if len(est) < 60:
        raise RuntimeError(f"估计窗交易日不足（{len(est)}<60），无法稳健估计")

    X = np.column_stack([np.ones(len(est)), est.mkt_ret.values])
    y = est.ret.values
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = coef
    resid = y - X @ coef
    sigma = np.sqrt((resid ** 2).sum() / max(len(est) - 2, 1))
    r2 = 1 - (resid ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)

    win["rel"] = win.ti - i0
    win["expected"] = alpha + beta * win.mkt_ret
    win["ar"] = win.ret - win.expected
    win["car"] = win.ar.cumsum()

    evt = win[win.rel.between(EVT_LO, EVT_HI)]
    car = evt.ar.sum()
    n = len(evt)
    t_stat = car / (sigma * np.sqrt(n)) if sigma > 0 else np.nan
    try:
        from scipy import stats as _s
        p_val = 2 * _s.t.sf(abs(t_stat), df=max(len(est) - 2, 1)) if np.isfinite(t_stat) else np.nan
    except Exception:  # noqa: BLE001
        p_val = np.nan

    paths = win[win.rel.between(PLOT_LO, PLOT_HI)][["rel", "ar", "car"]].copy()
    return {
        "source": "live",
        "ts_code": ts_code,
        "name": name,
        "industry": industry,
        "year": int(year),
        "event_date": str(event_date),
        "ann_date": str(ann_date),
        "roe": frow.get("roe", np.nan),
        "eps": frow.get("eps", np.nan),
        "grossprofit_margin": frow.get("grossprofit_margin", np.nan),
        "netprofit_margin": frow.get("netprofit_margin", np.nan),
        "debt_to_assets": frow.get("debt_to_assets", np.nan),
        "alpha": alpha,
        "beta": beta,
        "r2": r2,
        "n_est": len(est),
        "car": car,
        "t_stat": t_stat,
        "p_value": p_val,
        "paths": paths,
        "text": build_text(frow),
    }


# ---------------------------------------------------------------- 主入口
def analyze(ts_code, year, force_live=False):
    """混合分析：快照优先，未命中或强制则实时拉取。结果进程内缓存。"""
    year = int(year)
    key = (ts_code, year, force_live)
    if key in _CACHE:
        return _CACHE[key]
    result = None
    if not force_live:
        result = _from_snapshot(ts_code, year)
    if result is None:
        result = _from_live(ts_code, year)
    _CACHE[key] = result
    return result
