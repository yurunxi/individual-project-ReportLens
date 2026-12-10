"""
年报棱镜 ReportLens — 进阶分析模块（进阶版专用）

把「年报文本」和「市场反应」真正量化地连接起来，并给出学术论文里常见的统计
检验与回归结果。全部基于 data/ 下的真实快照计算，不引入任何模拟数据。

内容一览
--------
1. 文本情绪代理指标：由年报摘要中的真实财务指标（ROE / EPS / 毛利率 / 净利率 /
   资产负债率）标准化后加权合成，作为「这份年报偏正面还是偏负面」的代理变量。
   说明：年报全文接口无权限，无法做真正的词袋情感分析；用指标合成是可行且诚实的
   简化做法，所有局限都会在页面上明确标注。
2. 文本情绪 × 市场反应：Pearson / Spearman 相关、高/低情绪分组 t 检验、散点+拟合线。
3. 行业异质性检验：Kruskal-Wallis H（非参数）+ 单因素方差分析（ANOVA）。
4. 多窗口稳健性：[-1,+1] / [-3,+3] / [-5,+5] / [0,+5] / [-5,-1] / [0,+10] 的 CAR 对比。
5. 多元 OLS 回归：CAR ~ 情绪 + ROE + 资产负债率 + β，报告系数 / t / p / R² / 调整 R²。

所有函数都是纯函数（不依赖 Streamlit），便于单独测试与复用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 情绪合成权重：盈利能力正相关，杠杆负相关；权重之和的绝对值为 1
SENT_WEIGHTS = {
    "roe": 0.30,
    "eps": 0.20,
    "grossprofit_margin": 0.20,
    "netprofit_margin": 0.20,
    "debt_to_assets": -0.10,
}

# 多窗口定义（相对披露日的交易日）
WINDOWS = {
    "[-1,+1]": (-1, 1),
    "[-3,+3]": (-3, 3),
    "[-5,+5]": (-5, 5),
    "[0,+5]": (0, 5),
    "[-5,-1]": (-5, -1),
    "[0,+10]": (0, 10),
}

# 回归默认变量
# 主模型：情绪为核心解释变量，β 控制风险（β 不是情绪合成成分，避免共线性）
REGRESSORS = ["sentiment", "beta"]
# 稳健性模型：把情绪拆回原始财务指标
RAW_REGRESSORS = ["roe", "grossprofit_margin", "debt_to_assets", "beta"]
REGRESS_LABELS = {
    "sentiment": "文本情绪（标准化）",
    "roe": "ROE（%）",
    "grossprofit_margin": "销售毛利率（%）",
    "netprofit_margin": "销售净利率（%）",
    "debt_to_assets": "资产负债率（%）",
    "beta": "β（波动敏感度）",
}


# ---------------------------------------------------------------- 工具
def _num(s):
    """转成数值型 Series，非法值变 NaN。"""
    return pd.to_numeric(s, errors="coerce")


def _zscore(s):
    """样本内标准化（ddof=0）；标准差为 0 或缺失时返回全 0。"""
    s = _num(s)
    mu = s.mean()
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mu) / sd


# ---------------------------------------------------------------- 1. 情绪
def build_sentiment(texts: pd.DataFrame) -> pd.DataFrame:
    """由真实财务指标合成文本情绪代理指标。

    返回在 texts 基础上新增：
    - sentiment_raw：加权 z-score 合成分（近似 [-1,1] 区间）
    - sentiment：再标准化后的得分，回归系数可直接解释为「情绪每高 1 个标准差」
    - sentiment_label：正面 / 中性 / 负面（按三分位切分）
    """
    t = texts.copy()
    acc = pd.Series(0.0, index=t.index)
    wsum = pd.Series(0.0, index=t.index)
    for col, w in SENT_WEIGHTS.items():
        if col not in t.columns:
            continue
        z = _zscore(t[col])
        available = z.notna()
        acc = acc.add(z.fillna(0.0) * w, fill_value=0.0)
        wsum = wsum.add(available.astype(float) * abs(w), fill_value=0.0)

    raw = acc / wsum.replace(0.0, np.nan)
    t["sentiment_raw"] = raw
    t["sentiment"] = _zscore(raw)

    valid = t["sentiment_raw"].dropna()
    if len(valid) >= 6:
        q1, q2 = valid.quantile(1 / 3), valid.quantile(2 / 3)
        t["sentiment_label"] = np.select(
            [t["sentiment_raw"] < q1, t["sentiment_raw"] <= q2],
            ["负面", "中性"],
            default="正面",
        )
    else:
        t["sentiment_label"] = "中性"
    return t


# ---------------------------------------------------------------- 2. 相关性
def correlation_tests(df: pd.DataFrame, x="sentiment_raw", y="car") -> dict:
    """Pearson 与 Spearman 相关检验。"""
    d = pd.DataFrame({"x": _num(df[x]), "y": _num(df[y])}).dropna()
    out = {"n": int(len(d)), "pearson_r": np.nan, "pearson_p": np.nan,
           "spearman_r": np.nan, "spearman_p": np.nan}
    if len(d) < 8 or d["x"].nunique() < 3 or d["y"].nunique() < 3:
        return out
    try:
        from scipy import stats as _s

        pr, pp = _s.pearsonr(d["x"], d["y"])
        sr, sp = _s.spearmanr(d["x"], d["y"])
        out.update(pearson_r=float(pr), pearson_p=float(pp),
                   spearman_r=float(sr), spearman_p=float(sp))
    except Exception:  # noqa: BLE001
        pass
    return out


def group_test(df: pd.DataFrame, x="sentiment_raw", y="car") -> dict:
    """高情绪组 vs 低情绪组的 CAR 差异（Welch t 检验，不假设等方差）。"""
    d = pd.DataFrame({"x": _num(df[x]), "y": _num(df[y])}).dropna()
    out = {"n_high": 0, "n_low": 0, "mean_high": np.nan, "mean_low": np.nan,
           "diff": np.nan, "t": np.nan, "p": np.nan}
    if len(d) < 9:
        return out
    hi = d[d["x"] >= d["x"].quantile(2 / 3)]["y"]
    lo = d[d["x"] <= d["x"].quantile(1 / 3)]["y"]
    out.update(n_high=int(len(hi)), n_low=int(len(lo)),
               mean_high=float(hi.mean()), mean_low=float(lo.mean()),
               diff=float(hi.mean() - lo.mean()))
    if len(hi) >= 3 and len(lo) >= 3:
        try:
            from scipy import stats as _s

            t, p = _s.ttest_ind(hi, lo, equal_var=False)
            out.update(t=float(t), p=float(p))
        except Exception:  # noqa: BLE001
            pass
    return out


# ---------------------------------------------------------------- 3. 行业检验
def industry_tests(events: pd.DataFrame, min_n=3) -> dict:
    """行业间 CAR 差异的 Kruskal-Wallis H 检验 + 单因素 ANOVA。

    仅纳入事件数 >= min_n 的行业，避免小样本把检验带偏。
    """
    d = events.copy()
    d["car"] = _num(d["car"])
    counts = d.groupby("industry")["car"].count()
    keep = counts[counts >= min_n].index
    groups, names = [], []
    for name, g in d[d["industry"].isin(keep)].groupby("industry"):
        v = g["car"].dropna().values
        if len(v) >= min_n:
            groups.append(v)
            names.append(name)

    out = {"n_groups": len(groups), "industries": names,
           "kruskal_H": np.nan, "kruskal_p": np.nan,
           "anova_F": np.nan, "anova_p": np.nan, "excluded": []}
    excluded = [i for i in counts.index if i not in keep]
    out["excluded"] = excluded
    if len(groups) >= 2:
        try:
            from scipy import stats as _s

            H, pH = _s.kruskal(*groups)
            F, pF = _s.f_oneway(*groups)
            out.update(kruskal_H=float(H), kruskal_p=float(pH),
                       anova_F=float(F), anova_p=float(pF))
        except Exception:  # noqa: BLE001
            pass
    return out


def industry_table(events: pd.DataFrame) -> pd.DataFrame:
    """行业描述统计：事件数、均值/中位数 CAR、正向占比、平均 β、标准差。"""
    d = events.copy()
    for c in ["car", "beta", "p_value"]:
        d[c] = _num(d[c])
    g = d.groupby("industry").agg(
        n=("car", "count"),
        mean_car=("car", "mean"),
        median_car=("car", "median"),
        std_car=("car", "std"),
        pos_rate=("car", lambda s: float((s > 0).mean())),
        mean_beta=("beta", "mean"),
        sig_rate=("p_value", lambda s: float((s < 0.05).mean())),
    ).reset_index()
    return g.sort_values("mean_car", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 4. 多窗口
def window_car(paths: pd.DataFrame) -> pd.DataFrame:
    """基于每日 AR 路径，计算每个 (公司, 年份) 在多个事件窗的 CAR。"""
    p = paths.copy()
    p["ar"] = _num(p["ar"])
    p["rel"] = _num(p["rel"])
    rows = []
    for (code, year), g in p.groupby(["ts_code", "year"]):
        row = {"ts_code": code, "year": int(year)}
        for name, (lo, hi) in WINDOWS.items():
            seg = g[g["rel"].between(lo, hi)]
            row[name] = float(seg["ar"].sum()) if len(seg) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def window_summary(paths_or_wc: pd.DataFrame, is_window_frame=False) -> pd.DataFrame:
    """多窗口 CAR 的样本均值 / 中位数 / 正向占比 / 显著性，用于稳健性表。"""
    wc = paths_or_wc if is_window_frame else window_car(paths_or_wc)
    rows = []
    for name in WINDOWS:
        if name not in wc.columns:
            continue
        v = pd.to_numeric(wc[name], errors="coerce").dropna()
        if not len(v):
            continue
        rows.append({
            "事件窗": name,
            "平均CAR": float(v.mean()),
            "中位CAR": float(v.median()),
            "正向占比": float((v > 0).mean()),
            "样本数": int(len(v)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. 回归
def ols(df: pd.DataFrame, y="car", xs=None) -> dict | None:
    """普通最小二乘回归，返回系数表与拟合优度。

    y 与 xs 会先做列表删除（dropna），系数按原始量纲估计；
    情绪变量建议传入已标准化的 sentiment，系数即「每 1 个标准差」的效应。
    """
    xs = xs or REGRESSORS
    cols = [y] + list(xs)
    d = df[cols].apply(_num).dropna()
    n, k = len(d), len(xs)
    if n <= k + 1:
        return None
    X = np.column_stack([np.ones(n)] + [d[x].values for x in xs])
    Y = d[y].values
    try:
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    resid = Y - X @ beta
    dof = n - k - 1
    sigma2 = float((resid ** 2).sum() / dof)
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        tvals = beta / se
    try:
        from scipy import stats as _s

        pvals = 2 * _s.t.sf(np.abs(tvals), df=dof)
    except Exception:  # noqa: BLE001
        pvals = np.full(k + 1, np.nan)

    ss_tot = float(((Y - Y.mean()) ** 2).sum())
    r2 = 1 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1 - (1 - r2) * (n - 1) / dof if np.isfinite(r2) else np.nan

    table = pd.DataFrame({
        "变量": ["常数项"] + [REGRESS_LABELS.get(x, x) for x in xs],
        "系数": beta,
        "标准误": se,
        "t 值": tvals,
        "p 值": pvals,
    })
    return {"n": n, "k": k, "table": table, "r2": r2, "adj_r2": adj_r2,
            "sigma": float(np.sqrt(sigma2)), "dof": dof}


# ---------------------------------------------------------------- 6. 其它
def corr_matrix(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """变量相关系数矩阵（Pearson，成对删除缺失）。"""
    cols = cols or ["car", "sentiment_raw", "roe", "eps",
                    "grossprofit_margin", "netprofit_margin", "debt_to_assets", "beta"]
    cols = [c for c in cols if c in df.columns]
    d = df[cols].apply(_num)
    return d.corr()


def bootstrap_mean_ci(values, n_boot=3000, alpha=0.05, seed=42):
    """均值的 Bootstrap 置信区间（重抽样），用于给 CAR 一个稳健区间。"""
    v = _num(pd.Series(values)).dropna().values
    if len(v) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def merge_sentiment_car(events: pd.DataFrame, texts: pd.DataFrame) -> pd.DataFrame:
    """把情绪指标（及财务指标）合并到事件表，得到一行一个年报事件的建模数据。

    财务指标存在 annual_texts 里、事件表里没有，所以一并带过来供回归使用；
    若事件表本来就有同名列则不重复合并，避免 _x/_y 后缀。
    """
    s = build_sentiment(texts)
    keep = ["ts_code", "year", "sentiment_raw", "sentiment", "sentiment_label"]
    metrics = ["roe", "eps", "grossprofit_margin", "netprofit_margin", "debt_to_assets"]
    cols = keep + [c for c in metrics if c in s.columns and c not in events.columns]
    merged = events.merge(s[cols], on=["ts_code", "year"], how="left")
    for c in ["car", "roe", "eps", "grossprofit_margin", "netprofit_margin",
              "debt_to_assets", "beta", "p_value", "car_win1", "car_post5"]:
        if c in merged.columns:
            merged[c] = _num(merged[c])
    return merged


def score_one(metrics: dict, ref_texts: pd.DataFrame) -> dict:
    """用样本内 z-score 参数给单个公司/年份打分（供实时分析的进阶视图使用）。

    metrics：包含 roe / eps / grossprofit_margin / netprofit_margin / debt_to_assets 的字典
    ref_texts：样本（annual_texts）用来提供均值、标准差与分位参考
    返回 sentiment_raw、在样本中的百分位、以及 正面/中性/负面 标签。
    """
    ref = build_sentiment(ref_texts)
    total, wsum = 0.0, 0.0
    for col, w in SENT_WEIGHTS.items():
        if col not in ref.columns:
            continue
        v = metrics.get(col)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        series = _num(ref[col]).dropna()
        if not len(series):
            continue
        mu, sd = float(series.mean()), float(series.std(ddof=0))
        z = 0.0 if (not np.isfinite(sd) or sd == 0) else (v - mu) / sd
        total += z * w
        wsum += abs(w)
    raw = total / wsum if wsum else np.nan
    ref_raw = ref["sentiment_raw"].dropna()
    pct = float((ref_raw < raw).mean()) if np.isfinite(raw) and len(ref_raw) else np.nan
    if not np.isfinite(pct):
        label = "未知"
    elif pct >= 2 / 3:
        label = "正面"
    elif pct <= 1 / 3:
        label = "负面"
    else:
        label = "中性"
    return {"sentiment_raw": raw, "percentile": pct, "label": label}
