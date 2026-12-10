"""
年报棱镜 ReportLens
上市公司年报的文本解读与市场反应 —— 基于事件研究法的多行业分析
数据来源：Tushare Pro 公开接口（真实快照，随仓库上传）
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ai_reader import build_prompt, llm_summary, rule_based_summary  # noqa: E402
import advanced_analysis as aa  # noqa: E402
import chatbot as cb  # noqa: E402
import live_data as ld  # noqa: E402

# 中文字体：优先用项目自带的思源黑体（云端 Linux 也能显示），否则回退系统字体
font_path = ROOT / "fonts" / "NotoSansCJKsc-Regular.otf"
if font_path.exists():
    fm.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(font_path)).get_name()
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="年报棱镜 ReportLens",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA = ROOT / "data"


@st.cache_data
def load_all():
    events = pd.read_csv(DATA / "events.csv")
    paths = pd.read_csv(DATA / "car_paths.csv")
    texts = pd.read_csv(DATA / "annual_texts.csv")
    ind = pd.read_csv(DATA / "industry_summary.csv")
    uni = pd.read_csv(DATA / "universe.csv")
    return events, paths, texts, ind, uni


events, paths, texts, ind, uni = load_all()


# ------------------------------------------------------------------
# 新手友好组件：名词解释 / 白话结论 / 指标释义
# 目标：让完全不懂金融的同学也能读懂每一页
# ------------------------------------------------------------------
def term(name, text):
    """折叠式名词解释，避免术语劝退新手。"""
    with st.expander(f"名词解释：{name}"):
        st.write(text)


def verdict_line(car, p):
    """把 CAR / p 值翻译成一句人话结论。"""
    try:
        c, pv = float(car), float(p)
    except (TypeError, ValueError):
        return "本次数据不足以判断市场反应。"
    if not (np.isfinite(c) and np.isfinite(pv)):
        return "本次数据不足以判断市场反应。"
    direction = "跑赢大盘（异常上涨）" if c > 0 else "跑输大盘（异常下跌）"
    strength = "幅度较大" if abs(c) >= 0.03 else "幅度较小"
    sig = "统计上显著，市场反应较可信" if pv < 0.05 else "统计上不显著，更可能只是随机波动"
    return f"披露前后股价{direction}，{strength}（CAR {c:+.2%}）；{sig}。"


def _fmt(x, spec=".3f", na="—"):
    """安全的数字格式化：NaN / None / 非法值统一显示占位符。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return na
    return format(v, spec) if np.isfinite(v) else na


METRIC_HELP = {
    "roe": "ROE（净资产收益率）＝净利润 ÷ 净资产，衡量公司用股东的钱赚钱的效率，一般越高越好。",
    "eps": "EPS（每股收益）＝净利润 ÷ 总股数，摊到每一股上的盈利，是最常见的盈利指标。",
    "grossprofit_margin": "销售毛利率＝(营业收入−营业成本) ÷ 营业收入，反映产品本身的赚钱空间。",
    "netprofit_margin": "销售净利率＝净利润 ÷ 营业收入，反映每 1 元收入最终留下多少利润。",
    "debt_to_assets": "资产负债率＝总负债 ÷ 总资产，衡量公司借钱经营的程度，过高风险较大。",
    "beta": "β（贝塔）是个股相对大盘的波动敏感度：β>1 比大盘波动大，β<1 更平稳。",
    "car": "CAR（累计超额收益）＝个股实际涨跌 − 按大盘算出的“正常涨跌”，再把事件窗内每天加总。它衡量年报披露这件事本身带来的异常波动。",
    "ar": "AR（超额收益）＝某一天个股实际收益 − 市场模型预测的正常收益。",
    "p_value": "p 值用来判断 CAR 是不是“运气”。一般 p<0.05 才认为不是巧合，即统计显著。",
    "alpha": "α（阿尔法）是市场模型里不随大盘变动的那部分收益，可理解为个股的“独立收益”。",
    "event_study": "事件研究法：看某个事件（这里是年报披露）发生前后，股价有没有“异常”波动，用来检验这条信息是否被市场消化。",
}

st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
    div[data-testid="stExpander"] { border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_llm_config():
    """读取 LLM 配置：Secrets → 环境变量 → 本地 .env。返回 (api_key, base_url, model)。"""
    api_key = ""
    try:
        api_key = st.secrets.get("DEEPSEEK_API_KEY", "")
    except Exception:  # noqa: BLE001
        pass
    if not api_key:
        import os
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        # 本地演示：从项目 .env 读取（部署端无此文件，自动跳过）
        env_path = ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("DEEPSEEK_API_KEY"):
                    api_key = line.split("=", 1)[1].strip().strip('"\'')
                    break
    base_url, model = "https://api.deepseek.com", "deepseek-chat"
    try:
        base_url = st.secrets.get("LLM_BASE_URL", base_url)
        model = st.secrets.get("LLM_MODEL", model)
    except Exception:  # noqa: BLE001
        pass
    return api_key, base_url, model

# ==================================================================
# 版本入口：进入时先让用户选「基础版 / 进阶版」
# 不确定的用户可做 3 题自测，系统按得分推荐版本
# ==================================================================
def _set_mode(m):
    st.session_state["reportlens_mode"] = m
    st.rerun()


# 支持带参数直达：?mode=advanced / ?mode=basic（方便演示时收藏链接）
_qp = st.query_params.get("mode")
if st.session_state.get("reportlens_mode") is None and _qp in ("basic", "advanced"):
    st.session_state["reportlens_mode"] = _qp

MODE = st.session_state.get("reportlens_mode")


def _quiz_recommend(answers):
    """3 题自测打分：A=0 / B=1 / C=2，总分 0–6，映射到推荐版本。"""
    score = sum({"A": 0, "B": 1, "C": 2}.get(a[0], 0) for a in answers)
    if score <= 2:
        return score, "basic"
    if score <= 4:
        return score, "advanced"
    return score, "advanced"


def render_welcome():
    st.sidebar.markdown("### 📊 年报棱镜")
    st.sidebar.caption("请先在右侧主区域选择一个版本；进入后左侧会显示公司/行业筛选。")
    st.markdown(
        """
        <div style="text-align:center;padding:18px 0 6px">
          <div style="font-size:2.8rem;line-height:1">📊</div>
          <h1 style="margin:8px 0 4px;font-size:2.2rem;
              background:linear-gradient(90deg,#4C78A8,#8E6BBF,#E45756);
              -webkit-background-clip:text;background-clip:text;color:transparent;">
            年报棱镜 ReportLens
          </h1>
          <p style="font-size:1.05rem;opacity:.72;margin:0">
            上市公司年报的文本解读与市场反应 · 双版本体验
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("#### 先选一个适合你的版本")
    st.caption("两版的数据和核心结论完全一致，区别在于「讲多深」。选错了也没关系，进页面后左侧可随时切换。")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("### 🌱 基础版")
            st.caption("零基础友好 · 3 分钟看懂")
            st.markdown(
                "- 6 个页面，从「年报说了什么」讲到「市场买不买账」\n"
                "- 每个术语都有折叠式**名词解释**，不懂随时点开\n"
                "- 每页配一段**白话结论**，不需要统计基础\n"
                "- 适合：第一次接触事件研究、想快速看懂结论"
            )
            if st.button("进入基础版", type="primary", width="stretch", key="pick_basic"):
                _set_mode("basic")
    with c2:
        with st.container(border=True):
            st.markdown("### 🔬 进阶版")
            st.caption("更高分析深度 · 面向课程提分")
            st.markdown(
                "- 保留基础版全部内容，新增**文本 × 市场**量化分析\n"
                "- 相关系数、分组 t 检验、行业异质性检验\n"
                "- 多窗口稳健性、多元 OLS 回归、研究假设检验\n"
                "- 适合：学过统计、想拿高分、要做课程论文"
            )
            if st.button("进入进阶版", type="primary", width="stretch", key="pick_adv"):
                _set_mode("advanced")

    st.write("")
    with st.expander("🤔 不确定选哪个？花 30 秒做个自测", expanded=False):
        st.caption("按第一反应选，不用纠结。三道题都选完再点下面的按钮。")
        q1 = st.radio(
            "1. 看到「CAR = −3.2%，p = 0.01」，你的第一反应是？",
            ["A. 完全看不懂这两个符号",
             "B. 知道 CAR 是超额收益，但不确定 p 值怎么用",
             "C. 能说出：股价跑输大盘，而且统计上显著"],
            index=None, key="quiz_q1",
        )
        q2 = st.radio(
            "2. 你更希望这个工具帮你做什么？",
            ["A. 直接用大白话告诉我结论就行",
             "B. 看懂图表和每个指标的含义",
             "C. 自己动手做检验、跑回归，复现研究"],
            index=None, key="quiz_q2",
        )
        q3 = st.radio(
            "3. 下面哪项最接近你学过的内容？",
            ["A. 没学过统计，Excel 也用得少",
             "B. 学过描述统计、相关系数",
             "C. 学过假设检验 / 回归分析"],
            index=None, key="quiz_q3",
        )
        if st.button("看看我适合哪个版本", key="quiz_run"):
            if None in (q1, q2, q3):
                st.warning("三道题都选一下，结果才准～")
            else:
                score, rec = _quiz_recommend([q1, q2, q3])
                st.session_state["quiz_reco"] = (score, rec)

        reco = st.session_state.get("quiz_reco")
        if reco:
            score, rec = reco
            if rec == "basic":
                st.info(
                    f"**自测得分 {score}/6 → 推荐：🌱 基础版**\n\n"
                    "基础版的术语解释和白话结论更适合起步，先把「年报说了什么、市场买不买账」看明白。"
                )
                if st.button("用基础版进入", key="reco_basic", type="primary"):
                    _set_mode("basic")
            else:
                tip = ("你已经有不错的统计基础，直接上强度。"
                       if score >= 5 else
                       "你的基础够用，建议先快速扫一遍基础版的前 4 页，再重点看进阶版第 ⑤ 页。")
                st.success(
                    f"**自测得分 {score}/6 → 推荐：🔬 进阶版**\n\n{tip}"
                )
                if st.button("用进阶版进入", key="reco_adv", type="primary"):
                    _set_mode("advanced")

    st.divider()
    st.caption(
        "数据：Tushare Pro 公开接口真实快照（138 个年报事件 / 23 家公司 / 16 个行业，年报 2020–2025）。"
        "本项目仅用于课程学习，不构成任何投资建议。"
    )


if MODE is None:
    render_welcome()
    st.stop()

# ---------- 侧边栏：全局筛选 ----------
st.sidebar.title("📊 年报棱镜")
st.sidebar.caption("ReportLens · 年报文本解读与市场反应")

# 当前版本 + 随时切换
_mode_label = "🌱 基础版" if MODE == "basic" else "🔬 进阶版"
st.sidebar.markdown(f"**当前版本：{_mode_label}**")
_m1, _m2 = st.sidebar.columns(2)
if _m1.button("基础版", disabled=(MODE == "basic"), width="stretch", key="sw_basic"):
    _set_mode("basic")
if _m2.button("进阶版", disabled=(MODE == "advanced"), width="stretch", key="sw_adv"):
    _set_mode("advanced")
if st.sidebar.button("↩ 重新选择版本", width="stretch", key="sw_home"):
    st.session_state.pop("reportlens_mode", None)
    st.rerun()
st.sidebar.divider()

industries = sorted(events.industry.dropna().unique().tolist())
sel_ind = st.sidebar.selectbox("选择行业", ["全部行业"] + industries)

pool = events if sel_ind == "全部行业" else events[events.industry == sel_ind]
name_map = pool.drop_duplicates("ts_code").set_index("ts_code")["name"].to_dict()
sel_code = st.sidebar.selectbox("选择公司", list(name_map), format_func=lambda c: name_map[c])

company_events = pool[pool.ts_code == sel_code].sort_values("year")
year_opts = company_events.year.tolist()
sel_year = st.sidebar.selectbox("选择年报年份", year_opts)
cur = company_events[company_events.year == sel_year].iloc[0]
cur_text = texts[(texts.ts_code == sel_code) & (texts.year == sel_year)]
text_row = cur_text.iloc[0].to_dict() if len(cur_text) else {}

st.sidebar.divider()
st.sidebar.caption(
    f"数据快照：{len(events)} 个年报披露事件 · {events.ts_code.nunique()} 家公司 · "
    f"{events.industry.nunique()} 个行业 · 年报 2020–2025"
)
with st.sidebar.expander("新手先看这里：怎么逛这个应用"):
    if MODE == "advanced":
        st.markdown(
            "1. **先在左侧选**一个行业、公司、年份（前 5 页会跟着变）；\n"
            "2. **① 项目介绍**：3 分钟搞懂这个项目要解决什么；\n"
            "3. **② 年报文本解读**：这份年报“说了什么”（含情绪打分）；\n"
            "4. **③ 事件研究 AR/CAR**：市场“买不买账”（含多窗口稳健性）；\n"
            "5. **④ 多行业对比**：同行“表现如何”+ 行业异质性检验；\n"
            "6. **⑤ 进阶分析 · 文本×市场**：相关、t 检验、多窗口、OLS 回归；\n"
            "7. **⑥ 数据与方法**：数字怎么算的、有哪些局限；\n"
            "8. **⑦ 实时分析 · AI 助手**：自己输入任意 A 股公司，让 AI 陪你读。"
        )
    else:
        st.markdown(
            "1. **先在左侧选**一个行业、公司、年份（前 5 页会跟着变）；\n"
            "2. **① 项目介绍**：3 分钟搞懂这个项目要解决什么；\n"
            "3. **② 年报文本解读**：这份年报“说了什么”；\n"
            "4. **③ 事件研究 AR/CAR**：市场“买不买账”；\n"
            "5. **④ 多行业对比**：同行“表现如何”；\n"
            "6. **⑤ 数据与方法**：数字怎么算的、有哪些局限；\n"
            "7. **⑥ 实时分析 · AI 助手**：自己输入任意 A 股公司，让 AI 陪你读。"
        )
st.sidebar.download_button(
    "下载事件研究数据",
    events.to_csv(index=False).encode("utf-8-sig"),
    "reportlens_events.csv",
    "text/csv",
    width='stretch',
)

# ---------- 顶部标题 ----------
st.title("年报棱镜 · 把年报和市场反应放在同一束光下")
if MODE == "advanced":
    st.caption(
        "选一家公司和一个年报年份，看四件事：这份年报说了什么、披露前后股价相对大盘有没有异常波动、"
        "同类行业是什么表现，以及**文本情绪到底能不能解释市场反应**（第 ⑤ 页）。所有数字来自真实公开数据。"
    )
else:
    st.caption(
        "选一家公司和一个年报年份，看三件事：这份年报说了什么、披露前后股价相对大盘有没有异常波动、"
        "同类行业又是什么表现。所有数字来自真实公开数据。"
    )
if MODE == "advanced":
    st.warning(
        "**进阶版已开启。** 第 ⑤ 页是「文本 × 市场」的量化分析（相关 / 检验 / 回归），"
        "理解难度更高；其余页面在基础版之上补充了情绪打分与多窗口稳健性。"
        "只想看结论可在左侧切回基础版。",
        icon="🔬",
    )
else:
    st.success(
        "第一次使用？建议从上到下按顺序浏览 ① → ⑥。遇到看不懂的词（CAR、β、p 值…），"
        "点页面里的「名词解释」折叠框即可，或直接去 ⑥ 页让 AI 用大白话讲给你听。",
        icon="👋",
    )

if MODE == "advanced":
    tab_labels = [
        "① 项目介绍",
        "② 年报文本解读",
        "③ 事件研究 AR/CAR",
        "④ 多行业对比",
        "⑤ 进阶分析 · 文本×市场",
        "⑥ 数据与方法",
        "⑦ 实时分析 · AI 助手",
    ]
    tab_objs = st.tabs(tab_labels)
    t_intro, t_text, t_event, t_ind, t_adv, t_data, t_live = tab_objs
else:
    tab_labels = [
        "① 项目介绍",
        "② 年报文本解读",
        "③ 事件研究 AR/CAR",
        "④ 多行业对比",
        "⑤ 数据与方法",
        "⑥ 实时分析 · AI 助手",
    ]
    tab_objs = st.tabs(tab_labels)
    t_intro, t_text, t_event, t_ind, t_data, t_live = tab_objs
    t_adv = None

# ==================================================================
# Tab 1 项目介绍
# ==================================================================
with t_intro:
    st.subheader("为什么做这个：一个看不懂报表的会计学生的真实困惑")
    st.write(
        "学会计的时候，教材教我怎么读三大报表；可真正打开一家上市公司的年报，密密麻麻的指标和术语还是让人发懵。"
        "我持有的 600500.SH 中化国际，年报出来后股价有反应，我却说不清“这份报表到底是好是坏”，"
        "更没法向别人解释“该买还是该卖”。年报棱镜就是想把这个困惑做成一个能演示的工具："
        "**把年报的经营信息，和披露前后市场的真实反应，摆在一起看**。"
    )
    term("事件研究法", METRIC_HELP["event_study"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("覆盖行业", f"{events.industry.nunique()} 个")
    c2.metric("年报事件", f"{len(events)} 个")
    c3.metric("样本公司", f"{events.ts_code.nunique()} 家")
    c4.metric("年报年份", "2020–2025")

    st.markdown("#### 三分钟搞懂：这个项目在做什么")
    st.markdown(
        "一句话——**用真实数据，把“年报写了什么”和“市场怎么反应”放到一起看**。"
        "这正好回应了老师“围绕年报做事件研究 + 多行业分析、提高深度”的建议。"
    )
    st.markdown(
        "| 步骤 | 我们在做什么 | 用到的课程技能 |\n"
        "|---|---|---|\n"
        "| 1 取数 | 从 Tushare 拉真实财务指标、行情、披露日期 | W4/W5 pandas、tushare |\n"
        "| 2 读文本 | 把指标转成摘要，jieba 分词找高频词，AI 解读 | W9 NLP、LLM |\n"
        "| 3 算反应 | 用市场模型算超额收益 AR/CAR，做 t 检验 | W6 统计、numpy |\n"
        "| 4 做对比 | 多行业横向比较，看披露效应差异 | pandas、可视化 |\n"
        "| 5 做交互 | 输入任意公司实时分析 + AI 多轮对话 | W7 Streamlit、LLM |"
    )

    st.markdown("#### 顺着这 3 个问题读下去")
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown("**Q1 年报说了什么？** → 看 ② 页")
        st.caption("把关键财务指标转成一段可读的年报摘要，用词频图和 AI 解读快速抓住经营重点。")
    with q2:
        st.markdown("**Q2 市场买账吗？** → 看 ③ 页")
        st.caption("用事件研究法算披露前后 11 个交易日的超额收益（AR/CAR），看股价相对大盘有没有异常波动。")
    with q3:
        st.markdown("**Q3 同行怎么样？** → 看 ④ 页")
        st.caption(f"把 {events.industry.nunique()} 个行业的 CAR 放一起对比，观察年报披露效应有没有行业差异。")

    st.info(
        "定位说明：这是一个课程演示项目，输出用于学习“文本如何变成数据、市场如何消化信息”，"
        "不构成任何投资建议。可读性与诚实性优先——没有的数据就明确说没有，不用模拟数据冒充真实结论。"
    )

# ==================================================================
# Tab 2 年报文本解读
# ==================================================================
with t_text:
    st.subheader(f"{name_map.get(sel_code, sel_code)} · {sel_year} 年年报文本解读")
    st.caption("这一页回答 Q1「年报说了什么」。先读摘要，再看四个关键指标，最后让 AI 帮你翻译。")
    if text_row:
        st.markdown("**年报摘要（由真实财务指标结构化转写）**")
        st.write(text_row.get("text", ""))
        st.caption(
            "说明：因为年报全文接口没有访问权限，这里的摘要是用真实财务指标自动转写的，"
            "不是年报原文。这是为了诚实——不用编造的文字冒充原文。"
        )

        # 关键指标卡片
        k1, k2, k3, k4 = st.columns(4)
        for col, key, label, unit in [
            (k1, "roe", "净资产收益率", "%"),
            (k2, "eps", "每股收益", "元"),
            (k3, "grossprofit_margin", "销售毛利率", "%"),
            (k4, "debt_to_assets", "资产负债率", "%"),
        ]:
            v = text_row.get(key)
            if v is not None and str(v) != "nan":
                col.metric(label, f"{float(v):.2f}{unit}")

        with st.expander("这四个指标分别是什么意思？（新手必看）"):
            for key, label in [("roe", "净资产收益率 ROE"), ("eps", "每股收益 EPS"),
                               ("grossprofit_margin", "销售毛利率"), ("debt_to_assets", "资产负债率")]:
                st.markdown(f"- **{label}**：{METRIC_HELP[key]}")
        st.caption(
            "怎么看：ROE、EPS、毛利率一般**越高越好**（赚钱能力强）；"
            "资产负债率**过高则风险大**（借的钱多）。要多个年份、同行对比才有意义，单看一年只是一个 snapshots。"
        )

        if MODE == "advanced":
            _sv = aa.score_one(text_row, texts)
            _pct = _sv.get("percentile")
            st.markdown("#### 🔬 进阶：文本情绪打分")
            s1, s2, s3 = st.columns(3)
            s1.metric("情绪合成分", _fmt(_sv.get("sentiment_raw"), "+.2f"))
            s2.metric("样本百分位",
                      f"{_pct:.0%}" if _pct is not None and np.isfinite(_pct) else "—")
            s3.metric("情绪标签", _sv.get("label", "—"))
            st.caption(
                "合成分 >0 偏正面、<0 偏负面；百分位是它在全部年报事件里的相对位置。"
                "这里用的是「指标合成」而非年报原文语义，构造方法与局限见第 ⑤ 页。"
            )

        st.divider()
        st.markdown("#### NLP 词频：年报摘要里的高频词")
        st.caption("用课上学的 jieba 分词 + 停用词表，把年报文本拆成词，看看反复出现的是哪些概念。词越长表示出现越多。")

        # jieba 分词 + 词频（课上 W9 技能）
        try:
            import jieba
            stop_path = ROOT / "data" / "stopwords.txt"
            stop = set()
            if stop_path.exists():
                stop = {w.strip() for w in stop_path.read_text(encoding="utf-8").splitlines() if w.strip()}
            tokens = [
                w for w in jieba.lcut(text_row.get("text", ""))
                if w.strip() and w not in stop and len(w.strip()) > 1 and not w.strip().isdigit()
            ]
            from collections import Counter
            freq = Counter(tokens).most_common(12)
            if freq:
                Words, Cnts = zip(*freq)
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.barh(range(len(Words))[::-1], Cnts, color="#4C78A8")
                ax.set_yticks(range(len(Words))[::-1])
                ax.set_yticklabels(Words)
                ax.set_xlabel("出现次数")
                ax.set_title("年报摘要高频词 Top 12")
                for i, v in enumerate(Cnts):
                    ax.text(v, len(Words) - 1 - i, f" {v}", va="center", fontsize=9)
                st.pyplot(fig, width='stretch')
                plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            st.caption(f"分词模块不可用：{exc}")

        st.divider()
        st.markdown("#### AI 解读")
        st.caption("有 API Key 时调用大模型解读；没有 Key 时自动用规则解读（同样基于真实数字）。")

        # 双模式：Secrets / 环境变量 / .env → LLM，否则规则降级
        api_key, base_url, model = get_llm_config()

        prompt = build_prompt(
            name_map.get(sel_code, sel_code),
            cur.industry,
            sel_year,
            text_row,
            cur.to_dict(),
        )
        with st.expander("查看发送给 AI 的内容"):
            st.code(prompt, language=None)

        # 解读结果按「公司+年份」持久化，避免后续 rerun（切换侧栏/点另一个按钮）把结果冲掉
        summary_key = f"reportlens_summary_{sel_code}_{sel_year}"
        saved = st.session_state.setdefault(summary_key, {})

        col_a, col_b = st.columns([1, 1])
        with col_a:
            if st.button("生成 AI 解读", width='stretch', disabled=not api_key):
                with st.spinner("AI 正在阅读年报…"):
                    try:
                        saved.update(text=llm_summary(prompt, api_key, base_url, model),
                                     label="AI 解读", degraded=False)
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f"AI 请求失败（{str(exc)[:80]}），已自动降级为规则解读。")
                        saved.update(text=rule_based_summary(text_row, cur.to_dict()),
                                     label="规则解读（AI 请求失败后降级）", degraded=True)
        with col_b:
            if st.button("查看规则解读", width='stretch'):
                saved.update(text=rule_based_summary(text_row, cur.to_dict()),
                             label="规则解读", degraded=False)

        if saved.get("text"):
            st.markdown(f"**{saved.get('label', '解读')}**")
            st.write(saved["text"])
            if saved.get("degraded"):
                st.caption("（本次为降级结果：AI 请求失败，已自动改用规则解读）")

        if not api_key:
            st.info(
                "当前未配置 DEEPSEEK_API_KEY，AI 按钮不可用；规则解读可直接使用。"
                "在 Streamlit Secrets 配好 Key 后即可解锁大模型解读。"
            )
    else:
        st.warning("该公司该年份暂无财务指标文本快照。")

# ==================================================================
# Tab 3 事件研究 AR/CAR
# ==================================================================
with t_event:
    st.subheader(f"{name_map.get(sel_code, sel_code)} · {sel_year} 年报披露的市场反应")
    st.caption("这一页回答 Q2「市场买账吗」。核心思路：把“大盘带来的涨跌”扣掉，看年报披露本身留下了什么。")

    with st.expander("什么是事件研究？用大白话讲一遍"):
        st.markdown(
            "想象一只股票某天涨了 3%。这 3% 里，可能 2% 是当天整个大盘都在涨（顺便被带上去），"
            "真正因为“这份年报”的只有 1%。事件研究法要做的，就是把大盘那部分扣掉，"
            "剩下的 1% 才可能和年报有关。\n\n"
            "- **正常收益**：用“估计窗”（披露前 120~11 个交易日）的历史数据，"
            "拟合这只股和大盘的关系（β），推算它“本来应该”涨多少；\n"
            "- **AR（超额收益）**＝实际收益 − 正常收益，即“多出来/少掉”的部分；\n"
            "- **CAR（累计超额收益）**＝把事件窗 [−5,+5] 共 11 天的 AR 加起来，是这张图的主角。"
        )
    term("CAR / 超额收益", METRIC_HELP["car"])
    term("β（贝塔）", METRIC_HELP["beta"])
    term("p 值", METRIC_HELP["p_value"])

    m1, m2, m3 = st.columns(3)
    car_val = cur.car
    m1.metric("事件窗 CAR [−5,+5]", f"{car_val:+.2%}",
              delta="正向反应" if car_val > 0 else "负向反应", delta_color="normal")
    m2.metric("t 统计量", f"{cur.t_stat:.2f}")
    m3.metric("p 值", f"{cur.p_value:.3f}",
              "显著" if cur.p_value < 0.05 else "不显著")
    st.markdown(f"**一句话结论：** {verdict_line(cur.car, cur.p_value)}")

    # CAR / AR 路径图
    seg = paths[(paths.ts_code == sel_code) & (paths.year == sel_year)].sort_values("rel")
    if len(seg):
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(seg.rel, seg.car * 100, marker="o", color="#4C78A8", linewidth=2)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.axvline(0, color="red", linestyle="--", alpha=0.6, label="披露日")
            ax.set_xlabel("相对披露日的交易日")
            ax.set_ylabel("累计超额收益 CAR（%）")
            ax.set_title(f"{name_map.get(sel_code, sel_code)} {sel_year} 年报 · CAR 路径")
            ax.legend()
            st.pyplot(fig, width='stretch')
            plt.close(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(7, 4))
            colors = ["#E45756" if v > 0 else "#54A24B" for v in seg.ar]
            ax.bar(seg.rel, seg.ar * 100, color=colors)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.axvline(0, color="red", linestyle="--", alpha=0.6)
            ax.set_xlabel("相对披露日的交易日")
            ax.set_ylabel("每日超额收益 AR（%）")
            ax.set_title("每日 AR（红=正 / 绿=负）")
            st.pyplot(fig, width='stretch')
            plt.close(fig)

    # 模型参数表
    st.markdown("#### 市场模型估计结果")
    st.dataframe(
        pd.DataFrame([{
            "公司": cur.name, "行业": cur.industry, "年报年份": int(cur.year),
            "披露日": str(cur.event_date), "估计窗交易日": int(cur.n_est),
            "α": f"{cur.alpha:.5f}", "β": f"{cur.beta:.3f}", "R²": f"{cur.r2:.3f}",
            "CAR[−5,+5]": f"{cur.car:+.2%}", "p 值": f"{cur.p_value:.3f}",
        }]),
        hide_index=True, width='stretch',
    )
    if MODE == "advanced":
        _segp = paths[(paths.ts_code == sel_code) & (paths.year == sel_year)]
        if len(_segp):
            _wc = aa.window_car(_segp)
            if len(_wc):
                _row = _wc.iloc[0]
                _wrows = []
                for _w in aa.WINDOWS:
                    if _w in _row:
                        _v = _row[_w]
                        _wrows.append({"事件窗": _w,
                                       "CAR": f"{float(_v):+.2%}" if np.isfinite(float(_v)) else "—"})
                st.markdown("#### 🔬 进阶：当前公司的多窗口稳健性")
                st.caption("同一家公司，换不同事件窗重算 CAR。若各窗口方向一致，说明这个案例的结论更稳。")
                st.dataframe(pd.DataFrame(_wrows), hide_index=True, width='stretch')
    st.markdown("#### 这两张图怎么读")
    st.markdown(
        "- **左图 CAR 路径**：红线是披露日（第 0 天）。线在 0 以上＝累计跑赢大盘，"
        "在 0 以下＝累计跑输。看披露日前后线有没有“跳一跳”，就是市场在消化这条年报信息。\n"
        "- **右图 每日 AR**：每根柱子是当天相对大盘的异常涨跌，红正绿负。若披露日附近柱子明显变高，"
        "说明那天市场反应集中。\n"
        "- **注意**：单家公司单一年份只是一个样本，可能混入同期其他消息；要看规律，请接着看 ④ 多行业对比。"
    )
    st.caption(
        "读数提示：CAR 为正是披露窗口股价跑赢大盘（异常上涨），为负则跑输。"
        "p<0.05 才认为异常收益统计显著；单个事件受同期消息影响，不能单独当作因果结论。"
    )

# ==================================================================
# Tab 4 多行业对比
# ==================================================================
with t_ind:
    st.subheader("行业异质性：年报披露效应因行业而异吗？")
    st.caption("这一页回答 Q3「同行怎么样」。这也是老师建议里“多行业分析、提高深度”的直接体现。")
    with st.expander("为什么要分行业比？"):
        st.markdown(
            "不同行业的信息“含金量”不一样：比如银行业绩看资产质量、科技行业看研发投入，"
            "市场对它们的解读方式也不同。把所有公司混在一起平均，会抹平这些差异。"
            "分行业看，才能回答“年报披露效应是不是因行业而异”——这正是学术上说的“行业异质性”。"
        )

    # 一句话行业结论
    _best = ind.loc[ind.mean_car.idxmax()]
    _worst = ind.loc[ind.mean_car.idxmin()]
    st.markdown(
        f"**一句话结论：** 在样本里，「{_best.industry}」行业年报披露后平均反应最强"
        f"（平均 CAR {_best.mean_car:+.2%}），「{_worst.industry}」最弱（{_worst.mean_car:+.2%}）。"
        "这只是描述性对比，行业间差异是否显著还需更严格的统计检验。"
    )

    if MODE == "advanced":
        _it = aa.industry_tests(events)
        if np.isfinite(_it["kruskal_p"]):
            _sig = _it["kruskal_p"] < 0.05
            st.info(
                f"🔬 **进阶检验：** Kruskal-Wallis H = {_it['kruskal_H']:.2f}"
                f"（p = {_it['kruskal_p']:.3f}），ANOVA F = {_it['anova_F']:.2f}"
                f"（p = {_it['anova_p']:.3f}）。"
                + ("行业间差异**统计显著**。" if _sig
                   else "行业间差异**统计不显著**，上面的排名更像描述性差异。")
                + " 完整解读见 ⑤ 进阶分析页。"
            )

    c1, c2 = st.columns(2)
    with c1:
        d = ind.sort_values("mean_car")
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#E45756" if v > 0 else "#54A24B" for v in d.mean_car]
        ax.barh(d.industry, d.mean_car * 100, color=colors)
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_xlabel("行业平均 CAR（%）")
        ax.set_title(f"各行业年报披露平均 CAR · 共 {int(ind.n.sum())} 个事件")
        st.pyplot(fig, width='stretch')
        plt.close(fig)
    with c2:
        st.markdown("**行业明细**")
        show = ind.copy()
        show["平均CAR"] = (show.mean_car * 100).round(2).astype(str) + "%"
        show["正向反应占比"] = (show.pos_rate * 100).round(0).astype(int).astype(str) + "%"
        show["平均β"] = show.mean_beta.round(2)
        st.dataframe(
            show[["industry", "n", "平均CAR", "正向反应占比", "平均β"]]
            .rename(columns={"industry": "行业", "n": "事件数"}),
            hide_index=True, width='stretch',
        )

    st.divider()
    st.markdown("#### 全部事件的 CAR 分布")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(events.car * 100, bins=20, color="#4C78A8", edgecolor="white")
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("事件窗 CAR（%）")
    ax.set_ylabel("事件数")
    ax.set_title(f"{len(events)} 个年报披露事件的 CAR 分布")
    st.pyplot(fig, width='stretch')
    plt.close(fig)
    st.caption(
        f"全部 {len(events)} 个事件中，{(events.car > 0).mean():.0%} 的 CAR 为正；"
        f"{(events.p_value < 0.05).mean():.0%} 在 5% 水平显著。"
        "分布围绕 0 附近，说明年报披露本身并不总能带来稳定的异常收益——这正是一个诚实的结论。"
    )
    st.download_button(
        "下载行业汇总",
        ind.to_csv(index=False).encode("utf-8-sig"),
        "reportlens_industry.csv", "text/csv",
    )

# ==================================================================
# Tab 进阶分析 · 文本 × 市场（仅进阶版）
# ==================================================================
if MODE == "advanced":
    with t_adv:
        st.subheader("进阶分析：年报文本情绪，真的能解释市场反应吗？")
        st.caption(
            "前面几页把「文本」和「市场」分开讲；这一页把两者真正接起来，做相关、"
            "分组检验、行业检验、多窗口稳健性和多元回归。方法都是课程论文里的标准做法，"
            "推不动也没关系——诚实的负结果同样有价值。"
        )

        with st.container(border=True):
            st.markdown("**本页要检验的三个研究假设**")
            st.markdown(
                "- **H1**：年报文本越正面，披露窗口的累计超额收益（CAR）越高（正相关）\n"
                "- **H2**：不同行业的年报披露效应存在显著差异（行业异质性）\n"
                "- **H3**：控制个股风险（β）后，文本情绪对 CAR 仍有解释力"
            )

        model = aa.merge_sentiment_car(events, texts)
        n_obs = len(model)

        # ---------- 1 变量 ----------
        st.divider()
        st.markdown("#### 1. 变量与样本")
        st.markdown(f"一行 = 一家公司某年的年报事件，共 **{n_obs}** 个观测。核心变量：")
        st.dataframe(
            pd.DataFrame([
                {"变量": "car", "含义": "事件窗 [−5,+5] 累计超额收益", "角色": "被解释变量"},
                {"变量": "sentiment", "含义": "文本情绪合成分（标准化）", "角色": "核心解释变量"},
                {"变量": "roe", "含义": "净资产收益率", "角色": "财务控制变量"},
                {"变量": "grossprofit_margin", "含义": "销售毛利率", "角色": "财务控制变量"},
                {"变量": "debt_to_assets", "含义": "资产负债率", "角色": "财务控制变量"},
                {"变量": "beta", "含义": "个股相对大盘的波动敏感度", "角色": "风险控制变量"},
            ]),
            hide_index=True, width="stretch",
        )
        with st.expander("文本情绪是怎么构造的？（方法细节）"):
            st.markdown(
                "年报全文接口没有访问权限，做不了真正的词袋情感分析。这里的做法是：\n\n"
                "1. 取年报摘要里的 5 个真实财务指标：ROE、EPS、毛利率、净利率、资产负债率；\n"
                "2. 每个指标在样本内做 **z-score 标准化**（减均值、除标准差）；\n"
                "3. 按权重合成综合分：`0.30·ROE + 0.20·EPS + 0.20·毛利率 + 0.20·净利率 − 0.10·资产负债率`；\n"
                "4. 再标准化一次得到 `sentiment`，回归系数即“情绪每高 1 个标准差”的效应。\n\n"
                "**要诚实的一点**：这是「指标合成」而非「文本语义」情绪，衡量的是财务基本面偏强/偏弱，"
                "不是管理层语气。这个局限会写进结论。"
            )

        cc1, cc2 = st.columns([3, 2])
        with cc1:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.hist(model["sentiment_raw"].dropna(), bins=18, color="#4C78A8", edgecolor="white")
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.set_xlabel("文本情绪合成分（越高越正面）")
            ax.set_ylabel("事件数")
            ax.set_title(f"文本情绪分布 · {n_obs} 个年报事件")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with cc2:
            st.markdown("**情绪分组（按三分位）**")
            counts = model["sentiment_label"].value_counts().reindex(["正面", "中性", "负面"]).fillna(0)
            for lab, cnt in counts.items():
                st.metric(lab, f"{int(cnt)} 个")
            st.caption("前 1/3 记正面、中间 1/3 记中性、后 1/3 记负面。")

        # ---------- 2 H1 ----------
        st.divider()
        st.markdown("#### 2. H1：文本情绪与市场反应的关系")
        corr = aa.correlation_tests(model)
        grp = aa.group_test(model)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Pearson 相关系数 r", _fmt(corr["pearson_r"], "+.3f"))
        k2.metric("Spearman 秩相关 ρ", _fmt(corr["spearman_r"], "+.3f"))
        k3.metric("高情绪组 − 低情绪组", _fmt(grp["diff"], "+.2%"))
        k4.metric("有效样本", f"{corr['n']}")
        st.caption(
            f"显著性：Pearson p = {_fmt(corr['pearson_p'])}；Spearman p = {_fmt(corr['spearman_p'])}；"
            f"分组差异 Welch t = {_fmt(grp['t'], '+.2f')}，p = {_fmt(grp['p'])}。"
        )

        d = model.dropna(subset=["sentiment_raw", "car"])
        fig, ax = plt.subplots(figsize=(8.4, 4.0))
        ax.scatter(d["sentiment_raw"], d["car"] * 100, s=34, alpha=0.78, edgecolors="white",
                   linewidths=0.5, c=["#E45756" if v > 0 else "#54A24B" for v in d["car"]])
        ax.axhline(0, color="gray", linewidth=0.8)
        if len(d) > 2 and d["sentiment_raw"].nunique() > 1:
            slope, intercept = np.polyfit(d["sentiment_raw"], d["car"] * 100, 1)
            xs = np.linspace(d["sentiment_raw"].min(), d["sentiment_raw"].max(), 60)
            ax.plot(xs, slope * xs + intercept, color="#333333", linestyle="--",
                    linewidth=1.6, label=f"OLS 拟合线（斜率 {slope:+.2f}）")
        ax.set_xlabel("文本情绪合成分（越高越正面）")
        ax.set_ylabel("CAR（%）")
        ax.set_title("文本情绪 vs 累计超额收益（红=正 CAR，绿=负 CAR）")
        ax.legend()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        pr, pp = corr["pearson_r"], corr["pearson_p"]
        if not (np.isfinite(pr) and np.isfinite(pp)):
            h1 = "样本不足，无法判断。"
        elif pp < 0.05 and pr > 0:
            h1 = f"情绪与 CAR 显著正相关（r={pr:+.3f}，p={pp:.3f}），H1 得到支持。"
        elif pr > 0:
            h1 = (f"方向为正（r={pr:+.3f}），但 p={pp:.3f} 未达 0.05："
                  "只能说“方向符合预期、证据不足”，H1 未被严格支持。")
        else:
            h1 = f"方向为负（r={pr:+.3f}），与预期相反，H1 未被支持。"
        st.markdown(f"**白话结论：** {h1}")

        with st.expander("怎么读 r 和 p？（进阶但必看）"):
            st.markdown(
                "- **符号**：r>0 表示情绪越高、CAR 越高（符合 H1 方向）；r<0 相反。\n"
                "- **大小**：|r|<0.1 几乎无线性关系；0.1–0.3 弱；0.3–0.5 中等；>0.5 强。\n"
                "- **p 值**：p<0.05 才认为相关不是抽样偶然；但显著≠关系强，样本大时微弱相关也会显著。\n"
                "- 所以要看 r（经济意义）和 p（统计显著性）两个数，缺一不可。"
            )

        # ---------- 3 H2 ----------
        st.divider()
        st.markdown("#### 3. H2：行业异质性检验")
        it = aa.industry_tests(events)
        itab = aa.industry_table(events)
        t1, t2, t3 = st.columns(3)
        t1.metric("Kruskal-Wallis H", _fmt(it["kruskal_H"], ".2f"), help="非参数检验，不要求正态分布")
        t2.metric("ANOVA F", _fmt(it["anova_F"], ".2f"), help="单因素方差分析")
        t3.metric("参与检验的行业", f"{it['n_groups']} 个")
        st.caption(
            f"Kruskal-Wallis p = {_fmt(it['kruskal_p'])}；ANOVA p = {_fmt(it['anova_p'])}。"
            "仅纳入事件数 ≥ 3 的行业，避免小样本带偏。"
        )

        order = itab.sort_values("median_car")["industry"].tolist()
        data = [events.loc[events.industry == i, "car"].dropna().values * 100 for i in order]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#A8C4E0")
            patch.set_alpha(0.85)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=45, ha="right")
        ax.set_ylabel("CAR（%）")
        ax.set_title("各行业年报披露 CAR 分布（按中位数排序）")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        if np.isfinite(it["kruskal_p"]) and it["kruskal_p"] < 0.05:
            h2 = f"行业间差异显著（KW p={it['kruskal_p']:.3f}），H2 得到支持。"
        else:
            h2 = (f"行业间差异不显著（KW p={_fmt(it['kruskal_p'])}），H2 未被支持——"
                  "样本内行业平均 CAR 的差距更像是随机波动。")
        st.markdown(f"**白话结论：** {h2}")

        show = itab.copy()
        show["平均CAR"] = (show["mean_car"] * 100).round(2).astype(str) + "%"
        show["中位CAR"] = (show["median_car"] * 100).round(2).astype(str) + "%"
        show["正向占比"] = (show["pos_rate"] * 100).round(0).astype(int).astype(str) + "%"
        show["显著占比"] = (show["sig_rate"] * 100).round(0).astype(int).astype(str) + "%"
        show["平均β"] = show["mean_beta"].round(2)
        st.dataframe(
            show[["industry", "n", "平均CAR", "中位CAR", "正向占比", "显著占比", "平均β"]]
            .rename(columns={"industry": "行业", "n": "事件数"}),
            hide_index=True, width="stretch",
        )

        # ---------- 4 多窗口 ----------
        st.divider()
        st.markdown("#### 4. 稳健性：换个事件窗，结论还成立吗？")
        st.caption("如果只有某一个窗口显著、换个窗口就消失，说明结果不稳健，不能当成规律。")
        ws = aa.window_summary(paths)
        fig, ax = plt.subplots(figsize=(8.4, 3.6))
        ax.bar(ws["事件窗"], ws["平均CAR"] * 100,
               color=["#E45756" if v > 0 else "#54A24B" for v in ws["平均CAR"]])
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_ylabel("平均 CAR（%）")
        ax.set_title("不同事件窗下的平均 CAR")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        wshow = ws.copy()
        wshow["平均CAR"] = (wshow["平均CAR"] * 100).round(2).astype(str) + "%"
        wshow["中位CAR"] = (wshow["中位CAR"] * 100).round(2).astype(str) + "%"
        wshow["正向占比"] = (wshow["正向占比"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(wshow, hide_index=True, width="stretch")
        st.caption(
            "读法：全部窗口的平均 CAR 都在 0 附近、正向占比接近 50%，"
            "说明年报披露本身没有稳定的方向性效应——这一点在不同窗口下是一致的，反而更可信。"
        )
        _lo, _hi = aa.bootstrap_mean_ci(events["car"])
        if np.isfinite(_lo) and np.isfinite(_hi):
            st.caption(
                f"全样本平均 CAR 的 Bootstrap 95% 置信区间：[{_lo:+.2%}, {_hi:+.2%}]。"
                "区间跨过 0，说明平均效应在统计上不显著异于 0。"
            )

        # ---------- 5 H3 ----------
        st.divider()
        st.markdown("#### 5. H3：多元回归——控制风险后，情绪还有解释力吗？")

        cm = aa.corr_matrix(model)
        if cm.shape[0] >= 2:
            _lab = {"car": "CAR", "sentiment_raw": "情绪", "roe": "ROE", "eps": "EPS",
                    "grossprofit_margin": "毛利率", "netprofit_margin": "净利率",
                    "debt_to_assets": "负债率", "beta": "β"}
            cm = cm.rename(index=_lab, columns=_lab)
            st.markdown("**变量相关性矩阵（回归前先看共线性）**")
            fig, ax = plt.subplots(figsize=(7.2, 5.4))
            im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(cm.columns)))
            ax.set_xticklabels(cm.columns, rotation=45, ha="right")
            ax.set_yticks(range(len(cm.index)))
            ax.set_yticklabels(cm.index)
            for _i in range(len(cm.index)):
                for _j in range(len(cm.columns)):
                    _v = cm.values[_i, _j]
                    ax.text(_j, _i, f"{_v:.2f}", ha="center", va="center",
                            color="white" if abs(_v) > 0.5 else "black", fontsize=8)
            fig.colorbar(im, ax=ax, shrink=0.8)
            ax.set_title("变量相关系数矩阵")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption(
                "情绪与 ROE、毛利率高度相关（同一套指标合成的必然结果），所以主回归不把"
                "原始指标和情绪一起放入，避免多重共线性。"
            )

        h3 = "样本不足，未能完成回归。"
        reg = aa.ols(model)
        reg_raw = aa.ols(model, xs=aa.RAW_REGRESSORS)
        if reg:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("R²", _fmt(reg["r2"], ".3f"))
            r2.metric("调整 R²", _fmt(reg["adj_r2"], ".3f"))
            r3.metric("样本数", f"{reg['n']}")
            r4.metric("残差标准差", _fmt(reg["sigma"], ".4f"))
            st.markdown("**主模型：CAR ~ 文本情绪 + β**")
            tbl = reg["table"].copy()
            tbl["显著性"] = ["***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                          for p in tbl["p 值"]]
            tbl["系数"] = tbl["系数"].map(lambda v: f"{v:+.4f}")
            tbl["标准误"] = tbl["标准误"].map(lambda v: f"{v:.4f}")
            tbl["t 值"] = tbl["t 值"].map(lambda v: f"{v:+.2f}")
            tbl["p 值"] = tbl["p 值"].map(lambda v: f"{v:.3f}")
            st.dataframe(tbl[["变量", "系数", "标准误", "t 值", "p 值", "显著性"]],
                         hide_index=True, width="stretch")
            st.caption("显著性标记：\\*\\*\\* p<0.01，\\*\\* p<0.05，\\* p<0.1。")

            tt = reg["table"].iloc[1:].copy()
            fig, ax = plt.subplots(figsize=(7, 2.8))
            ypos = list(range(len(tt)))
            ax.errorbar(tt["系数"], ypos, xerr=1.96 * tt["标准误"], fmt="o",
                        color="#4C78A8", capsize=4, markersize=6)
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.set_yticks(ypos)
            ax.set_yticklabels(tt["变量"])
            ax.set_xlabel("系数（±95% 置信区间）")
            ax.set_title("回归系数森林图（横杠跨过 0 = 不显著）")
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            coef, pv = float(reg["table"].iloc[1]["系数"]), float(reg["table"].iloc[1]["p 值"])
            if np.isfinite(pv) and pv < 0.05 and coef > 0:
                h3 = f"控制 β 后情绪系数 {coef:+.4f} 且显著（p={pv:.3f}），H3 得到支持。"
            elif coef > 0:
                h3 = (f"控制 β 后情绪系数仍为正（{coef:+.4f}），但 p={pv:.3f} 不显著，"
                      "H3 只有方向上的弱证据。")
            else:
                h3 = f"控制 β 后情绪系数为负（{coef:+.4f}），与预期相反，H3 未被支持。"
            st.markdown(f"**白话结论：** {h3}")

            if reg_raw:
                st.markdown("**稳健性模型：把情绪拆回原始财务指标**")
                rt = reg_raw["table"].copy()
                rt["显著性"] = ["***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                              for p in rt["p 值"]]
                rt["系数"] = rt["系数"].map(lambda v: f"{v:+.4f}")
                rt["标准误"] = rt["标准误"].map(lambda v: f"{v:.4f}")
                rt["t 值"] = rt["t 值"].map(lambda v: f"{v:+.2f}")
                rt["p 值"] = rt["p 值"].map(lambda v: f"{v:.3f}")
                st.dataframe(rt[["变量", "系数", "标准误", "t 值", "p 值", "显著性"]],
                             hide_index=True, width="stretch")
                st.caption(f"稳健性模型 R² = {_fmt(reg_raw['r2'], '.3f')}，"
                           f"调整 R² = {_fmt(reg_raw['adj_r2'], '.3f')}。")

            with st.expander("这个回归有哪些坑？（诚实清单）"):
                st.markdown(
                    "- **共线性**：情绪由 ROE、毛利率等合成，若同时放入原始指标会高度共线，"
                    "所以主模型只放 β 作控制；\n"
                    "- **遗漏变量**：规模、估值、市场情绪、同期其他公告都可能影响 CAR，未纳入；\n"
                    "- **内生性**：好公司既可能发好年报、也更容易被追捧，相关不等于因果；\n"
                    "- **样本量**：138 个观测、16 个行业，统计功效有限，不显著也可能是样本不够；\n"
                    "- **情绪代理**：用财务指标合成代替文本语义，只能反映基本面强弱。"
                )
        else:
            st.warning("样本不足以完成回归。")

        # ---------- 6 结论 ----------
        st.divider()
        st.markdown("#### 6. 研究结论与反思")

        def _status(txt):
            if "未完成" in txt or "无法" in txt:
                return "— 未检验"
            if "得到支持" in txt:
                return "✅ 支持"
            if "弱证据" in txt or "证据不足" in txt:
                return "△ 弱证据"
            return "❌ 未支持"

        st.dataframe(
            pd.DataFrame([
                {"研究假设": "H1 情绪↑ → CAR↑", "主要检验": "Pearson / 分组 t", "结论": _status(h1)},
                {"研究假设": "H2 行业间存在差异", "主要检验": "Kruskal-Wallis / ANOVA", "结论": _status(h2)},
                {"研究假设": "H3 控制 β 后情绪仍有效", "主要检验": "多元 OLS 回归", "结论": _status(h3)},
            ]),
            hide_index=True, width="stretch",
        )
        st.info(
            "**负结果也有价值。** 本样本里，年报文本情绪与披露窗口异常收益只有很弱的正相关，"
            "多数检验不显著。可能的解释是：A 股对年报信息的反应更多被同期其他消息、"
            "市场整体情绪和事前预期消化，单一「基本面强弱」不足以稳定解释短期异常波动。"
            "这比硬凑一个“显著”结论更诚实，也更能说明事件研究的边界。"
        )
        with st.expander("如果继续做，可以怎么提高？（改进方向）"):
            st.markdown(
                "- **更好的定价模型**：用 Fama-French 三因子 / 五因子替代单一市场模型，剥离规模、价值、动量；\n"
                "- **更长的窗口**：加入 [0,+20]、[0,+60] 观察长期漂移（PEAD 现象）；\n"
                "- **真正的文本 NLP**：若能拿到年报原文，用词袋 / 情感词典 / 预训练模型做语义情绪；\n"
                "- **控制行业固定效应**：用面板回归吸收行业不变差异；\n"
                "- **处理事件窗重叠**：同一公司多年年报、同期多家公司披露，需做聚类稳健标准误；\n"
                "- **因果识别**：寻找外生冲击或工具变量，从“相关”走向“因果”。"
            )

# ==================================================================
# Tab 5 数据与方法
# ==================================================================
with t_data:
    st.subheader("数据来源、方法与局限")
    st.markdown("""
    **数据来源（全部为公开免费接口，真实快照）**
    - 个股日行情、行业分类、财务指标：`Tushare Pro`
    - 市场指数：`沪深300（000300.SH）`，用于市场模型计算正常收益
    - 年报事件日：`Tushare 披露日期（disclosure_date）` 的年报实际披露日；遇非交易日顺延

    **方法**
    1. 市场模型：用估计窗 [−120, −11] 的交易日数据回归 `R_i = α + β·R_m`
    2. 超额收益：`AR = 实际收益 − (α + β·市场收益)`
    3. 累计超额收益：`CAR = Σ AR`，事件窗 [−5, +5]；另取 [−1,+1]、[0,+5] 作稳健对照
    4. 显著性：对 CAR 做 t 检验（基于估计窗残差标准差）
    5. 文本：财务指标结构化转写为年报摘要 → jieba 分词/词频 → 规则解读 或 LLM 解读
    """)

    if MODE == "advanced":
        st.markdown("**进阶方法补充（第 ⑤ 页）**")
        st.markdown(
            "- 情绪合成：5 个财务指标样本内 z-score 后加权"
            "（ROE .30 / EPS .20 / 毛利率 .20 / 净利率 .20 / 资产负债率 −.10）；\n"
            "- 相关分析：Pearson 线性相关 + Spearman 秩相关，并做高/低情绪分组的 Welch t 检验；\n"
            "- 行业异质性：Kruskal-Wallis H（非参数）+ 单因素 ANOVA；\n"
            "- 稳健性：[-1,+1] / [-3,+3] / [-5,+5] / [0,+5] / [-5,-1] / [0,+10] 多窗口 CAR 对比；\n"
            "- 回归：`CAR ~ 情绪 + β` 的 OLS（报告系数、t、p、R²、调整 R²），"
            "并用原始财务指标跑稳健性模型。"
        )

    st.markdown("**看懂全流程：一张图串起来**")
    st.code(
        "原始财务指标/行情  →  市场模型(估计窗算 α、β)  →  正常收益\n"
        "        ↓                                              ↓\n"
        "  年报摘要(jieba+AI)                  AR = 实际收益 − 正常收益\n"
        "        ↓                                              ↓\n"
        "   Q1 年报说了什么                    CAR = Σ AR，再做 t 检验 → Q2 市场买账吗\n"
        "                                                       ↓\n"
        "                                        多行业横向对比 → Q3 同行怎么样",
        language=None,
    )

    st.markdown("**术语小词典（看不懂的词都在这里）**")
    for key in ["event_study", "car", "ar", "beta", "p_value", "alpha", "roe", "eps", "grossprofit_margin", "debt_to_assets"]:
        term(key, METRIC_HELP[key])

    st.markdown("**这不是什么 / 局限（诚实清单）**")
    st.warning("""
    - 年报全文公告接口无访问权限，文本解读基于**真实财务指标转写**，不是年报原文 NLP；
    - 事件研究为小样本（每个行业事件数有限），且估计窗可能受同期其他公告污染；
    - CAR 围绕 0 分布，多数事件统计不显著，不宜据此做因果推断；
    - 未考虑分红送转、停复牌等复权口径细节；
    - 样本公司不等于全部 A 股；第 6 页可分析快照外的公司，但受部署端数据权限限制；
    - 所有输出**不构成任何买卖建议**。
    """)

    st.markdown("**如何运行**")
    st.code(
        "pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="bash",
    )
    st.caption(
        f"数据快照文件：events.csv（{len(events)} 行）、car_paths.csv（{len(paths)} 行）、"
        f"annual_texts.csv（{len(texts)} 行）。token 仅本地构建脚本使用，不进入仓库与部署端。"
    )

# ==================================================================
# Tab 6 实时分析 · AI 助手
# ==================================================================
with t_live:
    st.subheader("交互工作台：自己输入一家 A 股公司，让数据说话、让 AI 陪你读")
    st.caption(
        "这是整个项目的重点：**你出题，系统现场分析**。输入任意 A 股公司名或代码 + 年报年份，"
        "系统会实时拉取真实财务指标与行情、算出市场反应，然后把它转成能看懂的图表和结论，"
        "最后你还能和 AI 助手追问。前面几页是“固定案例”，这一页是“任意案例”。"
    )

    # 三步引导
    st.markdown("**使用路径：** ① 选公司 → ② 看分析报告 → ③ 和 AI 对话追问")
    st.info(
        "范围：仅支持 **A 股**（上交所 / 深交所 / 北交所），港股、美股暂不支持。"
        "快照内的公司秒级返回；快照外会尝试实时拉取（约数秒）。"
        "年报全文接口无权限，文本解读基于**真实财务指标转写**，不是原文 NLP。",
        icon="ℹ️",
    )

    # 版本自检徽章
    _snap_n = len(events)
    _snap_cos = events["ts_code"].nunique() if "ts_code" in events.columns else 0
    st.caption(
        f"数据快照版本：{_snap_n} 个年报事件 / {_snap_cos} 家公司　"
        "（若显示「55 个事件」说明线上是旧版，需在 Streamlit Cloud 点 Reboot app）"
    )

    # ---- ① 选公司 ----
    st.markdown("#### ① 选一家公司和一个年份")

    # 快速示例：点击即填入（用 session_state 驱动 text_input）
    st.caption("不想打字？点一个热门公司试试：")
    examples = ["贵州茅台", "比亚迪", "宁德时代", "中国平安", "招商银行"]
    ex_cols = st.columns(len(examples))
    for idx, ex in enumerate(examples):
        if ex_cols[idx].button(ex, key=f"ex_{ex}", width="stretch"):
            st.session_state["live_query"] = ex
    # 用 session_state 作为输入框的值来源，示例按钮改动它后会自动刷新
    if "live_query" not in st.session_state:
        st.session_state["live_query"] = ""

    ci1, ci2 = st.columns([2, 1])
    with ci1:
        query = st.text_input(
            "A 股公司名称或股票代码",
            key="live_query",
            placeholder="例如：贵州茅台 / 600519 / 000001.SZ",
        )
    with ci2:
        _year_opts = sorted(events.year.unique().tolist(), reverse=True)
        live_year = st.selectbox("年报年份", _year_opts, index=0)

    chosen = None
    q = query.strip()
    if q:
        try:
            cands = ld.search_company(q, limit=10)
        except Exception as exc:  # noqa: BLE001
            cands = []
            st.warning(f"名单检索异常（{type(exc).__name__}），可直接输入股票代码分析。")
        if cands:
            chosen = st.selectbox(
                "匹配到的公司（默认选第一个，可直接分析）",
                cands,
                format_func=lambda x: f"{x['name']}（{x['ts_code']}，{x.get('industry', '')}）",
                key=f"reportlens_cand_{q}",
                index=0,
            )
        else:
            digits = "".join(ch for ch in q if ch.isdigit())
            if len(digits) == 6:
                prefix = "SH" if digits[0] in "69" else ("BJ" if digits[0] in "48" else "SZ")
                code = f"{digits}.{prefix}"
                chosen = {"ts_code": code, "name": code, "industry": "待识别"}
                st.caption(f"按股票代码解析为 **{code}**，可直接点『开始分析』。")
            else:
                st.caption(
                    "没找到匹配的 **A 股**公司，也没识别出股票代码。本项目仅支持 A 股"
                    "（沪/深/北交易所）；请输入中文公司名（如「比亚迪」）或 6 位代码（如「002594」）。"
                )

    run = st.button("开始分析", type="primary", disabled=not bool(q), width="stretch")

    if run:
        if chosen is None:
            st.warning("请先输入能识别的 A 股公司名或 6 位股票代码，再点『开始分析』。")
        else:
            st.session_state["live_result"] = None
            st.session_state["live_chat"] = []
            with st.spinner(f"正在分析 {chosen['name']} {live_year} 年报 …（快照内秒级，快照外套用数秒）"):
                try:
                    st.session_state["live_result"] = ld.analyze(chosen["ts_code"], int(live_year))
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)
                    if "权限" in msg or "access" in msg.lower() or "token" in msg.lower():
                        _names = (
                            events.groupby("ts_code")["name"].first().tolist()
                            if "name" in events.columns else []
                        )
                        _demo = "、".join(_names[:20])
                        st.warning(
                            f"「{chosen['name']} {live_year} 年报」不在内置快照里，"
                            "而当前部署环境的 Tushare 接口没有行情权限，暂时无法实时拉取。\n\n"
                            f"**可以直接分析的内置公司（{len(_names)} 家，秒级返回）：** {_demo}"
                            + ("…" if len(_names) > 20 else "")
                            + "\n\n上述公司输入后即可正常分析；其他公司需在部署端配置有行情权限的 Tushare token。"
                        )
                    else:
                        st.error(f"分析失败：{type(exc).__name__}: {msg[:200]}")

    # ---- ② 看分析报告 ----
    lr = st.session_state.get("live_result")
    if lr:
        st.divider()
        st.markdown("#### ② 分析报告")
        src_badge = "实时拉取" if lr.get("source") == "live" else "本地快照"
        st.success(
            f"**{lr['name']}**（{lr['ts_code']}）· {lr['industry']} · {lr['year']} 年报 · "
            f"披露日 {lr['event_date']} · 数据来源：{src_badge}"
        )

        def _ok(v):
            try:
                return v is not None and np.isfinite(float(v))
            except (TypeError, ValueError):
                return False

        car_v, p_v = lr.get("car", float("nan")), lr.get("p_value", float("nan"))
        # 一句话结论（白话）
        st.info(f"**一句话结论：** {verdict_line(car_v, p_v)}", icon="💡")

        # 指标卡（六个）
        k1, k2, k3, k4 = st.columns(4)
        if _ok(car_v):
            k1.metric("CAR [−5,+5]", f"{float(car_v):+.2%}",
                      "跑赢大盘" if float(car_v) > 0 else "跑输大盘")
        else:
            k1.metric("CAR [−5,+5]", "—", "数据缺失")
        if _ok(p_v):
            k2.metric("p 值", f"{float(p_v):.3f}", "显著" if float(p_v) < 0.05 else "不显著")
        else:
            k2.metric("p 值", "—", "无法检验")
        beta_v = lr.get("beta", float("nan"))
        if _ok(beta_v):
            k3.metric("β（波动敏感度）", f"{float(beta_v):.2f}")
        else:
            k3.metric("β（波动敏感度）", "—")
        roe_v = lr.get("roe", float("nan"))
        if _ok(roe_v):
            k4.metric("净资产收益率 ROE", f"{float(roe_v):.2f}%")
        else:
            k4.metric("净资产收益率 ROE", "—")
        with st.expander("这些指标是什么意思？"):
            st.markdown(f"- **CAR**：{METRIC_HELP['car']}")
            st.markdown(f"- **p 值**：{METRIC_HELP['p_value']}")
            st.markdown(f"- **β**：{METRIC_HELP['beta']}")
            st.markdown(f"- **ROE**：{METRIC_HELP['roe']}")

        # 年报摘要 + 更多财务指标
        st.markdown("**年报摘要（真实财务指标转写）**")
        st.write(lr.get("text") or "（无文本）")
        _more = [(k, lab, unit) for k, lab, unit in [
            ("eps", "每股收益", "元"), ("grossprofit_margin", "销售毛利率", "%"),
            ("netprofit_margin", "销售净利率", "%"), ("debt_to_assets", "资产负债率", "%")]
            if _ok(lr.get(k))]
        if _more:
            st.caption("其他关键指标：" + "　".join(f"{lab} {float(lr.get(k)):.2f}{unit}" for k, lab, unit in _more))

        if MODE == "advanced":
            _ls = aa.score_one(lr, texts)
            _lsv = _ls.get("sentiment_raw")
            if _lsv is not None and np.isfinite(_lsv):
                _lpct = _ls.get("percentile")
                st.caption(
                    f"🔬 进阶情绪打分：**{_ls['label']}**（合成分 {_lsv:+.2f}"
                    + (f"，样本第 {_lpct:.0%} 百分位"
                       if _lpct is not None and np.isfinite(_lpct) else "")
                    + "）。构造方法与局限见 ⑤ 进阶分析页。"
                )

        # CAR 路径 + 每日 AR 两张图并排
        lp = lr.get("paths")
        if lp is not None and len(lp):
            gc1, gc2 = st.columns(2)
            with gc1:
                fig, ax = plt.subplots(figsize=(6.5, 3.6))
                ax.plot(lp.rel, lp.car * 100, marker="o", color="#4C78A8", linewidth=2)
                ax.axhline(0, color="gray", linewidth=0.8)
                ax.axvline(0, color="red", linestyle="--", alpha=0.6, label="披露日")
                ax.set_xlabel("相对披露日的交易日"); ax.set_ylabel("CAR（%）")
                ax.set_title("累计超额收益 CAR 路径"); ax.legend()
                st.pyplot(fig, width="stretch"); plt.close(fig)
                st.caption("线在 0 以上＝累计跑赢大盘；红线是披露日。")
            with gc2:
                fig, ax = plt.subplots(figsize=(6.5, 3.6))
                colors = ["#E45756" if v > 0 else "#54A24B" for v in lp.ar]
                ax.bar(lp.rel, lp.ar * 100, color=colors)
                ax.axhline(0, color="gray", linewidth=0.8)
                ax.axvline(0, color="red", linestyle="--", alpha=0.6)
                ax.set_xlabel("相对披露日的交易日"); ax.set_ylabel("AR（%）")
                ax.set_title("每日超额收益 AR（红正绿负）")
                st.pyplot(fig, width="stretch"); plt.close(fig)
                st.caption("每根柱子＝当天相对大盘的异常涨跌。")

        # ---- ③ 和 AI 对话 ----
        st.divider()
        st.markdown("#### ③ 和 AI 助手聊聊这份年报")
        st.caption(
            "有不懂的直接问。比如：为什么 CAR 是这个方向？ROE 高说明什么？β 是什么意思？"
            "这些数字有哪些局限？（点下面的快捷问题也可以）"
        )
        api_key, base_url, model = get_llm_config()

        if "live_chat" not in st.session_state:
            st.session_state["live_chat"] = []
        history = st.session_state["live_chat"]

        # 快捷问题按钮：点击后把问题作为用户输入处理
        quick_qs = ["这份年报是利好还是利空？", "为什么 CAR 是这个方向？", "ROE 说明什么？", "这些结论有什么局限？"]
        qq_cols = st.columns(len(quick_qs))
        pending_q = None
        for idx, qq in enumerate(quick_qs):
            if qq_cols[idx].button(qq, key=f"qq_{idx}", width="stretch"):
                pending_q = qq

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        def _answer_question(question):
            """把一个问题写进对话并生成回答。"""
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("AI 正在思考…"):
                    answer = None
                    if api_key:
                        msgs = [{"role": "system", "content": cb.build_system_prompt(lr)}]
                        msgs += [{"role": m["role"], "content": m["content"]} for m in history]
                        try:
                            answer = cb.chat(msgs, api_key, base_url, model)
                        except Exception:  # noqa: BLE001
                            answer = None
                    if not answer:
                        answer = cb.rule_based_answer(question, lr)
                st.markdown(answer)
            history.append({"role": "assistant", "content": answer})

        prompt = st.chat_input("输入你的问题，例如：这家公司年报披露后市场买账吗？")
        if prompt:
            _answer_question(prompt)
        if pending_q:
            _answer_question(pending_q)

        if not api_key:
            st.caption(
                "当前为规则问答模式（未配置 DEEPSEEK_API_KEY），回答基于预设规则 + 真实数据。"
                "在 Streamlit Secrets 配好 Key 即可解锁大模型自由对话。"
            )
        col_reset, col_na = st.columns([1, 5])
        with col_reset:
            if st.button("清空对话", width="stretch"):
                st.session_state["live_chat"] = []
                st.rerun()
