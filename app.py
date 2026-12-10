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

# ---------- 侧边栏：全局筛选 ----------
st.sidebar.title("📊 年报棱镜")
st.sidebar.caption("ReportLens · 年报文本解读与市场反应")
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
st.caption(
    "选一家公司和一个年报年份，看三件事：这份年报说了什么、披露前后股价相对大盘有没有异常波动、"
    "同类行业又是什么表现。所有数字来自真实公开数据。"
)
st.success(
    "第一次使用？建议从上到下按顺序浏览 ① → ⑥。遇到看不懂的词（CAR、β、p 值…），"
    "点页面里的「名词解释」折叠框即可，或直接去 ⑥ 页让 AI 用大白话讲给你听。",
    icon="👋",
)

tabs = st.tabs([
    "① 项目介绍",
    "② 年报文本解读",
    "③ 事件研究 AR/CAR",
    "④ 多行业对比",
    "⑤ 数据与方法",
    "⑥ 实时分析 · AI 助手",
])

# ==================================================================
# Tab 1 项目介绍
# ==================================================================
with tabs[0]:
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
        "| ① 取数 | 从 Tushare 拉真实财务指标、行情、披露日期 | W4/W5 pandas、tushare |\n"
        "| ② 读文本 | 把指标转成摘要，jieba 分词找高频词，AI 解读 | W9 NLP、LLM |\n"
        "| ③ 算反应 | 用市场模型算超额收益 AR/CAR，做 t 检验 | W6 统计、numpy |\n"
        "| ④ 做对比 | 多行业横向比较，看披露效应差异 | pandas、可视化 |\n"
        "| ⑤ 做交互 | 输入任意公司实时分析 + AI 多轮对话 | W7 Streamlit、LLM |"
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
with tabs[1]:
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
with tabs[2]:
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
with tabs[3]:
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
        "这只是描述性对比，行业间差异是否显著还需更严格的统计检验（见 ⑤ 页局限）。"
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
# Tab 5 数据与方法
# ==================================================================
with tabs[4]:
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
with tabs[5]:
    st.subheader("交互工作台：自己输入一家 A 股公司，让数据说话、让 AI 陪你读")
    st.caption(
        "这是整个项目的重点：**你出题，系统现场分析**。输入任意 A 股公司名或代码 + 年报年份，"
        "系统会实时拉取真实财务指标与行情、算出市场反应，然后把它转成能看懂的图表和结论，"
        "最后你还能和 AI 助手追问。前 5 页是“固定案例”，这一页是“任意案例”。"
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
