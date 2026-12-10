"""
年报棱镜 ReportLens — AI 智能体对话模块

能力：
- 基于当前分析结果（公司/年份/财务指标/CAR/β/p 值）做多轮上下文问答；
- 有 API Key 走 OpenAI 兼容接口（DeepSeek）；无 Key 自动降级为规则问答，功能不中断；
- 严格约束：只用给定数字事实、不编造、不给买卖建议、明确数据局限。
"""
import json
import urllib.request


def _facts(result):
    """把分析结果整理成事实清单（供系统提示词与规则问答共用）。"""
    car = result.get("car", float("nan"))
    p = result.get("p_value", float("nan"))
    beta = result.get("beta", float("nan"))
    facts = [
        f"公司：{result.get('name')}（{result.get('ts_code')}），行业：{result.get('industry')}",
        f"年报年份：{result.get('year')}，年报披露日：{result.get('event_date')}",
    ]
    for k, label, unit in [("roe", "净资产收益率", "%"), ("eps", "每股收益", "元"),
                           ("grossprofit_margin", "销售毛利率", "%"),
                           ("netprofit_margin", "销售净利率", "%"),
                           ("debt_to_assets", "资产负债率", "%")]:
        v = result.get(k)
        try:
            if v is not None and str(v) != "nan":
                facts.append(f"{label}：{float(v):.2f}{unit}")
        except (TypeError, ValueError):
            pass
    try:
        if str(car) != "nan":
            facts.append(f"事件窗[-5,+5]累计超额收益 CAR：{float(car):+.2%}")
        if str(p) != "nan":
            sig = "显著" if float(p) < 0.05 else "不显著"
            facts.append(f"CAR 的 t 检验 p 值：{float(p):.3f}（{sig}）")
        if str(beta) != "nan":
            facts.append(f"市场模型 β：{float(beta):.3f}（相对沪深300 的系统性风险）")
    except (TypeError, ValueError):
        pass
    if result.get("text"):
        facts.append(f"年报摘要（财务指标转写）：{result.get('text')}")
    return facts


def build_system_prompt(result):
    """构造系统提示词：注入事实 + 行为约束。"""
    facts = "\n".join("- " + f for f in _facts(result))
    return (
        "你是「年报棱镜」的 AI 解读助手，帮助会计/金融初学者看懂一家上市公司的年报与市场反应。\n"
        "以下是当前分析对象的真实数据事实（唯一可信来源，不得编造或引入外部数字）：\n"
        f"{facts}\n\n"
        "回答要求：\n"
        "1. 只用上面的事实回答；事实里没有的信息，明确说\"当前数据未覆盖\"，不要编造；\n"
        "2. 用普通学生能懂的中文，少用术语，必要时一句话解释术语；\n"
        "3. CAR 为个股实际收益扣除沪深300市场模型预期收益后的累加，衡量披露窗口异常波动；\n"
        "4. 提醒：p<0.05 才算统计显著，小样本不宜作因果推断；\n"
        "5. 绝对不要给\"买入/卖出/持有\"等投资建议，只做理解性解读；\n"
        "6. 回答简洁，分点或短段落，控制在 200 字左右。"
    )


def chat(messages, api_key, base_url, model):
    """多轮对话：messages 为 [{role, content}, ...]（含 system）。失败抛异常由上层降级。"""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.3,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


def rule_based_answer(question, result):
    """无 Key 降级：基于关键词的规则问答，全部取自真实事实。"""
    q = (question or "").strip()
    car = result.get("car", float("nan"))
    p = result.get("p_value", float("nan"))
    roe = result.get("roe", float("nan"))
    name = result.get("name", "该公司")
    year = result.get("year", "")
    try:
        car_s = f"{float(car):+.2%}"
        p_s = f"{float(p):.3f}"
    except (TypeError, ValueError):
        car_s, p_s = "无数据", "无数据"

    kw_map = {
        "涨跌": f"{name} {year} 年报披露窗口的累计超额收益 CAR 为 {car_s}（已扣除大盘影响），反映披露前后股价相对沪深300 的异常波动。",
        "表现": f"{name} {year} 年报披露窗口 CAR 为 {car_s}；t 检验 p 值为 {p_s}，{'达到' if str(p) != 'nan' and float(p) < 0.05 else '未达到'} 5% 显著性水平，请谨慎解读。",
        "roe": f"{name} {year} 年净资产收益率（ROE）为 {float(roe):.2f}%（数据来自真实财务指标）。" if str(roe) != "nan" else "当前数据未覆盖 ROE。",
        "盈利": f"年报摘要显示：{result.get('text', '当前数据未覆盖关键盈利指标。')}",
        "行业": f"{name} 属于「{result.get('industry', '未知')}」行业。行业间的年报披露效应存在差异，可在\"多行业对比\"页查看。",
        "为什么": f"CAR 是把个股实际收益减去用沪深300市场模型算出的\"正常收益\"后、在披露窗口累加得到的超额收益；{name} 本期为 {car_s}，说明披露前后股价{'跑赢' if str(car) != 'nan' and float(car) > 0 else '跑输'}大盘。",
        "局限": "本分析为课程演示：年报全文接口无权限，文本基于真实财务指标转写；小样本、估计窗可能受同期消息污染；CAR 多数不显著，不宜作因果推断，也不构成投资建议。",
    }
    for key, ans in kw_map.items():
        if key in q:
            return ans
    return (
        f"（当前未配置 DeepSeek Key，为规则解读模式）关于 {name} {year} 年报："
        f"披露窗口 CAR 为 {car_s}，p 值 {p_s}；"
        f"年报摘要：{result.get('text', '—')}。"
        "如需更深入的自由问答，请在 Streamlit Secrets 配置 DEEPSEEK_API_KEY 解锁大模型对话。"
    )
