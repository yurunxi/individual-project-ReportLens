"""
年报棱镜 ReportLens — AI 解读模块
双模式：有 API Key 走 LLM（DeepSeek / OpenAI 兼容接口），无 Key 自动降级为规则解读。
设计原则：不编造数据、不给买卖建议、保留数字与局限。
"""
import json
import urllib.request


def rule_based_summary(row, event_row=None):
    """规则解读：完全基于真实计算出的数字，不调用任何外部服务。"""
    parts = []
    if event_row is not None:
        car = event_row.get("car", float("nan"))
        p = event_row.get("p_value", float("nan"))
        sig = "在 5% 水平显著异于 0" if p < 0.05 else "未达到 5% 显著性水平"
        direction = "正向" if car > 0 else "负向"
        parts.append(
            f"该年报披露窗口的累计超额收益（CAR）为 {car:+.2%}，呈{direction}市场反应；"
            f"t 检验{p}。样本估计窗 {int(event_row.get('n_est', 0))} 个交易日，"
            f"市场模型 β = {event_row.get('beta', float('nan')):.2f}。"
        )
    roe = row.get("roe")
    eps = row.get("eps")
    gpm = row.get("grossprofit_margin")
    if roe is not None and str(roe) != "nan":
        tone = "盈利" if float(roe) > 0 else "亏损"
        parts.append(
            f"年报财务面：净资产收益率 {float(roe):.2f}%（{tone}表现），"
            + (f"每股收益 {float(eps):.2f} 元；" if eps is not None and str(eps) != "nan" else "")
            + (f"销售毛利率 {float(gpm):.2f}%。" if gpm is not None and str(gpm) != "nan" else "")
        )
    parts.append(
        "说明：CAR 为个股实际收益扣除沪深300市场模型预期收益后的累加，衡量披露窗口的异常波动；"
        "结果受同期消息、估计窗口选择影响，小样本下不宜作因果推断，本应用不构成任何买卖建议。"
    )
    return " ".join(parts)


def build_prompt(name, industry, year, row, event_row=None):
    facts = [f"公司 {name}（{industry}），{year} 年年报。"]
    for k, label, unit in [("roe", "净资产收益率", "%"), ("eps", "每股收益", "元"),
                           ("grossprofit_margin", "销售毛利率", "%"),
                           ("netprofit_margin", "销售净利率", "%"),
                           ("debt_to_assets", "资产负债率", "%")]:
        v = row.get(k)
        if v is not None and str(v) != "nan":
            facts.append(f"{label}{float(v):.2f}{unit}；")
    if event_row is not None:
        facts.append(
            f"年报披露事件窗 [-5,+5] 累计超额收益 CAR={event_row.get('car', 0):+.2%}，"
            f"p 值={event_row.get('p_value', float('nan')):.3f}。"
        )
    facts.append(
        "请用普通学生能理解的中文，从「这份年报传达了怎样的经营状况」和「披露前后市场反应说明了什么」"
        "两方面各写一小段。保留上面的真实数字，指出数据局限，不要编造事实，不要给买卖建议。"
    )
    return "".join(facts)


def llm_summary(prompt, api_key, base_url, model):
    """调用 OpenAI 兼容接口（DeepSeek / 其他）。失败时抛异常，由上层降级。"""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]
