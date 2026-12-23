# D4 Structured Output + 工具报错重试（Python 版）
# 运行：.venv/bin/python src/d04_structured_output.py
#
# 两个独立主题，对应生产 Agent 的两类"不可靠"：
#
# 主题一：模型输出的内容不可靠 —— Structured Output
#   JSON mode 只保证"语法合法的 JSON"，不保证"符合你的业务 schema"。
#   完整防线是三层：
#     1. response_format={"type": "json_object"}  服务端约束解码，杜绝废话/截断
#     2. Pydantic 校验                            类型/范围/格式的业务级检查
#     3. 校验失败把错误回喂模型重试                 和 D2 工具报错自纠同一思想
#
# 主题二：工具执行不可靠 —— 错误分类重试
#   瞬时错误（超时/网络抖动）：代码级重试 + 指数退避，模型无感知
#   语义错误（城市不支持/参数错）：重试一万次也没用，作为 Observation
#   回给模型，让它换参数或向用户解释（D3 已见过）
#   关键工程约束：只重试幂等操作！查询可以重试，下单/扣款盲目重试会重复扣钱。
#
# 本文件是非交互 demo，直接跑完四个场景观察日志。

import json
import os
import sys
import time
from datetime import date
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv(".env")

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY：请 cp .env.example .env 并填入 Key")

client = OpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
model = os.environ.get("MODEL", "qwen4-max")


# ---------------------------------------------------------------------------
# 主题一：Structured Output —— 从自然语言抽取结构化订单
# ---------------------------------------------------------------------------
# Pydantic 模型是"单一事实源"：
#   - model_json_schema() 生成 JSON Schema，放进 prompt 告诉模型输出格式
#   - model_validate_json() 在代码侧校验模型输出
# 写一份模型定义，说明书和校验器都有了，不用手写两份还担心不同步。
# Field 的 description 会进入 schema——又是 ACI：写给模型看的文档。

class TicketOrder(BaseModel):
    product_name: str = Field(description="商品/门票名称")
    city: str = Field(description="城市名")
    quantity: int = Field(ge=1, le=99, description="购买数量，1-99")
    visit_date: Optional[str] = Field(default=None, description="游玩日期 YYYY-MM-DD，未提及则为 null")
    contact_name: Optional[str] = Field(default=None, description="联系人姓名，未提及则为 null")
    contact_phone: Optional[str] = Field(
        default=None, pattern=r"^1\d{10}$", description="联系人手机号，11位数字，未提及则为 null"
    )


MAX_VALIDATION_RETRIES = 3


def extract_order(text: str) -> TicketOrder:
    schema = json.dumps(TicketOrder.model_json_schema(), ensure_ascii=False)
    messages = [
        {
            "role": "system",
            "content": (
                "你是订单信息抽取器。从用户文本中抽取字段，只输出一个 JSON 对象，"
                f"必须符合此 JSON Schema：{schema}\n"
                # 模型不知道"今天"是哪天！不给锚点，"明天"就会被瞎编成
                # 训练语料里的某个日期。相对时间必须由代码注入基准。
                f"今天是 {date.today().isoformat()}，据此解析“明天/下周”等相对日期。\n"
                "文本中没有提到的字段填 null，绝对不要编造。"
            ),
        },
        {"role": "user", "content": text},
    ]

    for attempt in range(1, MAX_VALIDATION_RETRIES + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            # JSON mode：服务端保证输出是语法合法的 JSON。
            # 注意它不认识你的 schema——数量写成 0、手机号少一位，它管不了，
            # 所以下面的 Pydantic 校验不可省略。
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        print(f"  [抽取 attempt {attempt}] 模型输出: {raw}")
        try:
            return TicketOrder.model_validate_json(raw)
        except ValidationError as e:
            # 校验失败不是崩溃，是新一轮对话的素材：
            # 把模型自己的输出和具体错误都回填，让它对着错误修。
            print(f"  [校验失败] {e.error_count()} 个错误，回喂模型重试")
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"输出未通过 schema 校验，错误如下：\n{e}\n请修正后重新输出完整 JSON。",
            })

    raise RuntimeError(f"连续 {MAX_VALIDATION_RETRIES} 次校验失败，放弃")


# ---------------------------------------------------------------------------
# 主题二：工具报错重试 —— 瞬时错误 vs 语义错误
# ---------------------------------------------------------------------------

_weather_fail_counter = {"n": 0}


def flaky_get_weather(city: str) -> dict:
    """模拟一个不稳定的下游：前两次调用抛超时，第三次才成功。
    真实项目里这就是偶发的 HTTP timeout / 连接重置。"""
    fake_db = {"北京": {"weather": "晴", "temp_c": 3}, "杭州": {"weather": "小雨", "temp_c": 9}}
    if city not in fake_db:
        # 语义错误：返回错误 dict（而不是抛异常），走 Observation 回给模型
        return {"error": f"不支持的城市: {city}，支持: {list(fake_db)}"}
    _weather_fail_counter["n"] += 1
    if _weather_fail_counter["n"] <= 2:
        raise TimeoutError("上游天气服务超时")
    return {"city": city, **fake_db[city]}


RETRYABLE_EXCEPTIONS = (TimeoutError, ConnectionError)
MAX_TOOL_RETRIES = 4


def call_tool_with_retry(name: str, args: dict) -> dict:
    """代码级重试：只包瞬时异常，指数退避。
    模型完全无感知——它看到的 Observation 只有最终结果。
    前提：工具必须是幂等的（查询类）。写操作重试需要幂等键，另说。"""
    impl = {"get_weather": flaky_get_weather}[name]
    for attempt in range(1, MAX_TOOL_RETRIES + 1):
        try:
            return impl(**args)
        except RETRYABLE_EXCEPTIONS as e:
            if attempt == MAX_TOOL_RETRIES:
                # 重试耗尽：降级为错误 dict 回给模型，让它向用户解释，别崩溃
                return {"error": f"工具暂时不可用（已重试{attempt}次）: {e}"}
            delay = 0.5 * (2 ** (attempt - 1))  # 0.5s -> 1s -> 2s
            print(f"  [代码重试 {attempt}/{MAX_TOOL_RETRIES - 1}] {e}，{delay}s 后重试")
            time.sleep(delay)
    return {"error": "unreachable"}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            # 故意不写支持城市列表：写了模型会直接跳过调用（ACI 生效），
            # 这里要演示的是"调用后报错 -> Observation 回喂"这条路。
            "description": "查询城市当前天气。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名"}},
                "required": ["city"],
            },
        },
    },
]


def run_agent(messages: list) -> str:
    """D3 的循环精简版，唯一区别：工具执行套上了 call_tool_with_retry。"""
    for step in range(1, 6):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, temperature=0,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content})
            return msg.content or ""
        messages.append(msg)
        for tc in msg.tool_calls:
            print(f"  [Step {step}] Action: {tc.function.name}({tc.function.arguments})")
            try:
                args = json.loads(tc.function.arguments)
                result = call_tool_with_retry(tc.function.name, args)
            except (json.JSONDecodeError, TypeError) as e:
                result = {"error": f"参数错误: {e}"}
            result_str = json.dumps(result, ensure_ascii=False)
            print(f"  [Step {step}] Observation: {result_str}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
    return "[达到最大步数，终止]"


# ---------------------------------------------------------------------------
# 四个场景
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"模型: {model}\n")

    print("=" * 60)
    print("场景1：完整信息抽取（一次通过）")
    order = extract_order("买2张杭州西湖的门票，明天去，联系人张三，手机13800001111")
    print(f"  [结果] {order.model_dump()}\n")

    print("=" * 60)
    print("场景2：信息缺失（可选字段应为 null，不许编造）")
    order = extract_order("来一张北京的故宫门票")
    print(f"  [结果] {order.model_dump()}\n")

    print("=" * 60)
    print("场景3：瞬时错误 -> 代码级重试（模型无感知，只看到成功结果）")
    messages = [
        {"role": "system", "content": "你是简洁的中文助手，用工具查天气后回答。"},
        {"role": "user", "content": "北京天气怎么样？"},
    ]
    print(f"  [回答] {run_agent(messages)}\n")

    print("=" * 60)
    print("场景4：语义错误 -> 回给模型自纠/解释（重试无用）")
    messages = [
        {"role": "system", "content": "你是简洁的中文助手，用工具查天气。工具报错时如实向用户说明。"},
        {"role": "user", "content": "上海天气怎么样？"},
    ]
    print(f"  [回答] {run_agent(messages)}")


if __name__ == "__main__":
    main()