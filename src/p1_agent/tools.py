# 工具层：实现 + 说明书（ACI）+ 分发表 + 瞬时错误重试。
# 生产项目里每个工具会拆成独立文件，这里体量小先聚合。

import ast
import json
import operator
import time

# --- 实现 -------------------------------------------------------------------

def get_weather(city: str) -> dict:
    fake_db = {
        "北京": {"weather": "晴", "temp_c": 3},
        "杭州": {"weather": "小雨", "temp_c": 9},
        "广州": {"weather": "多云", "temp_c": 18},
    }
    return {"city": city, **fake_db[city]} if city in fake_db else {
        "error": f"不支持的城市: {city}，支持: {list(fake_db)}"
    }


def get_population(city: str) -> dict:
    fake_db = {"北京": 2185.8, "杭州": 1252.2, "广州": 1882.7}  # 万人
    return {"city": city, "population_wan": fake_db[city]} if city in fake_db else {
        "error": f"不支持的城市: {city}，支持: {list(fake_db)}"
    }


# 安全计算器：模型输出是不可信输入，绝不用 eval()，AST 白名单只放行四则运算。
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval(node.operand)
    raise ValueError(f"不允许的表达式节点: {type(node).__name__}")


def calculate(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
        return {"expression": expression, "result": _safe_eval(tree)}
    except (ValueError, SyntaxError, ZeroDivisionError) as e:
        return {"error": f"计算失败: {e}"}


# --- 说明书（写给模型看的文档，投入不亚于写 prompt）---------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询城市当前天气（天气现象和摄氏温度）。支持：北京、杭州、广州。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，如：北京"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_population",
            "description": "查询城市常住人口，单位：万人。支持：北京、杭州、广州。需要比较或计算人口时先用本工具取数。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算四则运算表达式，支持 + - * / 和括号。做数值比较、求倍数、求差值时必须用本工具，不要心算。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "表达式字符串，如：2185.8 / 1252.2"}},
                "required": ["expression"],
            },
        },
    },
]

TOOL_IMPLS = {"get_weather": get_weather, "get_population": get_population, "calculate": calculate}

# --- 执行入口：参数解析容错 + 瞬时错误重试 ------------------------------------

RETRYABLE = (TimeoutError, ConnectionError)
MAX_RETRIES = 3


def call_tool(name: str, arguments_json: str) -> dict:
    """模型只认识名字字符串，映射到代码靠 TOOL_IMPLS。
    语义错误（未知工具/参数错/城市不支持）作为 error dict 回给模型自纠；
    瞬时错误（超时/网络）代码级指数退避重试。前提：工具幂等。"""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"error": f"未知工具: {name}"}
    try:
        args = json.loads(arguments_json)
    except json.JSONDecodeError as e:
        return {"error": f"参数不是合法 JSON: {e}"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return impl(**args)
        except TypeError as e:
            return {"error": f"参数错误: {e}"}
        except RETRYABLE as e:
            if attempt == MAX_RETRIES:
                return {"error": f"工具暂时不可用（已重试{attempt}次）: {e}"}
            time.sleep(0.5 * (2 ** (attempt - 1)))
    return {"error": "unreachable"}