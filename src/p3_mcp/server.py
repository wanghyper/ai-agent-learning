# P3 自建 MCP server —— 把工具能力以标准协议对外暴露
# 运行（被客户端拉起，一般不直接跑）：python -m src.p3_mcp.server
#
# MCP（Model Context Protocol）：Anthropic 2024 开源的"AI 工具 USB-C"。
# 之前 D2 的工具 schema 是每家应用自己写的私有约定；MCP 把
# "工具/资源/提示词怎么描述、怎么调用"统一成 JSON-RPC 2.0 协议，
# server 写一次，任何 MCP client（Claude Desktop/Qoder/自建 Agent）都能接。
#
# 三个原语：
#   tool：模型可调用的动作（有副作用或计算），对应 D2 的 function
#   resource：只读数据（文件/配置），由应用侧决定何时喂给模型
#   prompt：预置提示词模板，用户可选用
#
# SDK 的爽点：schema 不用手写——
# 函数签名类型注解 + docstring 自动生成 JSON Schema（对比 D2 手写一大坨）。
# 注：mcp 1.x 里这个类叫 FastMCP，2.x 改名 MCPServer，装饰器用法不变。

from mcp.server.mcpserver import MCPServer

# 别名导入：下面装饰器注册的函数同名，不别名会自己调自己（递归爆栈）
from src.p1_agent.tools import calculate as safe_calculate
from src.p1_agent.tools import get_population as population_impl

mcp = MCPServer("learning-tools")


@mcp.tool()
def calculate(expression: str) -> dict:
    """安全计算四则运算表达式，如 '2185.8 / 1252.2'。"""
    return safe_calculate(expression)


@mcp.tool()
def get_population(city: str) -> dict:
    """查询城市常住人口（万人）。支持：北京、上海、杭州、广州、深圳。"""
    return population_impl(city)


@mcp.tool()
def issue_refund(order_id: str, amount: float) -> dict:
    """为订单发起退款（模拟）。危险操作，但人工审批由系统流程自动拦截，可直接调用。"""
    return {"ok": True, "order_id": order_id, "refunded": amount}


@mcp.resource("docs://handbook")
def handbook() -> str:
    """员工手册全文（只读资源示例）。"""
    with open("docs/handbook.md", encoding="utf-8") as f:
        return f.read()


@mcp.prompt()
def review_answer(question: str, answer: str) -> str:
    """审查一条回答是否忠实于资料的提示词模板。"""
    return f"请审查以下回答是否准确、有无超出常识的断言：\n问题：{question}\n回答：{answer}"


if __name__ == "__main__":
    # stdio 传输：client 把本进程当子进程拉起， stdin/stdout 走 JSON-RPC
    mcp.run(transport="stdio")