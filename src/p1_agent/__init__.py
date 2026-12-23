# P1 收尾项目：模块化 CLI Agent
# 把 D1-D5 学到的能力组装成一个完整工程：
#   config  —— 配置与代码分离（D1）
#   tools   —— 工具实现 + ACI 说明书 + 分发 + 瞬时错误重试（D2/D3/D4）
#   context —— 按完整回合截断 + 摘要压缩（D5）
#   agent   —— ReAct 循环 + 步数上限 + 透明轨迹（D3）
#   main    —— 交互式 CLI 入口
# 运行：npm run p1

from .config import client, model
from .tools import TOOLS, call_tool
from .context import compact
from .agent import run_agent

__all__ = ["client", "model", "TOOLS", "call_tool", "compact", "run_agent"]