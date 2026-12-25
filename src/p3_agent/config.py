# P3 配置：异步客户端与模型（MCP client 是 async，全链路 async）

import os
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(".env")

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY")

client = AsyncOpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
MODEL = os.environ.get("MODEL", "qwen4-max")

# 危险工具名单：命中即走人工审批，其余直接执行
DANGEROUS_TOOLS = {"issue_refund"}