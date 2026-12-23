# 配置层：会因环境/账号变化的值全部来自环境变量，代码只留兜底。

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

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

MAX_STEPS = 8      # Agent 单轮最大工具步数（stopping condition）
KEEP_TURNS = 3     # 上下文保留的最近完整回合数，超出部分压进摘要