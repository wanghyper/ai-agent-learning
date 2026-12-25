# P2 配置：客户端、模型、检索参数。环境变量优先，代码兜底（同 P1）。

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
CHAT_MODEL = os.environ.get("MODEL", "qwen4-max")

STORE_PATH = ".cache/p2_store.json"  # 向量库持久化位置
DEFAULT_DOCS_DIR = "docs"            # 默认文档目录，可传参换成自己的
TOP_K = 3        # 最终进 prompt 的 chunk 数
CANDIDATES = 5   # 混合检索每路召回数（rerank 开启时从这里精排）