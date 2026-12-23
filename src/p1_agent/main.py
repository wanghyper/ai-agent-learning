# CLI 入口：交互循环 + 回合结束后的上下文压缩。

import sys

from .agent import run_agent
from .config import KEEP_TURNS, model
from .context import compact


def main() -> None:
    history, summary = [], ""
    print(f"模型: {model}（输入 exit 退出）")
    print("试试：北京人口是杭州的几倍？ / 记住我叫张敏，之后多聊几轮再问我是谁")
    while True:
        print("\n你> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        user_input = line.strip()
        if user_input == "exit":
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        answer = run_agent(history, summary)
        print(f"AI> {answer}")

        # 压缩只在回合边界做：工具链配对不会被拆散
        history, summary, compressed = compact(history, summary, KEEP_TURNS)
        if compressed:
            print(f"  [上下文] 旧回合已压入摘要（{len(summary)} 字），当前历史 {len(history)} 条消息")


if __name__ == "__main__":
    main()