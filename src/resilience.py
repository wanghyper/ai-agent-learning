# D27：健壮性工具 —— 重试 / 超时 / 校验
#
# Agent 调外部世界（模型 API、工具、数据库）必然遇到抖动。三件套：
#   1. 重试：指数退避 + 抖动（jitter），避免雪崩式同时重击
#   2. 超时：给每次外部调用设上限，宁可失败也不挂死
#   3. 校验：模型输出是"不可信输入"，进业务逻辑前必须过 schema
#
# 两条铁律（注释里反复强调）：
#   - 只重试幂等操作。退款这种危险操作绝不能盲目重试（可能重复退钱），
#     要先查状态或走人工——P3 的审批流就是这个思路。
#   - 重试次数要有上限，退避要有抖动，否则故障时全员重试=自我 DDoS。

import random
import time


def with_retry(fn, *, attempts: int = 3, base_delay: float = 0.5,
               retry_on: tuple = (Exception,), on_retry=None):
    """执行 fn()，失败按指数退避重试。
    delay = base_delay * 2^i + 随机抖动：第 1 次 ~0.5s，第 2 次 ~1s……
    on_retry(第几次, 异常, 等待秒数) 用于打日志/埋点。
    最后一次仍失败则原样抛出——重试不是吞错。"""
    for i in range(attempts):
        try:
            return fn()
        except retry_on as e:
            if i == attempts - 1:
                raise
            delay = base_delay * (2 ** i) + random.uniform(0, 0.1)
            if on_retry:
                on_retry(i + 1, e, delay)
            time.sleep(delay)