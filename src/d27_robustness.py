# D27 demo：健壮性三件套实战
# 运行：.venv/bin/python -m src.d27_robustness
#
# 场景 1 重试：模拟"前两次抖动、第三次成功"的接口，看指数退避
# 场景 2 超时：故意给 embedding 设 1ms 超时逼出 APITimeoutError，再放宽重试
# 场景 3 校验：模型输出当不可信输入，pydantic 挡住非法退款意图
#
# 场景 1/3 的坏数据是本地模拟（不花钱不靠天吃饭），场景 2 真调 API。

import json

from openai import APITimeoutError
from pydantic import BaseModel, Field, ValidationError

from src.p2_rag.config import client
from src.resilience import with_retry

# ---- 场景 1：重试 + 指数退避 ----
calls = {"n": 0}


def flaky_api():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError(f"模拟网络抖动（第 {calls['n']} 次）")
    return "ok"


def demo_retry():
    print("== 场景 1：重试（前两次失败，第三次成功）==")
    result = with_retry(
        flaky_api, attempts=3, base_delay=0.2,
        retry_on=(ConnectionError,),  # 只重试网络类错误，业务错误不重试
        on_retry=lambda n, e, d: print(f"  第 {n} 次失败：{e} → 等 {d:.2f}s 重试"),
    )
    print(f"  结果：{result}（共调用 {calls['n']} 次）\n")


# ---- 场景 2：超时 ----
def demo_timeout():
    print("== 场景 2：超时（1ms 必超时 → 放宽到 10s 重试）==")
    try:
        client.with_options(timeout=0.001, max_retries=0).embeddings.create(
            model="text-embedding-v4", input="超时演示", dimensions=512
        )
        print("  居然没超时（网络极快），跳过")
    except APITimeoutError:
        print("  1ms 超时触发 APITimeoutError，符合预期")
        resp = with_retry(
            lambda: client.with_options(timeout=10, max_retries=0).embeddings.create(
                model="text-embedding-v4", input="超时演示", dimensions=512
            ),
            attempts=2, base_delay=0.5, retry_on=(APITimeoutError,),
            on_retry=lambda n, e, d: print(f"  超时重试 {n}，等 {d:.2f}s"),
        )
        print(f"  放宽超时后成功：向量维度 {len(resp.data[0].embedding)}\n")


# ---- 场景 3：输出校验 ----
class RefundIntent(BaseModel):
    """退款意图 schema：order_id 形如 A1024，金额必须为正且有上限。
    模型说什么都要先过这道闸——这就是"模型输出是不可信输入"。"""
    order_id: str = Field(pattern=r"^[A-Z]\d{4}$")
    amount: float = Field(gt=0, le=10000)


def demo_validation():
    print("== 场景 3：校验（非法模型输出被 pydantic 拦截）==")
    bad_outputs = [
        '{"order_id": "A1024", "amount": -5}',      # 负金额
        '{"order_id": "不存在的订单", "amount": 50}',  # 格式非法
        '{"order_id": "A1024"}',                    # 缺字段
    ]
    for raw in bad_outputs:
        try:
            RefundIntent.model_validate_json(raw)
            print(f"  {raw} → 竟然通过了？！")
        except ValidationError as e:
            first = e.errors()[0]
            print(f"  {raw} → 拦截：{first['loc'][0]} {first['msg']}")

    # 真模型调用：自然语言 → JSON 意图 → 校验
    resp = client.chat.completions.create(
        model="qwen4-max", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system",
             "content": '从用户话里提取退款意图，输出 JSON：{"order_id": "...", "amount": 数字}'},
            {"role": "user", "content": "订单 B2048 没收到货，给我退 50 元"},
        ],
    )
    intent = RefundIntent.model_validate_json(resp.choices[0].message.content)
    print(f"  真实提取：{intent.model_dump()} → 校验通过，可进入审批流")


if __name__ == "__main__":
    demo_retry()
    demo_timeout()
    demo_validation()
    print("\n铁律：只重试幂等操作；退款等危险操作先查状态/走审批，绝不盲目重试。")