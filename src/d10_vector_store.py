# D10 向量库演示（Python 版）—— 多文档 / 持久化 / 增量索引 / 元数据过滤
# 运行：.venv/bin/python src/d10_vector_store.py
#
# 本脚本只演示 rag_store.VectorStore 的库能力，不做 LLM 生成
# （检索→生成的回路 D9 已跑通，P2 交付物再把两者合体）。
#
# 演示流程：
#   1. 建库：3 篇文档入库（第二次运行命中持久化，全部复用零 embedding）
#   2. 跨文档检索：一个问题在全库找最相关 chunk，看命中来自哪篇
#   3. 元数据过滤：同样的问题限定 doc_id，只在指定文档内检索
#   4. 增量更新：改一篇文档的一个数字再入库，观察只有变更 chunk 重算
#   5. 删除：临时文档删掉后检索不再命中
#
# 观察重点：每一步打印的 (复用, 新算) —— embedding 调用只花在
# 真正变化的内容上，这是向量库省钱的核心机制。

from src.rag_store import VectorStore

STORE_PATH = ".cache/d10_store.json"

# 三篇虚构制度文档，各含模型不可能知道的私有数字
DOCS = {
    "handbook": (
        "星舟科技员工手册。公司实行弹性工作制，核心工作时间为上午十点到下午四点。"
        "转正员工每年享有十五天带薪年假，入职每满一年额外增加一天，上限二十天。"
        "年假申请需提前三个工作日在 OA 系统提交，由直属主管审批。"
        "病假需提供二级以上医院证明，全年带薪病假上限十天。"
    ),
    "travel": (
        "星舟科技差旅政策。出差住宿报销标准为每晚不超过五百元，一线城市上浮至六百元，"
        "需提供发票原件。市内交通费实报实销，单日上限八十元。"
        "高铁二等座、飞机经济舱按实报销，超标准舱位需部门总监事前审批。"
        "报销单据须在费用发生后三十天内提交财务系统，逾期不予受理。"
        "出差餐补按自然日计算，每日上限一百元，无需发票。"
        "跨城出行优先选择高铁，行程超过五小时可选飞机。"
        "同行多人出差应由一人统一提交报销，避免重复报销。"
        "境外差旅须提前十天报备并完成行前安全培训。"
    ),
    "it-security": (
        "星舟科技 IT 安全指南。远程办公须通过公司 VPN 接入内网，VPN 客户端在软件中心自助安装。"
        "办公账号密码每九十天强制更换，须包含大小写字母、数字和符号。"
        "收到可疑邮件不要点击链接，转发至安全邮箱处理。"
        "笔记本电脑须开启全盘加密，遗失须二十四小时内报备 IT 部门。"
    ),
}

# v2：只改住宿上限两个数字，其余文字不动 → 观察增量索引
TRAVEL_V2 = DOCS["travel"].replace("五百元", "八百元").replace("六百元", "一千元")


def show_hits(hits: list[dict]) -> None:
    for h in hits:
        preview = h["text"][:36].replace("\n", " ")
        print(f"    {h['score']:.3f}  [{h['doc_id']}#{h['chunk_idx']}] {preview}…")


def main() -> None:
    store = VectorStore(STORE_PATH)
    print(f"打开向量库 {STORE_PATH}，当前状态: {store.stats()}\n")

    # ---- 1. 建库（upsert，幂等：重复运行全靠哈希复用）----
    print("== 1. 三篇文档入库 ==")
    for doc_id, text in DOCS.items():
        reused, embedded = store.add_document(doc_id, text)
        print(f"  {doc_id}: 复用 {reused} chunk，新算 {embedded} chunk")
    print(f"  库状态: {store.stats()}\n")

    # ---- 2. 跨文档检索 ----
    print("== 2. 跨文档检索 ==")
    for q in ["年假怎么请，最多几天？", "在家办公怎么连公司内网？"]:
        print(f"  问题：{q}")
        show_hits(store.search(q, top_k=2))
    print()

    # ---- 3. 元数据过滤：同一问题限定在差旅政策内 ----
    print("== 3. 元数据过滤（doc_id='travel'）==")
    q = "住宿一晚最多能报多少钱？"
    print(f"  问题：{q}")
    show_hits(store.search(q, top_k=2, doc_id="travel"))
    print()

    # ---- 4. 增量更新：只改两个数字，看是不是只有变更 chunk 重算 ----
    print("== 4. 增量更新差旅政策（500→800，600→1000）==")
    reused, embedded = store.add_document("travel", TRAVEL_V2)
    print(f"  travel: 复用 {reused} chunk，新算 {embedded} chunk")
    print(f"  问题：{q}")
    hits = store.search(q, top_k=1, doc_id="travel")
    show_hits(hits)
    print(f"  命中 chunk 全文：{hits[0]['text']}\n")

    # ---- 5. 删除：临时文档入库→可检索→删除→检索不到 ----
    print("== 5. 删除文档 ==")
    store.add_document("temp-notice", "临时通知：本周五下午三点全员参加消防演习，地点在园区北广场。")
    q2 = "消防演习什么时候？"
    print(f"  删除前检索「{q2}」top1: {store.search(q2, top_k=1)[0]['doc_id']}")
    removed = store.delete_document("temp-notice")
    print(f"  已删除 temp-notice（{removed} chunk）")
    top = store.search(q2, top_k=1)[0]
    print(f"  删除后同一问题 top1 落到: {top['doc_id']}（{top['score']:.3f}，明显不相关）")
    print(f"  最终库状态: {store.stats()}")


if __name__ == "__main__":
    main()