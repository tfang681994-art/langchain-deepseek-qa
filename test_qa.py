"""端到端测试：使用 LangChain Indexing API 的知识库问答"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_deepseek import ChatDeepSeek

from main import refresh_knowledge_base, create_qa_pipeline


def test_qa():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("错误：未设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    # 初始化 embedding 模型
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    
    # 刷新知识库（自动检测更新）
    store = refresh_knowledge_base(embeddings)

    # 创建 LLM
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )

    pipeline = create_qa_pipeline(llm, store)

    # 测试问题
    questions = [
        "Python 支持哪些数据类型？",
        "公司什么时候发工资？",
        "员工可以远程办公吗？",
        "Python 有哪些常用库？",
    ]

    passed = 0
    failed = 0

    for q in questions:
        print(f"\n{'='*50}")
        print(f"问题: {q}")
        try:
            result = pipeline.ask(q)
            answer = result["answer"]
            print(f"回答: {answer}")
            if result["docs"]:
                print(f"参考来源: {len(result['docs'])} 条")
            if answer and len(answer) > 10:
                passed += 1
                print("✅ 通过")
            else:
                failed += 1
                print("❌ 失败：回答过短")
        except Exception as e:
            failed += 1
            print(f"❌ 出错: {e}")

    print(f"\n{'='*50}")
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print(f"{'='*50}")

    # 多轮对话：追问应结合上一轮上下文
    print(f"\n{'='*50}")
    print("多轮对话测试")
    print(f"{'='*50}")
    chat_history: list[tuple[str, str]] = []
    turn1 = "Python 支持哪些数据类型？"
    turn2 = "其中哪些是可变类型？"
    try:
        r1 = pipeline.ask(turn1, chat_history)
        print(f"Q1: {turn1}")
        print(f"A1: {r1['answer']}")
        chat_history.extend([("user", turn1), ("assistant", r1["answer"])])
        r2 = pipeline.ask(turn2, chat_history)
        print(f"Q2: {turn2}")
        print(f"A2: {r2['answer']}")
        mutable_keywords = ("列表", "字典", "集合")
        if r2["skipped_llm"]:
            failed += 1
            print("❌ 多轮失败：追问被短路")
        elif any(k in r2["answer"] for k in mutable_keywords):
            passed += 1
            print("✅ 多轮通过")
        else:
            failed += 1
            print("❌ 多轮失败：未识别可变类型")
    except Exception as e:
        failed += 1
        print(f"❌ 多轮出错: {e}")

    print(f"\n{'='*50}")
    print(f"最终结果: {passed} 通过, {failed} 失败")
    print(f"{'='*50}")
    
    return failed == 0


if __name__ == "__main__":
    success = test_qa()
    sys.exit(0 if success else 1)