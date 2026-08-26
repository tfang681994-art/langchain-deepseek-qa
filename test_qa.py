"""端到端测试：使用 LangChain Indexing API 的知识库问答"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_deepseek import ChatDeepSeek

from main import refresh_knowledge_base, create_qa_chain


def test_qa():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("错误：未设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    # 初始化 embedding 模型
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    
    # 刷新知识库（自动检测更新）
    store = refresh_knowledge_base(embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 3})

    # 创建 LLM
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )

    # 创建问答链
    chain = create_qa_chain(llm, retriever)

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
            answer = chain.invoke(q)
            print(f"回答: {answer}")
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
    
    return failed == 0


if __name__ == "__main__":
    success = test_qa()
    sys.exit(0 if success else 1)