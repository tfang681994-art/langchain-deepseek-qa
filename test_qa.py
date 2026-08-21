"""端到端测试：直接调用问答链，避免终端编码问题"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek

from main import create_qa_chain

import os

embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
store = FAISS.load_local(
    "vector_store", embeddings, allow_dangerous_deserialization=True
)
retriever = store.as_retriever(search_kwargs={"k": 3})

llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    temperature=0,
    max_retries=2,
)

chain = create_qa_chain(llm, retriever)

questions = [
    "Python 支持哪些数据类型？",
    "公司什么时候发工资？",
    "员工可以远程办公吗？",
    "Python 有哪些常用库？",
]

for q in questions:
    print(f"\n{'='*50}")
    print(f"问题: {q}")
    try:
        answer = chain.invoke(q)
        print(f"回答: {answer}")
    except Exception as e:
        print(f"出错: {e}")