"""基于 LangChain + DeepSeek 的多文档问答系统（Indexing API + Chroma）"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.indexing import index
from langchain_core.indexing import InMemoryRecordManager
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_deepseek import ChatDeepSeek
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
VECTOR_DIR = Path("vector_store")
RECORD_DB = "sqlite:///record_manager.sqlite"

loader_txt = DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
loader_md = DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


def load_all_documents():
    """加载所有文档"""
    docs = loader_txt.load() + loader_md.load()
    for pdf in DATA_DIR.glob("*.pdf"):
        from langchain_community.document_loaders import PyPDFLoader
        docs.extend(PyPDFLoader(str(pdf)).load())
    return docs


def refresh_knowledge_base(embeddings):
    """
    使用 LangChain Indexing API 智能更新知识库
    - 新增文档 -> 插入
    - 修改文档 -> 更新（删除旧切片 + 插入新切片）
    - 删除文档 -> 移除所有相关切片
    """
    print("🔄 开始刷新知识库...")

    # 加载 + 分割
    all_docs = load_all_documents()
    if not all_docs:
        print("错误：data 目录下没有找到任何文档")
        sys.exit(1)
    print(f"📄 加载了 {len(all_docs)} 个原始文档")

    chunked_docs = text_splitter.split_documents(all_docs)
    print(f"🧩 分割成了 {len(chunked_docs)} 个文本切片")

    # Chroma 向量库
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR),
    )

    # RecordManager（记录文档状态，进程内内存版）
    record_manager = InMemoryRecordManager(
        namespace="knowledge_base",
    )

    # 增量索引
    result = index(
        docs_source=chunked_docs,
        record_manager=record_manager,
        vector_store=vectorstore,
        cleanup="incremental",
        source_id_key="source",
        force_update=False,
        key_encoder="blake2b",
    )

    print(f"✅ 索引完成！{result}")
    return vectorstore


def create_qa_chain(llm, retriever):
    """创建 RAG 问答链"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个知识库问答助手。请根据检索到的资料回答问题。如果资料中没有相关信息，请如实告知'资料中未找到相关信息'，不要编造。"),
        ("human", "资料：\n{context}\n\n问题：{question}\n\n请用中文回答：")
    ])

    def format_docs(docs):
        return "\n\n".join(
            f"[来源：{d.metadata.get('source', '未知')}] {d.page_content}"
            for d in docs
        )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def main():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("错误：未设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    from langchain_community.embeddings import FastEmbedEmbeddings
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    store = refresh_knowledge_base(embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 3})

    llm = ChatDeepSeek(model="deepseek-chat", api_key=api_key, temperature=0)
    chain = create_qa_chain(llm, retriever)

    print("\n" + "=" * 50)
    print("  LangChain + DeepSeek 多文档问答系统")
    print("  输入问题开始问答，输入 exit 或 quit 退出")
    print("=" * 50)

    while True:
        try:
            question = input("\n问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("再见！")
            break
        try:
            answer = chain.invoke(question)
            print(f"\n回答: {answer}")
        except Exception as e:
            print(f"\n出错了: {e}")


if __name__ == "__main__":
    main()