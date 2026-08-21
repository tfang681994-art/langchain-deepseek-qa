"""基于 LangChain + DeepSeek 的多文档问答系统"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_deepseek import ChatDeepSeek
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
VECTOR_DIR = Path("vector_store")


def load_documents(data_dir: Path = DATA_DIR) -> list:
    """加载数据目录下的所有文档（支持 txt/md/pdf）"""
    docs = []
    for ext in ("*.txt", "*.md"):
        loader = DirectoryLoader(
            data_dir,
            glob=ext,
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        docs.extend(loader.load())
    for pdf in data_dir.glob("*.pdf"):
        docs.extend(PyPDFLoader(str(pdf)).load())
    return docs


def build_vector_store(docs: list, embeddings, persist_dir: Path = VECTOR_DIR) -> FAISS:
    """文本分割 + 向量化存储"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(persist_dir))
    return store


def load_or_build_vector_store(
    embeddings, persist_dir: Path = VECTOR_DIR
) -> FAISS:
    """优先加载已有向量库，否则重建"""
    index_file = persist_dir / "index.faiss"
    pkl_file = persist_dir / "index.pkl"
    if index_file.exists() and pkl_file.exists():
        return FAISS.load_local(
            str(persist_dir), embeddings, allow_dangerous_deserialization=True
        )
    docs = load_documents()
    if not docs:
        print("错误：data 目录下没有找到任何文档（txt/md/pdf）")
        sys.exit(1)
    print(f"已加载 {len(docs)} 个文档，正在构建向量库...")
    store = build_vector_store(docs, embeddings, persist_dir)
    print(f"向量库构建完成，已保存到 {persist_dir}")
    return store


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
        print("错误：未设置 DEEPSEEK_API_KEY 环境变量（请在 .env 文件中配置）")
        sys.exit(1)

    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    store = load_or_build_vector_store(embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 3})

    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )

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