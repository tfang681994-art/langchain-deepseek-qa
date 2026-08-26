"""Indexing API 增量更新测试：验证新增/修改/删除文档的自动检测"""

import os
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# import 之前：压住 langchain-community 的 sunset 弃用警告（普通 DeprecationWarning）
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.indexing import index
from langchain_core.indexing import InMemoryRecordManager
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# import 之后：覆盖 langchain 自带 filter，压住 Chroma 的 LangChainDeprecationWarning
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

TEST_DIR = Path("test_data")
VECTOR_DIR = Path("vector_store_test")


def load_docs():
    loader = DirectoryLoader(
        str(TEST_DIR), glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    return loader.load()


def refresh(vectorstore, record_manager):
    print("🔄 刷新知识库...")
    all_docs = load_docs()
    print(f"📄 加载了 {len(all_docs)} 个文档")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunked = splitter.split_documents(all_docs)
    print(f"🧩 分割成 {len(chunked)} 个切片")

    result = index(
        docs_source=chunked,
        record_manager=record_manager,
        vector_store=vectorstore,
        cleanup="incremental",
        source_id_key="source",
        key_encoder="blake2b",
    )
    print(f"✅ 完成！{result}")
    return result


def query(vectorstore, question):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    results = retriever.invoke(question)
    print(f"\n🔍 查询: '{question}'")
    for i, doc in enumerate(results):
        source = doc.metadata.get("source", "未知")
        print(f"  [{i+1}] 来源: {source}")
        print(f"      内容: {doc.page_content[:80]}...")
    return results


def main():
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name="test_docs",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR),
    )
    record_manager = InMemoryRecordManager(namespace="test")
    record_manager.create_schema()

    # --- 第一次索引：初始状态 ---
    print("\n" + "=" * 50)
    print("📝 第一次索引（初始状态）")
    print("=" * 50)
    TEST_DIR.mkdir(exist_ok=True)
    (TEST_DIR / "放假政策.txt").write_text("公司2026年放假安排：所有法定节假日按国家规定执行。年假需提前一周申请。", encoding="utf-8")
    (TEST_DIR / "报销政策.txt").write_text("差旅报销标准：一线城市住宿标准为500元/晚，餐补为150元/天。", encoding="utf-8")

    refresh(vectorstore, record_manager)
    query(vectorstore, "住宿标准")

    # --- 第二次索引：修改文档 ---
    print("\n" + "=" * 50)
    print("📝 第二次索引（修改报销政策）")
    print("=" * 50)
    (TEST_DIR / "报销政策.txt").write_text("差旅报销标准（更新）：一线城市住宿标准上调为600元/晚，餐补为200元/天。", encoding="utf-8")

    refresh(vectorstore, record_manager)
    query(vectorstore, "住宿标准")  # 应该返回600元

    # --- 第三次索引：删除文档 ---
    print("\n" + "=" * 50)
    print("📝 第三次索引（删除放假政策）")
    print("=" * 50)
    os.remove(TEST_DIR / "放假政策.txt")

    refresh(vectorstore, record_manager)
    query(vectorstore, "年假")  # 应该没有结果或很少

    # --- 清理 ---
    print("\n" + "=" * 50)
    print("🧹 清理测试文件")
    print("=" * 50)
    import shutil
    shutil.rmtree(VECTOR_DIR, ignore_errors=True)
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    print("✅ 清理完成")


if __name__ == "__main__":
    main()