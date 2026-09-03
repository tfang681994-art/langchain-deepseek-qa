"""基于 LangChain + DeepSeek 的多文档问答系统（Indexing API + Chroma）"""

import os          # 读取 DEEPSEEK_API_KEY 等环境变量
import sys         # 异常退出（sys.exit）
from pathlib import Path  # 跨平台路径处理（data/、vector_store/）

from dotenv import load_dotenv  # 从 .env 文件加载环境变量

load_dotenv()

# 文档加载：批量扫描目录，支持 txt/md/PDF
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
# 向量存储：Chroma 持久化到本地 vector_store/
from langchain_community.vectorstores import Chroma
# Indexing API：增量索引 + 文档变更追踪
from langchain_core.indexing import index, InMemoryRecordManager
# RAG 链组件：Prompt 模板、LLM 输出解析、Runnable 组合
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
# DeepSeek 大模型客户端
from langchain_deepseek import ChatDeepSeek
# 文本切分：长文档按 chunk_size/overlap 分段
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LLM 响应缓存：相同输入直接返回缓存结果，省 API 调用（LangSmith 可观测命中）
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache("llm_cache.db"))

DATA_DIR = Path("data")
VECTOR_DIR = Path("vectorstore")
RECORD_DB = "sqlite:///record_manager.sqlite"
CACHE_FINGERPRINT_FILE = Path(".llm_cache_fingerprint")

RETRIEVAL_K = 5
MAX_BEST_DISTANCE = 1.1
MAX_DISTANCE_GAP = 0.35
MAX_QUESTION_LENGTH = 500
MAX_HISTORY_TURNS = 5
NO_CONTEXT_MESSAGE = "资料中未找到相关信息"
PIPELINE_VERSION = 2  # QAPipeline 接口变更时递增，使 Streamlit 缓存失效


loader_txt = DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)

print(DATA_DIR)
loader_md = DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


def get_data_fingerprint() -> str:
    """根据 data/ 文件数量与最新修改时间生成指纹，用于缓存失效。"""
    if not DATA_DIR.exists():
        return "empty"
    mtimes = []
    for pattern in ("**/*.txt", "**/*.md", "**/*.pdf", "**/*.docx"):
        for path in DATA_DIR.glob(pattern):
            if path.is_file():
                mtimes.append(path.stat().st_mtime)
    if not mtimes:
        return "empty"
    return f"{len(mtimes)}:{max(mtimes):.0f}"


def maybe_invalidate_llm_cache() -> None:
    """知识库变更后清除 LLM 缓存，避免返回过期答案。"""
    fingerprint = get_data_fingerprint()
    previous = (
        CACHE_FINGERPRINT_FILE.read_text(encoding="utf-8")
        if CACHE_FINGERPRINT_FILE.exists()
        else None
    )
    if previous is not None and previous != fingerprint:
        Path("llm_cache.db").unlink(missing_ok=True)
    CACHE_FINGERPRINT_FILE.write_text(fingerprint, encoding="utf-8")


def validate_question(question: str) -> str | None:
    """校验用户问题，返回错误提示或 None。"""
    if not question or not question.strip():
        return "请输入有效问题。"
    if len(question.strip()) > MAX_QUESTION_LENGTH:
        return f"问题过长，请控制在 {MAX_QUESTION_LENGTH} 字以内。"
    return None


def format_query_error(exc: Exception) -> str:
    """将异常转换为用户可读提示。"""
    message = str(exc).lower()
    if "rate limit" in message or "429" in message:
        return "请求过于频繁，请稍后再试。"
    if "timeout" in message or "timed out" in message:
        return "服务响应超时，请稍后再试。"
    if "api key" in message or "authentication" in message or "401" in message:
        return "API 密钥无效或未配置，请检查 DEEPSEEK_API_KEY。"
    return f"出错了: {exc}"


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[来源：{d.metadata.get('source', '未知')}] {d.page_content}"
        for d in docs
    )



def build_retrieval_query(question: str, history: list[tuple[str, str]] | None) -> str:
    """结合上一轮用户问题，改善追问时的向量检索效果。"""
    normalized = question.strip()
    if not history:
        return normalized
    if (
        len(history) >= 2
        and history[-1][0] == "assistant"
        and history[-2][0] == "user"
    ):
        return f"{history[-2][1]} {normalized}"
    return normalized


# ── 多路召回 ──────────────────────────────────────────────
# BM25 索引（懒加载，首次检索时构建）
_bm25_corpus = None
_bm25_docs = None
_bm25_ids = None


def _build_bm25_index(vectorstore):
    """从 Chroma 向量库构建 BM25 关键词索引。"""
    global _bm25_corpus, _bm25_docs, _bm25_ids
    if _bm25_corpus is not None:
        return
    data = vectorstore.get(include=["documents", "metadatas"])
    _bm25_docs = data["documents"]
    _bm25_ids = data["ids"]
    import jieba
    _bm25_corpus = [list(jieba.cut(doc)) for doc in _bm25_docs]


def _bm25_search(query: str, k: int = 50):
    """BM25 关键词检索，返回 (doc_index, score) 列表。"""
    import jieba
    from rank_bm25 import BM25Okapi
    if _bm25_corpus is None:
        return []
    tokenized_query = list(jieba.cut(query))
    bm25 = BM25Okapi(_bm25_corpus)
    scores = bm25.get_scores(tokenized_query)
    ranked = sorted(enumerate(scores), key=lambda x: -x[1])
    return ranked[:k]


def _rrf_fusion(vector_results, bm25_results, k: int = 60):
    """
    Reciprocal Rank Fusion：将向量检索和 BM25 检索的排名融合。
    score = Σ 1/(k + rank)  越靠前得分越高。
    """
    scores = {}
    # 向量结果：按距离排序（距离越小越靠前）
    for rank, (doc, distance) in enumerate(vector_results):
        doc_id = id(doc)
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    # BM25 结果：按分数排序（分数越大越靠前）
    for rank, (idx, bm25_score) in enumerate(bm25_results):
        if idx < len(_bm25_docs):
            doc_id = id(_bm25_docs[idx])
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    return scores


def retrieve_relevant_docs(vectorstore, question: str):
    """
    多路召回检索：
    1. 向量检索（语义匹配）
    2. BM25 关键词检索（精确匹配）
    3. RRF 融合排名
    4. 距离过滤 + 源去重
    """
    query = question.strip()

    # ── 路径 1：向量检索 ──
    vector_pairs = vectorstore.similarity_search_with_score(
        query, k=min(RETRIEVAL_K * 40, 200)
    )

    # ── 路径 2：BM25 关键词检索 ──
    _build_bm25_index(vectorstore)
    bm25_results = _bm25_search(query, k=50)

    # ── RRF 融合 ──
    rrf_scores = _rrf_fusion(vector_pairs, bm25_results)

    # 构建 doc_id → doc 映射
    doc_map = {id(doc): doc for doc, _ in vector_pairs}
    # 补充 BM25 独有的 doc
    for idx, _ in bm25_results:
        if idx < len(_bm25_docs):
            doc = _bm25_docs[idx]
            doc_map[id(doc)] = doc

    # 按 RRF 分数排序
    ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])

    # ── 距离过滤：只保留向量距离在 cutoff 内的 ──
    if vector_pairs:
        best_distance = vector_pairs[0][1]
        if best_distance > MAX_BEST_DISTANCE:
            return []
        cutoff = best_distance + MAX_DISTANCE_GAP
        distance_set = {id(doc) for doc, dist in vector_pairs if dist <= cutoff}
    else:
        distance_set = set(doc_map.keys())

    # ── 源去重 + 返回 ──
    seen_sources = {}
    result = []
    for doc_id, score in ranked:
        if doc_id not in distance_set:
            continue
        doc = doc_map.get(doc_id)
        if doc is None:
            continue
        src = doc.metadata.get("source", "")
        seen_sources[src] = seen_sources.get(src, 0) + 1
        if seen_sources[src] <= 2:
            result.append(doc)
    return result


def load_all_documents():
    """加载所有文档"""
    docs = loader_txt.load() + loader_md.load()
    for pdf in DATA_DIR.glob("**/*.pdf"):
        from langchain_community.document_loaders import PyPDFLoader
        docs.extend(PyPDFLoader(str(pdf)).load())
    try:
        from langchain_community.document_loaders import Docx2txtLoader
        for docx in DATA_DIR.glob("**/*.docx"):
            docs.extend(Docx2txtLoader(str(docx)).load())
    except ImportError:
        pass
    return docs


def refresh_knowledge_base(embeddings):
    """
    使用 LangChain Indexing API 智能更新知识库
    - 新增文档 -> 插入
    - 修改文档 -> 更新（删除旧切片 + 插入新切片）
    - 删除文档 -> 移除所有相关切片
    """
    print("🔄 开始刷新知识库...")
    maybe_invalidate_llm_cache()

    # 加载 + 分割
    all_docs = load_all_documents()
    if not all_docs:
        print("错误：data 目录下没有找到任何文档")
        sys.exit(1)
    print(f"📄 加载了 {len(all_docs)} 个原始文档")

    chunked_docs = text_splitter.split_documents(all_docs)
    print(f"🧩 分割成了 {len(chunked_docs)} 个文本切片")

    # Chroma 向量库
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


class QAPipeline:
    """单次检索 + 空结果短路 + 多轮上下文 + 统一错误处理。"""

    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
        self.last_docs = []
        self._system_prompt = (
            "你是一个知识库问答助手。请结合对话历史理解用户的追问，"
            "并根据检索到的资料回答问题。"
            "如果资料中没有相关信息，请如实告知'资料中未找到相关信息'，不要编造。"
        )

    def _build_messages(
        self,
        question: str,
        docs,
        history: list[tuple[str, str]] | None,
    ) -> list:
        """将历史转为 HumanMessage/AIMessage，再拼当前问题。"""
        messages = [("system", self._system_prompt)]
        if history:
            recent = history[-(MAX_HISTORY_TURNS * 2):]
            for role, content in recent:
                messages.append((role, content))
        messages.append((
            "human",
            f"资料：\n{format_docs(docs)}\n\n问题：{question}\n\n请用中文回答：",
        ))
        return messages

    def _prepare(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
    ):
        validation_error = validate_question(question)
        if validation_error:
            self.last_docs = []
            return validation_error, [], question.strip()

        normalized = question.strip()
        retrieval_query = build_retrieval_query(normalized, history)
        docs = retrieve_relevant_docs(self.vectorstore, retrieval_query)
        self.last_docs = docs
        if not docs:
            return NO_CONTEXT_MESSAGE, [], normalized

        return None, docs, normalized

    def ask(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
    ) -> dict:
        """同步问答，返回 answer / docs / skipped_llm。"""
        short_circuit, docs, normalized = self._prepare(question, history)
        if short_circuit:
            return {
                "answer": short_circuit,
                "docs": docs,
                "skipped_llm": True,
            }

        try:
            messages = self._build_messages(normalized, docs, history)
            answer = self.llm.invoke(messages).content
            return {"answer": answer, "docs": docs, "skipped_llm": False}
        except Exception as exc:
            return {
                "answer": format_query_error(exc),
                "docs": docs,
                "skipped_llm": False,
                "error": exc,
            }

    def stream(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
    ):
        """流式问答；结束后可通过 last_docs 获取参考来源。"""
        short_circuit, docs, normalized = self._prepare(question, history)
        if short_circuit:
            yield short_circuit
            return

        try:
            messages = self._build_messages(normalized, docs, history)
            for chunk in self.llm.stream(messages):
                yield chunk.content
        except Exception as exc:
            yield format_query_error(exc)


def create_qa_pipeline(llm, vectorstore) -> QAPipeline:
    return QAPipeline(llm, vectorstore)


def create_qa_chain(llm, retriever):
    """创建 RAG 问答链（Notebook 兼容接口）"""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是一个知识库问答助手。请根据检索到的资料回答问题。"
            "如果资料中没有相关信息，请如实告知'资料中未找到相关信息'，不要编造。",
        ),
        ("human", "资料：\n{context}\n\n问题：{question}\n\n请用中文回答："),
    ])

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

    from langchain_community.embeddings import FastEmbedEmbeddings  # 本地离线 embedding，延迟导入避免启动时加载模型
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    store = refresh_knowledge_base(embeddings)
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )
    pipeline = create_qa_pipeline(llm, store)
    chat_history: list[tuple[str, str]] = []

    print("\n" + "=" * 50)
    print("  LangChain + DeepSeek 多文档问答系统")
    print("  输入问题开始问答，输入 exit 或 quit 退出")
    print("  输入 clear 清空对话历史")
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
        if question.lower() == "clear":
            chat_history.clear()
            print("已清空对话历史。")
            continue

        result = pipeline.ask(question, chat_history)
        print(f"\n回答: {result['answer']}")
        if result["docs"]:
            print(f"（参考 {len(result['docs'])} 条资料）")
        chat_history.append(("user", question))
        chat_history.append(("assistant", result["answer"]))


if __name__ == "__main__":
    main()
