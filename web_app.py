"""基于 Streamlit 的 Web 问答界面（多对话版本）"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

HISTORY_FILE = Path("chat_history.json")

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_deepseek import ChatDeepSeek

from main import (
    PIPELINE_VERSION,
    create_qa_pipeline,
    get_data_fingerprint,
    refresh_knowledge_base,
)

st.set_page_config(page_title="知识库问答系统", page_icon="📚", layout="wide")


@st.cache_resource
def get_qa_pipeline(data_fingerprint: str, pipeline_version: int):
    """加载向量库并创建问答管道；data/ 或 PIPELINE_VERSION 变更后自动重建。"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        st.error("未设置 DEEPSEEK_API_KEY 环境变量（请在 .env 中配置）")
        st.stop()

    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    store = refresh_knowledge_base(embeddings)

    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )
    return create_qa_pipeline(llm, store)


def render_sources(docs):
    if not docs:
        return
    with st.expander(f"📎 参考来源（{len(docs)} 条）"):
        seen = set()
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知")
            if source in seen:
                continue
            seen.add(source)
            st.markdown(f"**[{i}] {source}**")
            st.text(doc.page_content[:300])


# ─── 数据持久化 ───────────────────────────────────────────────

def load_all_conversations() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        # 兼容旧格式：旧版存的是 flat list of tuples
        if data and isinstance(data[0], list):
            return [{
                "id": str(uuid.uuid4()),
                "title": "历史对话",
                "messages": data,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }]
        # 过滤掉格式不对的条目
        valid = []
        for c in data:
            if isinstance(c, dict) and "id" in c and "messages" in c:
                valid.append(c)
        return valid
    except Exception:
        return []


def save_all_conversations():
    HISTORY_FILE.write_text(
        json.dumps(st.session_state.conversations, ensure_ascii=False),
        encoding="utf-8",
    )


def get_current_conversation() -> dict | None:
    for conv in st.session_state.conversations:
        if conv["id"] == st.session_state.current_id:
            return conv
    return None


def get_current_messages() -> list[tuple[str, str]]:
    conv = get_current_conversation()
    return conv["messages"] if conv else []


def add_message(role: str, content: str):
    conv = get_current_conversation()
    if conv:
        conv["messages"].append((role, content))
        save_all_conversations()


def make_title(question: str) -> str:
    return question[:20] + ("..." if len(question) > 20 else "")


# ─── 初始化 session state ──────────────────────────────────────

def _ensure_current_id():
    """确保 current_id 指向一个有效对话，没有则新建。"""
    if not st.session_state.conversations:
        new_id = str(uuid.uuid4())
        st.session_state.conversations.append({
            "id": new_id,
            "title": "新对话",
            "messages": [],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        st.session_state.current_id = new_id
        save_all_conversations()
    elif st.session_state.current_id not in {c["id"] for c in st.session_state.conversations}:
        st.session_state.current_id = st.session_state.conversations[-1]["id"]


if "conversations" not in st.session_state:
    st.session_state.conversations = load_all_conversations()

if "current_id" not in st.session_state:
    st.session_state.current_id = ""

_ensure_current_id()


# ─── 侧边栏 ────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 知识库问答")

    if st.button("＋ 新建对话", use_container_width=True):
        new_id = str(uuid.uuid4())
        st.session_state.conversations.append({
            "id": new_id,
            "title": "新对话",
            "messages": [],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        st.session_state.current_id = new_id
        save_all_conversations()
        st.rerun()

    st.divider()

    # 知识库信息
    st.caption(f"索引指纹: `{get_data_fingerprint()}`")
    if st.button("🔄 刷新知识库", use_container_width=True):
        get_qa_pipeline.clear()
        st.rerun()

    st.divider()

    # 对话列表（最新在前）
    st.caption("对话列表")
    for conv in reversed(st.session_state.conversations):
        is_active = conv["id"] == st.session_state.current_id
        label = f"{'● ' if is_active else ''}{conv['title']}"
        if st.button(label, key=f"conv_{conv['id']}", use_container_width=True):
            st.session_state.current_id = conv["id"]
            st.rerun()

    st.divider()

    # 当前对话操作
    conv = get_current_conversation()
    if conv:
        st.caption(f"当前: {conv['title']}（{len(conv['messages']) // 2} 轮）")
        if st.button("🗑️ 删除当前对话", use_container_width=True):
            st.session_state.conversations = [
                c for c in st.session_state.conversations
                if c["id"] != st.session_state.current_id
            ]
            if st.session_state.conversations:
                st.session_state.current_id = st.session_state.conversations[-1]["id"]
            else:
                new_id = str(uuid.uuid4())
                st.session_state.conversations.append({
                    "id": new_id,
                    "title": "新对话",
                    "messages": [],
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                })
                st.session_state.current_id = new_id
            save_all_conversations()
            st.rerun()


# ─── 主区域 ─────────────────────────────────────────────────────

# 加载 pipeline
try:
    pipeline = get_qa_pipeline(get_data_fingerprint(), PIPELINE_VERSION)
except Exception as e:
    st.error(f"初始化失败: {e}")
    st.stop()

# 渲染当前对话历史
messages = get_current_messages()
for role, content in messages:
    with st.chat_message(role):
        st.markdown(content)

# 输入
question = st.chat_input("输入你的问题...")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    add_message("user", question)

    # 自动用第一个问题命名新对话
    conv = get_current_conversation()
    if conv and conv["title"] == "新对话" and len(conv["messages"]) == 1:
        conv["title"] = make_title(question)
        save_all_conversations()

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        answer = ""
        try:
            prior_history = list(get_current_messages())
            for chunk in pipeline.stream(question, history=prior_history):
                answer += chunk
                answer_placeholder.markdown(answer + "▌")
            answer_placeholder.markdown(answer)
            render_sources(pipeline.last_docs)
        except Exception as e:
            answer_placeholder.error(f"出错了: {e}")
            answer = ""

    add_message("assistant", answer or "（出错了）")
