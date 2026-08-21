"""基于 Streamlit 的 Web 问答界面"""

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek

from main import create_qa_chain, load_or_build_vector_store

st.set_page_config(page_title="知识库问答系统", page_icon="📚", layout="centered")

st.title("📚 知识库问答系统")
st.caption("基于 LangChain + DeepSeek，回答来自 data/ 目录中的文档")


@st.cache_resource
def get_chain_and_retriever():
    """加载向量库并创建问答链（缓存，避免重复加载）"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        st.error("未设置 DEEPSEEK_API_KEY 环境变量（请在 .env 中配置）")
        st.stop()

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
    return chain, retriever


if "history" not in st.session_state:
    st.session_state.history = []

try:
    chain, retriever = get_chain_and_retriever()
except Exception as e:
    st.error(f"初始化失败: {e}")
    st.stop()

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

question = st.chat_input("输入你的问题...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        answer = ""
        try:
            for chunk in chain.stream(question):
                answer += chunk
                answer_placeholder.markdown(answer + "▌")
            answer_placeholder.markdown(answer)

            docs = retriever.invoke(question)
            if docs:
                with st.expander(f"📎 参考来源（{len(docs)} 条）"):
                    seen = set()
                    for i, d in enumerate(docs, 1):
                        source = d.metadata.get("source", "未知")
                        if source in seen:
                            continue
                        seen.add(source)
                        st.markdown(f"**[{i}] {source}**")
                        st.text(d.page_content[:300])
        except Exception as e:
            answer_placeholder.error(f"出错了: {e}")
            answer = ""

    st.session_state.history.append(("user", question))
    st.session_state.history.append(("assistant", answer or "（出错了）"))