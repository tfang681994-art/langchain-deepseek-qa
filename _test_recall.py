import os
from main import create_qa_pipeline, refresh_knowledge_base
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_deepseek import ChatDeepSeek

embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
store = refresh_knowledge_base(embeddings)
llm = ChatDeepSeek(model="deepseek-chat", api_key=os.getenv("DEEPSEEK_API_KEY"), temperature=0)
pipeline = create_qa_pipeline(llm, store)

for q in ["员工手册里有哪些制度","年假怎么算","远程办公怎么申请","Python有哪些数据类型","Python的面向对象是什么"]:
    r = pipeline.ask(q)
    print(f"Q: {q}")
    print(f"A: {r['answer'][:100]}")
    sources = set()
    for d in r["docs"]:
        src = d.metadata.get("source","").split("/")[-1]
        sources.add(src)
    print(f"   (参考{len(r['docs'])}条, 来源: {', '.join(sources)})")
    print()
