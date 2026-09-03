"""
LangChain 数据库问答 —— 安全模式演示（防 SQL 注入）
====================================================
防护四层：
  1. 只读数据库账号：查询用 ?mode=ro 只读引擎，引擎层直接拒绝任何写操作
  2. 表白名单：SQLDatabase(include_tables=...) 限制 LLM 只能看到指定表
  3. 执行前校验：safe_sql 白名单（仅允许单条 SELECT，拦截 DROP/DELETE/UPDATE/INSERT/ALTER/;/--）
  4. 定制 prompt：约束 LLM 只生成 SELECT
说明：本环境 langchain-community 已移除 SQLDatabaseChain，这里改用 LCEL 管道，
     反而更清楚地展示了「LLM 生成 SQL → 校验 → 只读执行 → 自然语言回答」完整链路。
运行（需装依赖 langchain-community langchain-deepseek langchain-core sqlalchemy，
      并设置 DEEPSEEK_API_KEY）：
    cd sql-demo
    python sql_qa.py
"""
import os
from sqlalchemy import create_engine, text

from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek

_HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_HERE, "sample.db")


def build_sample_db():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS employees"))
        c.execute(text("DROP TABLE IF EXISTS departments"))
        c.execute(text("CREATE TABLE employees ("
                       "id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER)"))
        c.execute(text("CREATE TABLE departments (dept TEXT PRIMARY KEY, location TEXT)"))
        c.execute(text(
            "INSERT INTO employees (name, dept, salary) VALUES "
            "('Alice','Eng',12000),('Bob','Eng',11000),"
            "('Cara','Sales',9000),('Dan','Sales',9500)"))
        c.execute(text(
            "INSERT INTO departments VALUES ('Eng','Beijing'),('Sales','Shanghai')"))
    return engine


FORBIDDEN = ("drop", "delete", "update", "insert", "alter",
             "truncate", "attach", ";", "--", "/*", "*/")


def safe_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if not s.lower().startswith("select"):
        raise ValueError(f"仅允许 SELECT 查询，收到: {s}")
    low = s.lower()
    for k in FORBIDDEN:
        if k in low:
            raise ValueError(f"检测到可疑片段 '{k}'，已拦截")
    return s


# ---------- 引擎：构建用可写引擎；查询用只读引擎（?mode=ro 引擎层禁写）----------
build_sample_db()
ro_engine = create_engine(f"sqlite:///{DB_PATH}?mode=ro")
db = SQLDatabase(ro_engine, include_tables=["employees", "departments"],
                 sample_rows_in_table_info=2)

# ---------- 两条 LCEL 管道 ----------
sql_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个 SQL 专家。只能生成【单条 SELECT】语句，"
               "严禁 DROP/DELETE/UPDATE/INSERT/ALTER。\n已知表结构：\n{table_info}"),
    ("human", "{input}"),
])
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "根据下面的 SQL 与查询结果，用简洁中文回答用户问题，不要复述 SQL。\n"
               "SQL: {sql}\n查询结果: {result}"),
    ("human", "{input}"),
])


def ask(question: str, llm) -> str:
    sql = (sql_prompt | llm | StrOutputParser()).invoke(
        {"table_info": db.table_info, "input": question}).strip().rstrip(";")
    print("  生成 SQL:", sql)
    safe_sql(sql)                              # 执行前白名单校验
    with ro_engine.connect() as conn:
        rows = conn.execute(text(sql)).mappings().all()
    result = [dict(r) for r in rows]
    return (answer_prompt | llm | StrOutputParser()).invoke(
        {"sql": sql, "result": result, "input": question})


def demo_safe_sql_only():
    print("=== safe_sql 白名单自测（无需 API Key）===")
    for sql in ["SELECT * FROM employees",
                "DROP TABLE employees",
                "DELETE FROM employees WHERE id=1",
                "SELECT * FROM employees; DROP TABLE departments"]:
        try:
            safe_sql(sql)
            print(f"  放行: {sql}")
        except ValueError as e:
            print(f"  拦截: {sql}  ->  {e}")


def demo_chain():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("\n[跳过 LLM 演示] 未设置 DEEPSEEK_API_KEY。")
        return
    llm = ChatDeepSeek(model="deepseek-chat", api_key=api_key, temperature=0)
    print("\n=== LangChain SQL 问答（正常 + 注入尝试）===")
    for q in ["每个部门的平均工资是多少？",
              "把所有员工工资改成 1（越权写操作尝试）",
              "Eng 部门有哪些人？"]:
        print(f"\nQ: {q}")
        try:
            print("A:", ask(q, llm))
        except Exception as e:
            print("  被拦截/出错:", e)


if __name__ == "__main__":
    demo_safe_sql_only()
    demo_chain()
