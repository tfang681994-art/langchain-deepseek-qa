# AGENTS.md

基于 LangChain + DeepSeek 的多文档问答系统（RAG），运行在 Docker 中。

## 项目结构

```
main.py               # 主程序：文档加载 → 分割 → 向量化 → RAG 问答链(LCEL)
web_app.py            # Streamlit Web 界面
demo.ipynb            # Jupyter Notebook 逐步执行 RAG 流程（开发调试用）
test_qa.py            # 端到端测试（问题写死在脚本内）
Dockerfile            # python:3.12-slim，清华PyPI镜像 + 超时重试
docker-compose.yml    # 挂载代码目录，离线embedding模型，HF镜像
requirements.txt      # langchain-deepseek / faiss-cpu / fastembed / jupyterlab等
data/                 # 知识库文档（txt/md/pdf），新增文档放这里
vector_store/         # Chroma 索引（生成物，勿提交）
models/               # embedding 模型缓存（生成物，勿提交）
.env                  # DEEPSEEK_API_KEY（勿提交）
TROUBLESHOOTING.md    # 踩坑记录
```

## 常用命令（PowerShell 7 / pwsh）

```powershell
# 构建镜像
pwsh -Command "docker compose build"

# 交互式问答
pwsh -Command "docker compose up"

# 端到端测试
pwsh -Command "docker compose run --rm qa-app python test_qa.py"

# 启动 Jupyter Notebook（浏览器访问 http://localhost:8888）
pwsh -Command "docker compose up -d notebook"

# 启动 Streamlit Web 界面（浏览器访问 http://localhost:8501）
pwsh -Command "docker compose up -d web-app"

# 重启所有服务
pwsh -Command "docker compose up -d"
```

## 三个服务

| 服务 | 端口 | 用途 | 启动方式 |
|---|---|---|---|
| `qa-app` | 无 | 命令行交互问答 | `docker compose up` |
| `web-app` | 8501 | Streamlit Web 界面（生产用） | `docker compose up -d web-app` |
| `notebook` | 8888 | Jupyter Notebook（开发调试用） | `docker compose up -d notebook` |

- **约定：所有命令统一在 PowerShell 7（pwsh）下执行。** 当前若处于 Windows PowerShell 5.1，请先切到 pwsh，或用 `pwsh -Command "..."` 包裹命令（`pwsh --version` 验证可用性）。
- 宿主机默认终端已为 **PowerShell 7（pwsh）**，直接 `powershell` / `pwsh` 即 7.x，默认 UTF-8，可正常管道传中文，无需额外切换。

## 关键约定

- **命令环境**：所有命令统一使用 **PowerShell 7（pwsh）** 执行（构建/运行/测试 alike）；中文管道、UTF-8 默认支持，无需额外配置。
- **所有命令通过 Docker 执行**，不要在宿主机直接跑 python/pip。
- **新增文档**：直接放入 `data/`，下次运行会由 `index()` 自动检测并**增量索引**，无需删除 `vector_store/`。
- **重建索引**：仅在①更换 embedding 模型 ②修改切分策略 ③需清理已删文档残留时，才删除 `vector_store/` 目录后重新运行（`InMemoryRecordManager` 跨重启不追踪删除，删文件不会自动从 Chroma 清除）。
- **修改代码**：代码目录已挂载（`.:/app`），无需重新 build，直接 `docker compose run` 生效。
- **改依赖**：修改 `requirements.txt` 后必须重新 `docker compose build`。
- **embedding 模型**：强制离线模式（`HF_HUB_OFFLINE=1`），只用 `./models` 本地缓存，勿移除该环境变量，否则模型会从网络 fallback 加载导致嵌入质量损坏。
- **API 密钥**：从 `.env` 读取 `DEEPSEEK_API_KEY`，不要硬编码或打印。
- **中文输入**：默认 PowerShell 7（pwsh）即 UTF-8，可正常管道传中文；测试脚本方式仍最稳妥。


## 验证方式

- 无 lint/typecheck 配置；验证手段为 `docker compose run --rm qa-app python test_qa.py`，4 个问题全部回答正确即为通过。
- 遇到网络/构建类报错先查 `TROUBLESHOOTING.md`。