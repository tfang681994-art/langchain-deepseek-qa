# LangChain + DeepSeek 多文档问答系统

基于 LangChain + DeepSeek 的 RAG（检索增强生成）问答系统，支持多文档加载、向量化检索、Web 界面和 Notebook 调试。

## 功能特点

- **多文档支持**：自动加载 `data/` 目录下的 txt、md、pdf 文档
- **向量检索**：使用 fastembed（ONNX）本地 embedding + FAISS 向量库
- **RAG 问答**：检索相关文档片段，结合 DeepSeek 生成回答
- **Web 界面**：Streamlit 聊天界面，支持流式输出和来源展示
- **Notebook 调试**：逐步执行 RAG 流程，查看每步中间结果
- **可观测性**：集成 LangSmith，追踪每次调用的链路、耗时、token 用量

## 快速开始

### 前置条件

- Docker Desktop
- DeepSeek API Key（[获取地址](https://platform.deepseek.com/api_keys)）

### 1. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 API Key
```

### 2. 构建并启动

```powershell
# 构建镜像
docker compose build

# 启动 Web 界面（浏览器访问 http://localhost:8501）
docker compose up -d web-app

# 或启动 Notebook（浏览器访问 http://localhost:8888）
docker compose up -d notebook

# 或命令行交互问答
docker compose up
```

### 3. 添加知识库

将文档放入 `data/` 目录，删除 `vector_store/index.*` 后重新运行即可重建向量库。

## 项目结构

```
├── main.py              # 主程序：文档加载 → 分割 → 向量化 → RAG 问答链
├── web_app.py           # Streamlit Web 界面
├── demo.ipynb           # Jupyter Notebook Demo（逐步执行 RAG 流程）
├── test_qa.py           # 端到端测试
├── Dockerfile           # Docker 镜像（python:3.12-slim + 清华镜像）
├── docker-compose.yml   # 三个服务：qa-app / web-app / notebook
├── requirements.txt     # Python 依赖
├── data/                # 知识库文档（txt/md/pdf）
├── vector_store/        # FAISS 向量索引（自动生成）
├── models/              # Embedding 模型缓存（自动生成）
└── .env                 # 环境变量（API Key，勿提交）
```

## 技术栈

| 组件 | 技术 |
|---|---|
| LLM | DeepSeek Chat |
| 框架 | LangChain + LCEL |
| Embedding | fastembed (BAAI/bge-small-zh-v1.5) |
| 向量库 | FAISS |
| Web 界面 | Streamlit |
| 部署 | Docker Compose |
| 可观测性 | LangSmith |

## 常用命令

```powershell
# 构建镜像
docker compose build

# 启动 Web 界面
docker compose up -d web-app

# 启动 Notebook
docker compose up -d notebook

# 命令行问答
docker compose up

# 端到端测试
docker compose run --rm qa-app python test_qa.py

# 重启服务
docker compose restart
```

## 踩坑记录

详见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)，包含：
- Docker 构建失败（torch CUDA 依赖）
- PyPI 网络不稳（清华镜像解决）
- FAISS 空目录误判
- HuggingFace 模型 fallback 导致嵌入损坏
- PowerShell 管道中文乱码

## License

MIT