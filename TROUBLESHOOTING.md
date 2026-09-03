# 项目踩坑记录

基于 LangChain + DeepSeek 的多文档问答系统开发过程中遇到的问题与解决方案。

---

## 1. 本地 pip 安装依赖极慢（最终改用 Docker）

**现象**：Windows 本地 `pip install` 下载速度只有 19~25 KB/s，数百 MB 依赖遥遥无期。

**解决**：放弃本地环境，改用 Docker 容器（`python:3.12-slim` 镜像）安装依赖，与宿主机隔离。

## 2. Docker Desktop 未启动导致连接失败

**现象**：`docker compose build` 报错：

```
error during connect: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

**原因**：Docker Desktop 服务未运行。

**解决**：先启动 Docker Desktop：

```powershell
Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
```

然后轮询等待就绪：

```powershell
while (-not (docker info 2>$null)) { Start-Sleep -Seconds 5 }
```

## 3. torch 依赖拉取整个 CUDA 工具链导致构建失败

**现象**：Docker 构建 pip 安装阶段失败（exit code 1），日志显示安装 `sentence-transformers` 时连带下载 `cuda-toolkit==13.0.3` 及十几个 nvidia-* 包（数 GB）。

**原因**：`sentence-transformers` 依赖 `torch`，而 PyPI 上 Linux 版 torch 默认拉取 CUDA 13 全套组件，下载量巨大且易超时失败。

**解决**：弃用 `sentence-transformers` + `torch`，改用 **`fastembed`**（基于 ONNX Runtime，纯 CPU、体积小、无 CUDA 依赖），嵌入模型同样支持 `BAAI/bge-small-zh-v1.5`。

## 4. PyPI 官方源 JSON 响应截断（网络不稳）

**现象**：构建报错：

```
json.decoder.JSONDecodeError: Unterminated string starting at: line 1 column 277857
```

**原因**：pip 从 pypi.org 拉取包元数据 JSON 时响应被截断，属网络不稳定。

**解决**：改用国内清华镜像源，并加大超时重试：

```dockerfile
RUN pip install --no-cache-dir --timeout 300 --retries 5 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

## 5. FAISS 加载空目录误判为"已有向量库"

**现象**：报错：

```
RuntimeError: could not open vector_store/index.faiss for reading: No such file or directory
```

**原因**：`vector_store/` 目录被 Docker 挂载自动创建（空目录已存在），代码用 `persist_dir.exists()` 判断导致误判，实际索引文件并不存在。

**解决**：改为检查具体索引文件是否存在：

```python
if (persist_dir / "index.faiss").exists() and (persist_dir / "index.pkl").exists():
    return FAISS.load_local(...)
```

注意：`FAISS.load_local` 必须传 `allow_dangerous_deserialization=True`。

## 6. 修改代码后容器仍在跑旧版本

**现象**：修改 `main.py` 后运行 `docker compose run` 行为不变。

**原因**：代码通过 `COPY . .` 在**构建时**写入镜像，不重新 build 就不会更新。

**解决**：docker-compose.yml 挂载代码目录 `.:/app`，开发时改代码立即生效，无需 rebuild：

```yaml
volumes:
  - .:/app
```

## 7. HuggingFace 模型下载失败后 fallback 导致嵌入质量损坏

**现象**：
- 日志报错 `Could not download model from HuggingFace ... Falling back to other sources`
- 检索结果异常：无论问什么，都返回几乎相同的文档开头片段，回答答非所问

**原因**：模型从 HuggingFace 下载失败后 fastembed 从备用源加载，得到的嵌入模型不可靠，向量相似度失真。

**解决**：
1. 先用 `HF_ENDPOINT=https://hf-mirror.com` 下载模型到本地缓存（`./models` 挂载目录）；
2. 之后强制离线模式，只走本地缓存：

```yaml
environment:
  - HF_HUB_OFFLINE=1
  - HF_HUB_DISABLE_TELEMETRY=1
  - FASTEMBED_CACHE_PATH=/app/models
```

验证嵌入正常：离线加载后 `cos(相似问题)=0.51` vs `cos(不相关问题)=0.26`，语义区分正确。

## 8. PowerShell 5.1 管道传中文导致乱码（不是程序 bug）

**现象**：在 PowerShell 5.1 中 `@("公司什么时候发工资") | docker compose run ...` 输入中文问题，回答却是"资料中未找到相关信息"，且终端显示 `��˾` 乱码。

**原因**：PowerShell 5.1 管道默认编码（GBK）与容器内 UTF-8 不一致，中文问题传到 Python 时已损坏。

**解决**：
- 推荐：改用 **PowerShell 7（pwsh）**，默认 UTF-8，可直接管道传中文。
- 最稳妥：用脚本内定义问题（`test_qa.py` 内写死问题列表），完全绕开终端编码。
- 终端显示乱码（`��˾`）只是 PowerShell 5.1 输出编码问题，不影响功能。

## 9. langchain-community 弃用警告

**现象**：每次运行都打印：

```
DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained
```

**说明**：LangChain 官方正在把社区组件迁移为独立包，当前不影响功能。后续可逐步迁移到独立集成包（如 `langchain-faiss`）。

---

## 10. 切换到 Chroma + Indexing API 后 chromadb 未生效（stale 容器）

**现象**：`from langchain_community.vectorstores import Chroma` 报 `ModuleNotFoundError: chromadb`，明明已在 requirements.txt 加了依赖。

**原因**：容器是旧镜像在跑，改了 requirements.txt 后没重新 build，老镜像里没有 chromadb。

**解决**：
1. 改依赖后必须 `docker compose build`（依赖是构建时写入镜像的，挂载只覆盖代码不覆盖已装包）。
2. 服务用了挂载目录但仍是旧容器时，需 `--force-recreate`：`docker compose up -d --force-recreate web-app`。
3. 在容器内验证是否真的装上了：`docker compose run --rm qa-app python -c "import chromadb; print(chromadb.__version__)"`。

## 11. langchain-core 1.6.0 中 SQLRecordManager 不可用 + index() 签名变更

**现象**（改动 RAG 到 Indexing API 时）：
- `from langchain_core.indexing import SQLRecordManager` → `ImportError: cannot import name 'SQLRecordManager'`
- `index(docs=..., vectorstore=...)` → 参数报错

**原因**：langchain-core 1.x 移除了 `SQLRecordManager`，只保留抽象 `RecordManager` 与 `InMemoryRecordManager`；且 `index()` 在 1.6.0 的参数已改名。

**解决**：
- 用 `InMemoryRecordManager`（进程级，重启即丢失记录，详见第 13 条）。
- 参数改为：`docs_source=chunks`、`vector_store=vectorstore`、`cleanup='incremental'`、`source_id_key='source'`、`force_update=False`、`key_encoder='blake2b'`。
- 验证版本：`docker compose run --rm qa-app pip show langchain-core`。

## 12. Indexing API 用 SHA-1 生成 key 的告警

**现象**：
```
UserWarning: The indexer is using SHA-1 to generate keys ... consider using a stronger hash like blake2b
```

**解决**：在 `index()` 调用中显式传 `key_encoder="blake2b"`（blake2b 更快且抗碰撞，SHA-1 理论上可被人为制造碰撞导致索引错乱）。`main.py`、`demo.ipynb`、`test_indexing.ipynb`、`test_indexing.py` 都已加上。

## 13. InMemoryRecordManager + incremental 无法清理已删除文档

**现象**：`test_indexing.ipynb` 第三次索引（删除某个 .txt 后）显示 `num_deleted: 0`，且该已删文档仍能被搜到。

**原因**：`InMemoryRecordManager` 状态只在当前进程内有效；`cleanup='incremental'` 只清理**当前批次内仍存在**的 source 下旧切片，对**整文件被删除**（source 不在当前批次）的情况不会删除，且进程重启后记录全丢，跨重启的删除更是无法追踪。

**结论（已与用户确认「接受现状」）**：本项目以新增/修改文档为主，几乎不删文件，忽略该限制。若未来需要：需自写基于 sqlite/JSON 的持久化 RecordManager（langchain-core 1.6.0 不再内置），或改用 `cleanup='full'`（每次全量重建，能清已删文件但失去增量跳过的效率）。

## 14. Notebook 弃用/警告 + 误删 cell 内容（脚本 bug 复盘）

**问题 A — 警告刷屏**：运行 notebook 时打印
- `LangChainDeprecationWarning: The class Chroma was deprecated ... use langchain-chroma`
- `DeprecationWarning: langchain-community is being sunset`
- `TqdmWarning: IProgress not found. Please update jupyter and ipywidgets`

**解决**：在每个含 langchain 导入的 code cell 顶部加（按类别过滤比按 message 匹配更稳）：
```python
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*IProgress not found.*")
```
注意 `LangChainDeprecationWarning` 是 `DeprecationWarning` 的子类，所以 `category=DeprecationWarning` 能一并屏蔽。Chroma 仍可正常使用，官方建议迁移到 `langchain-chroma` 包，但当前不强制。

**问题 B — 修复脚本误删 cell 内容（值得引以为戒）**：曾用脚本把「首个含 `warnings.filterwarnings` 的 cell」整体替换成只剩 3 行过滤代码，结果把该 cell 里原有的 `import langchain_community...` 等导入全部清空，notebook 直接跑废。
**教训**：用脚本批量改 notebook 时，应是「保留其余行 + 仅在顶部插入过滤」，而非「整体覆盖」。最终通过**整体重建 `demo.ipynb` / `test_indexing.ipynb`** 修复（每个 code cell 顶部带过滤 + 完整导入）。

## 15. Docker 构建不走缓存（pip 每次重装）

**现象**：改完代码 `docker compose build` 时 `pip install` 又重新下载全部 wheel，慢。

**原因**：旧 Dockerfile 没有 pip 缓存挂载，且 `.dockerignore` 没排除 notebook/test/markdown 等频繁变动文件，使 `COPY . .` 层经常失效（虽然 pip 层本身按 requirements.txt 是否变动决定是否缓存，但缓存未跨构建复用下载物）。

**解决**：
1. Dockerfile 给 pip 加 BuildKit 缓存挂载：
   ```dockerfile
   RUN --mount=type=cache,target=/root/.cache/pip,id=qa-pip \
       pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
   ```
   这样即使 requirements.txt 变动导致 pip 层失效，已下载 wheel 也会从宿主缓存复用，重装仍是秒级。
2. 精简 `.dockerignore`，排除 `*.ipynb`、`middleware_demo.py`、`README.md`、`AGENTS.md`、`TROUBLESHOOTING.md` 等，缩小构建上下文并让 `COPY . .` 只在真改源码时失效。
3. **验证**：连续两次 `docker compose build`，第二次 pip 层 `#7 CACHED`、整体 ~1s/镜像（首次全新约 216s）。

> 补充：三个服务都用 `.:/app` 挂载覆盖了镜像内 `/app`，所以镜像里的 `COPY . .` 仅作无挂载部署兜底；运行时改代码无需 rebuild，真正受益缓存的是 pip 安装层。

---

## 16. Chroma 在 Docker 挂载卷上无法创建数据库

**现象**：`chromadb.errors.InternalError: error returned from database: (code: 14) unable to open database file`

**原因**：`docker-compose.yml` 中 `vector_store` 被单独挂载（`./vector_store:/app/vector_store`），Chroma 的 Rust 引擎在挂载卷上创建数据库文件时失败。去掉单独挂载后，Chroma 通过 `.:/app` 挂载写入宿主机目录即可正常工作。

**解决**：
1. 从三个服务的 `volumes` 中移除 `./vector_store:/app/vector_store`
2. 如果旧的 `vector_store` 目录已损坏（内部状态不一致），删除后重建会报 `FileExistsError`——这是因为 Chroma Rust 引擎有内部缓存状态冲突
3. 改变量名（如 `vector_store` → `vectorstore`）可避开缓存冲突

```yaml
# 正确：不单独挂载 vector_store，让 Chroma 通过 .:/app 写入
volumes:
  - .:/app
  - ./data:/app/data
  - ./models:/app/models
```

## 17. 大文件淹没小文档——检索精度下降

**现象**：435KB 试题文件（切分后 433 chunks）与 665B 员工手册、824B Python 教程共存时，小文档的问题（如"员工手册有哪些制度""Python 有哪些数据类型"）检索不到相关内容。

**原因**：向量空间被大文件的 chunks 挤占，小文档的 chunks 在相似度排名中被推到很后面（如 Python 教程排第 162 名）。

**解决**：
1. **拆分大文件**：将 435KB 试题按 100 题/文件拆分为 `data/exam/exam_0001_0100.txt` ~ `exam_0901_1000.txt`（10 个文件，每个 ~60KB），大幅降低单文件 chunk 数
2. **加大检索 k 值**：`RETRIEVAL_K=10`，`k=min(RETRIEVAL_K*20, 500)=200` 候选，确保小文档进入候选范围
3. **放宽距离阈值**：`MAX_BEST_DISTANCE=1.2`（从 1.05 放宽），`MAX_DISTANCE_GAP=0.5`（从 0.35 放宽），允许更多结果通过
4. **按来源去重**：每个文件最多保留 3 个 chunk，防止单文件占满结果

**效果**：5 个测试问题全部正确（拆分前仅 3/5 通过）。

## 18. Python 教程小文档被试题淹没（k 值不足）

**现象**：拆分文件后 Python 教程仍在索引中，但 "Python 有哪些数据类型" 返回 0 条参考资料。

**原因**：Python 教程仅 824 字（~2 chunks），在 434 个 chunks 中排第 162 名。`k=min(8*10, 500)=80` 不够取到第 162 名。

**解决**：将 `RETRIEVAL_K` 从 8 调到 10，`k=min(10*20, 500)=200`，确保排名 162 的 Python 教程进入候选。

**教训**：当大文件占比高时，k 值需要按「总 chunk 数 / 小文档 chunk 数」估算。434 chunks 中取 80 只覆盖前 18%，取 200 覆盖前 46%。

---

## 19. 检索精度调优方案参考

RAG 检索精度由5层控制：切分策略 → Embedding 模型 → 向量检索 → 距离过滤 → LLM 生成。

| 层 | 参数 | 当前值 | 作用 |
|---|---|---|---|
| 切分 | `chunk_size` | 500 字 | 每个片段多大 |
| 切分 | `chunk_overlap` | 50 字 | 相邻片段重叠 |
| Embedding | `bge-small-zh-v1.5` | — | 中文向量化质量 |
| 检索 | `RETRIEVAL_K` | 10 | 返回前 N 个最相似片段 |
| 检索 | `k`（候选数） | min(200, 500) | 实际查询的候选数 |
| 过滤 | `MAX_BEST_DISTANCE` | 1.2 | 最佳匹配距离上限 |
| 过滤 | `MAX_DISTANCE_GAP` | 0.5 | 最佳与最差的允许差距 |
| 源去重 | 每文件最多 chunk 数 | 3 | 防止单文件占满结果 |

### 已实施的方案（#17、#18）

- A. 加大 k 值（`RETRIEVAL_K=10`，候选 `k=200`）
- B. 放宽距离阈值（`MAX_BEST_DISTANCE=1.2`，`MAX_DISTANCE_GAP=0.5`）
- F. 按来源去重（每个文件最多 3 chunk）
- 拆分大文件（435KB → 10 个 ~60KB 文件）

### 可进一步尝试的方案

**C. 缩小 chunk_size**（当前 500 → 可试 300）

```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
```

效果：片段更细，匹配更精确。代价：chunk 越小语义越碎片化，可能丢失上下文。适合文档内容密集、问题较具体的场景。

**D. 多路召回（向量 + BM25 关键词检索）**

当前只用向量检索（语义匹配）。多路召回同时跑向量检索和关键词检索，合并去重后送给 LLM。

```
用户问："Python 数据类型"
  向量路 → 语义相似的 chunk → 可能命中"数据存储方式"（语义近但无关）
  关键词路 → 包含"Python"+"数据类型"的 chunk → 精确命中 Python 教程
  合并去重 → 精确结果
```

需要额外引入 BM25 检索器（如 `rank_bm25` 库），实现较复杂，但对关键词明确的问题效果显著。

**E. 重排序（Reranker）**

```
当前：检索 → 距离过滤 → 直接送给 LLM
加 Reranker：检索 → 距离过滤 → Reranker 模型重排 → 送 LLM
```

用专门的交叉编码器模型（如 `bge-reranker-base`）对候选 chunk 逐个打分，比向量距离更准确，能过滤掉"看起来相关但实际无关"的内容。代价：多一次模型调用，延迟增加 100-500ms。

**G. 元数据过滤**

为每个 chunk 添加元数据标签（如 `source_type: "exam"` 或 `source_type: "handbook"`），查询时按标签过滤。适合用户明确知道要查哪类文档的场景。

```python
vectorstore.similarity_search(query, filter={"source_type": "handbook"})
```

### 推荐优先级

| 场景 | 推荐方案 | 实现成本 | 运行成本 |
|------|----------|----------|----------|
| 快速见效（已实施） | A + B + F + 拆分文件 | 低（改参数+拆文件） | k=200，token 费用略增 |
| 关键词查询精度差 | D（多路召回 BM25） | 中（需引入 rank_bm25） | 低（CPU 计算，无额外 API） |
| 语义匹配有假阳性 | E（Reranker 重排序） | 中（需引入 reranker 模型） | 中（多一次模型推理，100-500ms） |
| 文档内容密集 | C（缩小 chunk_size） | 低（改一个参数） | chunk 数增多，token 费用增加 |
| 用户按文档类型查询 | G（元数据过滤） | 中（需改索引逻辑加标签） | 低（过滤在检索层完成） |

---

## 常用命令速查（PowerShell 7 / pwsh）

```powershell
# 构建镜像（首次较慢）
pwsh -Command "docker compose build"

# 交互式问答
pwsh -Command "docker compose up"

# 跑端到端测试
pwsh -Command "docker compose run --rm qa-app python test_qa.py"

# 新增文档后自动增量索引（无需手动操作）
# 删除 vector_store 目录仅在更换 embedding 模型或切分策略时需要
pwsh -Command "Remove-Item -Recurse -Force vectorstore"
```

- 默认使用 PowerShell 7（pwsh）执行构建/运行命令；Windows PowerShell 5.1 管道传中文会乱码。