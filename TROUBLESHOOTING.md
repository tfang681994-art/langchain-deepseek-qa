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

## 常用命令速查（PowerShell 7 / pwsh）

```powershell
# 构建镜像（首次较慢）
pwsh -Command "docker compose build"

# 交互式问答
pwsh -Command "docker compose up"

# 跑端到端测试
pwsh -Command "docker compose run --rm qa-app python test_qa.py"

# 新增文档后重建向量库
# 删除 vector_store/index.* 后重新运行
```

- 默认使用 PowerShell 7（pwsh）执行构建/运行命令；Windows PowerShell 5.1 管道传中文会乱码。