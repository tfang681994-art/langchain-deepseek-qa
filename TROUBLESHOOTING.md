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