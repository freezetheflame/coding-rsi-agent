# Coding-Specialized RSI Agent Harness

基于微内核 + 动态钩子流水线 + 能力接缝（Capability Seams）设计的代码智能体运行框架（Harness），支持 SWE-bench 自动化问题求解与两轮自举式递归自我改进（RSI）。

## 1. 环境要求与依赖安装

- **Python**: >= 3.11（框架本身跨平台支持 Windows / Linux / macOS；大规模 SWE-bench 评测建议在 Linux / WSL2 + Docker 中运行）
- **外部工具**: `git`（必需），`rg`（ripgrep，可选，缺失时自动降级为内置 Python 检索），`docker`（可选，用于容器沙箱执行）

安装依赖：

```bash
pip install -e .
# 如需运行测试与加载 HuggingFace SWE-bench 数据集：
pip install -e ".[dev]"
```

## 2. 环境变量配置

严禁将 API 密钥写入代码或提交包。运行前请通过环境变量提供 API 访问信息：

| 环境变量 | 必需 | 说明 |
| :--- | :---: | :--- |
| `NEWAPI_KEY` | 是 | 模型网关 API Key（亦兼容 `OPENAI_API_KEY`） |
| `NEWAPI_BASE_URL` | 否 | OpenAI 兼容网关地址，默认 `https://api.freezetheflame.cc/v1` |
| `AGENT_DATA_DIR` | 否 | Bare Repo 缓存与临时 Worktree 目录（WSL2 建议指向原生 ext4 路径，默认 `./data`） |
| `AGENT_RPM_LIMIT` | 否 | 每分钟最大请求数限流（默认 `15`） |

PowerShell 示例：

```powershell
$env:NEWAPI_KEY = "<your-api-key>"
$env:NEWAPI_BASE_URL = "https://api.freezetheflame.cc/v1"
```

Bash / WSL2 示例：

```bash
export NEWAPI_KEY="<your-api-key>"
export NEWAPI_BASE_URL="https://api.freezetheflame.cc/v1"
```

## 3. 运行方法

### 3.0 启动交互式终端 CLI（日常编码 / 调试模式）

支持实时流式思考与正文输出、`@path` 路径引用补全、`/` 命令补全、底部状态栏（模型/模式/上下文/Cache 命中率）、`ask`/`auto`/`plan` 权限审批，以及 `/sessions`、`/resume`、`/fork`、`/rollback`、`/compact`、`/diff`、`/undo`、`/stats`、`/init` 等全套命令：

```bash
# 方式 1：模块启动
python -m agent_harness -w .

# 方式 2：通过 run.py chat 启动
python run.py chat -w . --mode ask

# 非交互单次执行（类似 claude -p / codex exec）
python run.py chat -w . --mode plan -p "用 outline 和 find_symbol 梳理核心引擎架构"
```

### 3.1 按指定版本运行单道 SWE-bench 题目

`run.py` 会按指定版本（`V0`、`V1`、`V2`）在隔离副本上加载对应框架补丁（`changes/1.patch`、`changes/2.patch`），运行指定题目，并将该题的 `runs.jsonl`、`results.jsonl` 及 SQLite 事件库写入 `--output-dir`：

```bash
# 运行 V0（从本地已准备好的仓库目录或通过 SWE-bench 题单自动检出）
python run.py \
  --task-id pvlib__pvlib-python-1764 \
  --version V0 \
  --config config.json \
  --output-dir outputs/single_run

# 指定已有工作区和题目 JSON（离线/单题复现模式）
python run.py \
  --task-id pvlib__pvlib-python-1764 \
  --version V1 \
  --repo-path /path/to/repo \
  --task-file /path/to/task.json \
  --output-dir outputs/single_run
```

### 3.2 批量运行与断点续跑

```bash
python run.py batch \
  --manifest data/manifest.jsonl \
  --split dev_round_1 \
  --version V0 \
  --concurrency 2 \
  --output-dir outputs/exp
```

### 3.3 运行递归自我改进（RSI）

```bash
python run.py improve \
  --round 1 \
  --db outputs/exp/harness.db \
  --source-version V0 \
  --patch-out changes/1.patch
```

### 3.4 导出与交付物全量校验

```bash
python scripts/verify_submission.py --root . --allow-partial
python scripts/package_submission.py --student-id 20260001 --root .
```
