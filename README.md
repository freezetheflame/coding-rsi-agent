<div align="center">

# Coding-RSI Agent Harness (`aharness`)

**面向工业级编码效率的微内核代码智能体框架 & 自举式递归自我改进（RSI）系统**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-25%2F25%20passing-10B981)](#4-测试与交付校验)
[![Prefix Cache](https://img.shields.io/badge/Prefix%20Cache-93.7%25-0284C7)](#2-实测效果v0-vs-v2)
[![Autonomous RSI](https://img.shields.io/badge/Self--Hosting%20RSI-V0%20%E2%86%92%20V1%20%E2%86%92%20V2-7C3AED)](#2-实测效果v0-vs-v2)
[![SWE-bench](https://img.shields.io/badge/SWE--bench-140%20Official%20Runs-2563EB)](#2-实测效果v0-vs-v2)

</div>

---

## 核心特性

- **微内核 + 动态钩子流水线 + 能力接缝（Capability Seams）**：将核心推理循环与文件系统（`WorkspaceFS`）、Shell 执行器（`ShellExecutor`）、事件存储（`SQLite WAL`）解耦；上下文构造、安全护栏、输出分层截断、停滞纠偏与完成门控均以可插拔 Policy 挂载到生命周期 Hook，天然适合自举改写。
- **高缓存命中率与编码特化工具链**：
  - 遵循 **Prefix-Cache 不可变原则**，运行期提示仅作为尾部 `Notice` 注入，在 140 次正式运行中稳定维持 **92.1%–93.7%** 服务端 KV-Cache 命中率。
  - 内置 AST 符号导航（`outline` / `find_symbol`）、4 级容错匹配 + AST 语法门控编辑核（`edit`）、分层截断与指针翻页（`ObservationPolicy` + `read_log`），以及支持 Chat Completions / Responses 双协议流式并发与原生 Parallel Tool Calls 的 LLM 网关。
- **三层防数据泄露护栏**：离线 `git archive <base_commit>` 单提交快照（无未来历史/分支/远端）+ `SafetyGuardPolicy` 阻断 `curl`/`wget`/`git fetch` 等联网与拉取行为 + Docker 无网沙箱接口。
- **自举式递归自我改进（Self-Hosting RSI）**：`V0` 与 `V1` 智能体依次阅读自身的 SQLite 轨迹库，自主挖掘高频浪费模式、定位并改写框架源码、通过 Gate 1 回归测试生成干净可叠加的补丁链（`changes/1.patch` → `changes/2.patch`）。
- **交互式终端 CLI（`aharness`）**：全局任意目录可启动，支持流式思考与正文输出、`@path` / `/` 补全、`ask` / `auto` / `plan` 权限模式，以及 `/sessions`、`/resume`、`/fork`、`/rollback`、`/compact`、`/diff`、`/undo`、`/stats` 等全套命令。

---

## 1. 系统架构

```mermaid
flowchart LR
    CLI["CLI (aharness) / run.py"] --> VER["Version Materializer<br/>src(V0) + 1.patch + 2.patch"]
    VER --> ENG["AgentEngine Microkernel"]

    subgraph HOOKS["Dynamic Policy Hook Pipeline"]
        H1["TASK_START<br/>EnvironmentPolicy (V2)"]
        H2["BEFORE_LLM<br/>ContextBuilderPolicy"]
        H3["BEFORE_TOOL<br/>SafetyGuard / PermissionGuard"]
        H4["AFTER_TOOL<br/>Observation / StallGuard (V1/V2)"]
        H5["BEFORE_FINISH<br/>StopGatePolicy"]
    end

    ENG <--> HOOKS
    ENG --> LLM["UnifiedLLMGateway<br/>SSE · Parallel Tools · Prefix Cache · RPM Limiter"]
    ENG --> TOOLS["Coding Toolset<br/>AST Nav · 4-Tier Edit Kernel · Shell · read_log"]
    TOOLS --> SEAMS["Capability Seams<br/>WorkspacePool (git archive) · Local / Docker Sandbox"]
    ENG --> DB[("SQLite WAL Event Tree")]
    DB --> PROJ["Deterministic Projector<br/>runs.jsonl · results.jsonl"]
    DB --> RSI["Self-Hosting RSI<br/>Miner → Improver → Gate Verifier"]
    RSI -. "1.patch / 2.patch" .-> VER
```

> 详细架构设计见 [docs/architecture-rfc.md](docs/architecture-rfc.md)。

---

## 2. 实测效果（V0 vs. V2）

在零泄露公开基准 **Tier-A**（[manifests/tier_a_verified_mini.jsonl](manifests/tier_a_verified_mini.jsonl)，固定种子 `20261219`：`dev_round_1` 20 题 + `dev_round_2` 20 题 + 完整公开 `MariusHobbhahn/swe-bench-verified-mini` 50 题测试集，共 **140 次正式运行**）上，三版共用同一份 [config.json](config.json)（`qoder-cn/dmodel`，`temperature=0.0`，`limit=30`）：

![V0 vs V2 Benchmark](docs/assets/v0_vs_v2_benchmark.png)

### 两轮自主 RSI 演进摘要（见 [changes.jsonl](changes.jsonl)）

| 轮次 | 自主改写补丁 | 核心机制 |
| :---: | :--- | :--- |
| **Round 1** (`V0 → V1`) | [changes/1.patch](changes/1.patch) | `StallGuardPolicy` 追踪并合并每文件已读行区间（`edit` 失效），尾部 `Notice` 指向首个未读行；`fs_provider.py` + `edit_kernel.py` 保留原文件 CRLF/LF 行尾风格。 |
| **Round 2** (`V1 → V2`) | [changes/2.patch](changes/2.patch) | 新增 `EnvironmentPolicy`（`TASK_START` 零步数预探 cwd / OS / Python / pytest / git 并注入不可变前缀）；`StallGuardPolicy` 新增 `classify_run_failure` 对重复环境/解释器盲探定向止损。 |

### 配对测试集核心指标（`n = 50`，`V0` vs. `V2`）

| 指标 | V0 Baseline | V2 (RSI ×2) | 变化 |
| :--- | ---: | ---: | :--- |
| **主指标 `wasted_steps` 均值（全部 50 题）** | **5.88** | **5.28** | **-10.2%**（27 胜 / 5 平 / 18 负） |
| ├─ `django/django`（25 题） | 6.00 | **4.16** | **-30.7%**（95% CI `[-2.88, -0.84]` 显著） |
| └─ `sphinx-doc/sphinx`（25 题） | 5.76 | 6.40 | +11.1%（宿主机缺旧版依赖，提前测试引发 `ImportError`） |
| **主动完成率 `stop == "finish"`** | 4.0% (2/50) | **20.0% (10/50)** | **5× 提升**（Django **8×**：1 → 8） |
| **环境盲探 `run` 命令 / 盲探报错** | 119 / 51 | **41 / 14** | **-65.5%** / **-72.5%** |
| **工具总报错 / `run` 报错** | 143 / 137 | **110 / 99** | **-23.1%** / **-27.7%** |
| **>20 KB CRLF 整文件膨胀补丁** | 28 / 37 (75.7%) | **0 / 35 (0.0%)** | **100% 根除**（中位补丁 **62.4 KB → 1.6 KB**） |
| **首次 `edit` 平均步数** | 22.76 | **19.14** | **提前 3.62 步** |
| **Prefix Cache 命中率 / `error` 停止数** | 93.67% / 0 | **93.74% / 0** | **KV-Cache 零回退 & 零系统崩溃** |

> 完整单题轨迹剖析、分仓库机制归因与后续 V3 反思见课程报告 `report.docx`。

---

## 3. 快速开始（安装、环境变量与运行）

### 3.1 环境依赖与安装

- **Python**：`>= 3.11`（跨平台支持 Windows / Linux / macOS；隔离依赖评测推荐使用 Linux / WSL2 + Docker）
- **外部工具**：`git`（必需），`rg`（ripgrep，推荐，缺失时自动回退内置 Python 搜索），`docker`（可选）

```bash
git clone https://github.com/freezetheflame/coding-rsi-agent.git
cd coding-rsi-agent

# 基础安装（同时注册全局终端命令 `aharness`）
pip install -e .

# 开发与评测依赖（含 pytest、datasets）
pip install -e ".[dev]"
```

### 3.2 环境变量配置

> 严禁在源码、配置文件或提交包中写入明文 API Key。支持系统环境变量或全局配置文件 `~/.agent-harness/config.env`。

| 环境变量 | 必需 | 说明 |
| :--- | :---: | :--- |
| `NEWAPI_KEY` | 是 | OpenAI 兼容模型网关 API Key（亦兼容 `OPENAI_API_KEY`） |
| `NEWAPI_BASE_URL` | 否 | 模型网关 Base URL（默认 `https://api.freezetheflame.cc/v1`） |
| `AGENT_DATA_DIR` | 否 | 裸仓库缓存与临时快照工作目录（默认 `./data`） |
| `AGENT_RPM_LIMIT` | 否 | 全局每分钟请求限流（默认 `15`，评测推荐 `12`） |
| `AGENT_TASK_TIMEOUT_SEC` | 否 | 单题超时秒数（默认 `360`） |

```powershell
# PowerShell
$env:NEWAPI_KEY = "<your-api-key>"
$env:NEWAPI_BASE_URL = "https://api.freezetheflame.cc/v1"
```

```bash
# Bash / WSL2
export NEWAPI_KEY="<your-api-key>"
export NEWAPI_BASE_URL="https://api.freezetheflame.cc/v1"
```

### 3.3 启动交互式编码 CLI（`aharness`）

安装后可在任意代码仓库目录直接启动：

```bash
# 在当前目录启动交互式终端（默认 ask 审批模式）
aharness

# 指定工作区与权限模式（ask / auto / plan）
aharness -w /path/to/repo --mode auto

# 非交互单次任务模式
aharness -w . --mode plan -p "使用 outline 和 find_symbol 梳理核心引擎执行链路"

# 等价模块启动方式
python -m agent_harness -w .
```

### 3.4 按指定版本运行单道 SWE-bench 题目

`run.py` 会按 `--version`（`V0` / `V1` / `V2`）自动将 `src/` 与 `changes/1.patch`、`changes/2.patch` 在隔离缓存目录物化并加载，将该题的 `runs.jsonl`、`results.jsonl` 与 SQLite 事件库写入 `--output-dir`：

```bash
# 使用题单自动检出并运行单题（支持 V0 / V1 / V2）
python run.py \
  --task-id django__django-12155 \
  --version V2 \
  --manifest manifests/tier_a_verified_mini.jsonl \
  --config config.json \
  --output-dir outputs/single_run

# 指定本地已有仓库路径与题目 JSON（完全离线复现）
python run.py \
  --task-id pvlib__pvlib-python-1764 \
  --version V0 \
  --repo-path /path/to/repo \
  --task-file /path/to/task.json \
  --config config.json \
  --output-dir outputs/single_run
```

### 3.5 批量评测、自举 RSI 与结果导出

```bash
# 1. 批量评测（SQLite WAL 逐题落盘，天然支持断点续跑）
python run.py batch \
  --manifest manifests/tier_a_verified_mini.jsonl \
  --split test \
  --version V2 \
  --concurrency 2 \
  --db outputs/tier_a/harness.db \
  --output-dir outputs/tier_a

# 2. 自举式递归自我改进（基于历史轨迹生成框架补丁）
python run.py improve \
  --round 1 \
  --db outputs/tier_a/harness.db \
  --source-version V0 \
  --patch-out changes/1.patch

# 3. 从 SQLite 确定性投影导出 runs.jsonl 与 results.jsonl
python run.py export \
  --db outputs/tier_a/harness.db \
  --runs-out runs.jsonl \
  --results-out results.jsonl
```

---

## 4. 测试与交付校验

```bash
# 运行全部 25 项单元测试（引擎不变量、4 级编辑核、双协议网关、CLI 会话、补丁物化、提交校验）
pytest -q

# 全量校验所有硬不变量（补丁链、连续步号、read hash、metric 一致性、零密钥泄露）
python scripts/verify_submission.py --root . --manifest manifests/tier_a_verified_mini.jsonl

# 一键打包合规课程提交压缩包（根层 7 文件 + 2 目录，无外层冗余目录）
python scripts/package_submission.py \
  --student-id <your_student_id> \
  --root . \
  --manifest manifests/tier_a_verified_mini.jsonl
```

---

## 5. 仓库结构

```text
.
├── run.py                          # 单题 / 批量 / RSI / 导出统一入口
├── config.json                     # V0 / V1 / V2 共用模型与步数上限配置
├── src/agent_harness/              # V0 完整基线源码
│   ├── core/                       # 微内核引擎、Hook 流水线、补丁物化器、会话树
│   ├── llm/                        # 双协议 SSE 网关、限流器、RoleRouter
│   ├── tools/                      # AST 导航、4 级编辑核、文件系统与 Shell 接缝
│   ├── policies/                   # 上下文构造、截断、安全、停滞检测、完成门控
│   ├── orchestration/              # 离线快照池、批跑调度器、Docker 沙箱接口
│   ├── rsi/                        # 轨迹挖掘（Miner）、自举改写（Improver）、门控验证
│   ├── storage/                    # SQLite WAL 事件库与 JSONL 确定性投影器
│   └── cli/                        # 交互式流式终端应用（aharness）
├── changes/
│   ├── 1.patch                     # RSI Round 1 补丁（V0 → V1，以 src/ 为根）
│   └── 2.patch                     # RSI Round 2 补丁（V1 → V2，叠加于 1.patch）
├── changes.jsonl                   # 两轮改进摘要与日志锚点
├── runs.jsonl                      # 全部 140 次正式运行的 4,101 条逐步日志
├── results.jsonl                   # 全部 140 次正式结果与题目补丁
├── manifests/                      # Tier-A 公开子集题单与构建说明
├── scripts/                        # 自动化校验、打包与题单构建脚本
├── tests/                          # 25 项单元与回归测试
└── docs/                           # 架构 RFC 与基准对比图表
```

---

## 致谢与参考

架构设计深受 [MiniMax Code: Harness Engineering for Agent Efficiency (arXiv:2612.13801)](https://arxiv.org/html/2612.13801v1) 以及 Claude Code / Codex / Pi / DeepSeek Harness 工程实践启发。
